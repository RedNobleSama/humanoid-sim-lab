"""读取宇树发布的速度策略和部署参数。策略只接收仿真观测。"""

from collections import deque
from pathlib import Path

import numpy as np
import onnxruntime as ort
import yaml

ASSETS = Path(__file__).resolve().parents[1] / ".local" / "unitree"


class VelocityPolicy:
    """控制器每 20 ms 给出一次目标角度，关节力矩由物理循环计算。"""

    def __init__(self):
        cfg = yaml.safe_load((ASSETS / "deploy.yaml").read_text())
        self.dt = float(cfg["step_dt"])
        # Isaac Lab 按树的层级排列关节，MuJoCo 按分支排列。映射不能省。
        self.ids = np.array(cfg["joint_ids_map"], dtype=int)
        if sorted(self.ids.tolist()) != list(range(29)):
            raise ValueError("G1 关节映射不是 29 轴的一一对应")
        self.kp = np.array(cfg["stiffness"])  # 此处已经是电机顺序
        self.kd = np.array(cfg["damping"])
        self.rest = np.array(cfg["default_joint_pos"])
        actions = cfg["actions"]["JointPositionAction"]
        self.scale = np.array(actions["scale"])
        self.offset = np.array(actions["offset"])
        bounds = cfg["commands"]["base_velocity"]["ranges"]
        self.bounds = np.array([bounds[x] for x in ("lin_vel_x", "lin_vel_y", "ang_vel_z")])
        self.history = {}
        self.obs_scale = {}
        for name, term in cfg["observations"].items():
            self.history[name] = deque(maxlen=term["history_length"])
            self.obs_scale[name] = np.asarray(term["scale"])

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(ASSETS / "policy.onnx"), opts, providers=["CPUExecutionProvider"]
        )
        self.reset()

    def reset(self):
        self.action = np.zeros(29)
        self.target = np.zeros(29)
        self.target[self.ids] = self.rest
        for series in self.history.values():
            series.clear()

    def command(self, requested):
        v = np.asarray(requested, dtype=float)
        if v.shape != (3,) or not np.isfinite(v).all():
            raise ValueError("速度指令必须包含 3 个有限数值")
        return np.clip(v, self.bounds[:, 0], self.bounds[:, 1])

    def infer(self, data, velocity):
        # qpos 前 7 个数为基座位置与四元数，qvel 前 6 个为线速度与角速度。
        obs = {
            "base_ang_vel": data.qvel[3:6],
            "projected_gravity": -data.body("pelvis").xmat[6:9],
            "velocity_commands": velocity,
            "joint_pos_rel": data.qpos[7 + self.ids] - self.rest,
            "joint_vel_rel": data.qvel[6 + self.ids],
            "last_action": self.action,
        }
        # 每种观测先拼 5 帧，再按 YAML 中的顺序拼成 480 维输入。
        for key, series in self.history.items():
            value = obs[key] * self.obs_scale[key]
            if not series:
                series.extend([value] * series.maxlen)
            else:
                series.append(value)
        x = np.concatenate([np.concatenate(v) for v in self.history.values()])
        self.action = self.session.run(["actions"], {"obs": x[None].astype(np.float32)})[0][0]
        if not np.isfinite(self.action).all():
            raise FloatingPointError("策略输出无效，请重置仿真")
        self.target[self.ids] = self.offset + self.scale * self.action
        return self.target
