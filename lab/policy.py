"""读取宇树发布的速度策略和部署参数。策略只接收仿真观测。"""

from collections import deque
from pathlib import Path

import numpy as np
import onnxruntime as ort
import yaml

ASSETS = Path(__file__).resolve().parents[1] / ".local" / "unitree"


class VelocityPolicy:
    """控制器每 20 ms 给出一次目标角度，关节力矩由物理循环计算。"""

    def __init__(self, model_file=None):
        self.model_file = model_file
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
            str(model_file or ASSETS / "policy.onnx"), opts, providers=["CPUExecutionProvider"]
        )
        if (
            self.session.get_inputs()[0].name != "obs"
            or self.session.get_inputs()[0].shape != [1, 480]
            or self.session.get_outputs()[0].name != "actions"
            or self.session.get_outputs()[0].shape != [1, 29]
        ):
            raise ValueError("模型应接收 obs[1,480] 并返回 actions[1,29]")
        self.reset()

    def reset(self):
        self.observation = None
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

    def torque(self, target, q, dq):
        """仿真关节 PD。力矩上限由各仿真后端按照 G1 XML 施加。"""
        return self.kp * (target - q) - self.kd * dq

    def observe(self, angular, gravity, velocity, q, dq):
        """每个控制时刻只调用一次。分组更新历史并返回模型输入。"""
        # angular 和 gravity 位于机身系。两种仿真器都先把关节转换到电机顺序。
        obs = {
            "base_ang_vel": angular,
            "projected_gravity": gravity,
            "velocity_commands": velocity,
            "joint_pos_rel": q[self.ids] - self.rest,
            "joint_vel_rel": dq[self.ids],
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
        self.observation = x.astype(np.float32)
        return self.observation

    def predict(self, observation):
        """只查询动作，不推进历史。可以在同一状态下向不同策略提问。"""
        return self.session.run(["actions"], {"obs": observation[None]})[0][0]

    def infer(self, angular, gravity, velocity, q, dq):
        state = self.observe(angular, gravity, velocity, q, dq)
        return self.set_action(self.predict(state))

    def set_action(self, action):
        """策略顺序的无量纲动作 → 电机顺序的目标角度，供 10 个物理子步复用。"""
        values = np.asarray(action, dtype=np.float32)
        if values.shape != (29,) or not np.isfinite(values).all():
            raise ValueError("策略动作必须是 29 个有限数值")
        self.action = values.copy()
        self.target[self.ids] = self.offset + self.scale * self.action
        return self.target
