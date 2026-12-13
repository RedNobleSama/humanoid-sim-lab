"""与仿真部署共用观测和 PD 的 29 轴 Gymnasium 任务，支持外部策略和专家动作。"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import gymnasium as gym
import mujoco as mj
import numpy as np
import yaml

from .policy import ASSETS
from .robot import Robot

COMMAND = (0.5, 0.0, 0.0)
# 按关节名称独立核对训练顺序。MJCF 中左右腿分支各自连续。
JOINTS = (
    "left_hip_pitch",
    "right_hip_pitch",
    "waist_yaw",
    "left_hip_roll",
    "right_hip_roll",
    "waist_roll",
    "left_hip_yaw",
    "right_hip_yaw",
    "waist_pitch",
    *[
        side + "_" + name
        for name in (
            "knee",
            "shoulder_pitch",
            "ankle_pitch",
            "shoulder_roll",
            "ankle_roll",
            "shoulder_yaw",
            "elbow",
            "wrist_roll",
            "wrist_pitch",
            "wrist_yaw",
        )
        for side in ("left", "right")
    ],
)
GROUPS = {
    "base_ang_vel": 3,
    "projected_gravity": 3,
    "velocity_commands": 3,
    "joint_pos_rel": 29,
    "joint_vel_rel": 29,
    "last_action": 29,
}


class GaitEnv(gym.Env):
    """一个进程一个 G1。step 不会自动重置，超时和跌倒分别报告。"""

    def __init__(self, horizon=300):
        if type(horizon) is not int or horizon < 1:
            raise ValueError("horizon 必须是正整数")
        self.horizon = horizon
        self.robot = Robot()
        self.action_space = gym.spaces.Box(-np.inf, np.inf, (29,), np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (480,), np.float32)
        self.done = True
        self.render_mode = None

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        if set(options) - {"command", "jitter"}:
            raise ValueError("reset 支持 command 与 jitter 选项")
        r = self.robot
        command = np.asarray(options.get("command", COMMAND), dtype=float)
        if command.shape == (3,):
            command = np.broadcast_to(command, (self.horizon, 3))
        if command.shape != (self.horizon, 3) or not np.isfinite(command).all():
            raise ValueError("command 应是三维指令或每步一条的有限指令序列")
        self.commands = np.clip(command, *r.policy.bounds.T)
        jitter = float(options.get("jitter", 0.0))
        if not 0 <= jitter <= 0.05:
            raise ValueError("jitter 应在 0 至 0.05 rad")
        r.reset()
        if jitter:
            angles = r.data.qpos[7:]
            angles[:] = np.clip(
                angles + self.np_random.uniform(-jitter, jitter, 29), *r.model.jnt_range[1:].T
            )
            mj.mj_forward(r.model, r.data)
        self.done = False
        obs = r.observation(self.commands[0])
        return obs.copy(), {"command": self.commands[0].copy()}

    def expert(self):
        """返回当前观测上的专家标签。重复查询不改变历史。"""
        if self.done:
            raise gym.error.ResetNeeded("请先调用 reset()")
        p = self.robot.policy
        return p.predict(p.observation)

    def step(self, action):
        if self.done:
            raise gym.error.ResetNeeded("请先调用 reset()")
        r = self.robot
        command = self.commands[r.ticks]
        r.step_action(command, action)
        terminated = bool(r.fallen)
        truncated = r.ticks >= self.horizon
        self.done = terminated or truncated
        # 这里的奖励用于独立练习。模仿学习直接监督原始动作。
        delta = r.velocity[:2] - command[:2]
        yaw_error = r.data.qvel[5] - command[2]
        tracking = np.exp(-4 * delta.dot(delta) - 2 * yaw_error**2)
        reward = -1.0 if terminated else float(tracking)
        obs = r.observation(self.commands[min(r.ticks, self.horizon - 1)])
        return (
            obs.copy(),
            reward,
            terminated,
            truncated,
            {
                "command": command.copy(),
                "height": float(r.data.qpos[2]),
                "time": r.ticks * r.dt,
            },
        )


def audit():
    """部署、训练两条闭环与按名称独立构造的观测逐项对照。"""
    env = GaitEnv()
    live = Robot()
    cfg = yaml.safe_load((ASSETS / "deploy.yaml").read_text())
    selected = np.array([live.names.index(n + "_joint") for n in JOINTS])
    p = live.policy
    model = live.model

    def check(condition, what):
        if not condition:
            raise ValueError(f"接口对照失败，检查{what}")

    check(np.array_equal(selected, p.ids), "关节名和电机编号")
    check(
        list(p.history) == list(GROUPS) and all(h.maxlen == 5 for h in p.history.values()),
        "观测分组",
    )
    check(p.dt == 0.02 and live.substeps == 10 and model.opt.timestep == 0.002, "频率")
    check(
        np.all(model.actuator_ctrllimited)
        and np.all(model.jnt_actfrclimited[1:])
        and np.array_equal(model.actuator_ctrlrange, model.jnt_actfrcrange[1:]),
        "力矩限制",
    )
    matched = 0

    def equal(label, a, b):
        check(np.array_equal(a, b), f"{label}，第 {matched + 1} 帧")

    equal("比例增益", p.kp, cfg["stiffness"])
    equal("微分增益", p.kd, cfg["damping"])
    groups = {}
    fields = []
    offset = 0
    for label, width in GROUPS.items():
        fields.append({"name": label, "start": offset, "stop": offset + width * 5})
        offset += width * 5
        groups[label] = []
    rest = np.array(cfg["default_joint_pos"])
    spec = cfg["actions"]["JointPositionAction"]
    action = np.zeros(29)
    obs, _ = env.reset()
    sample = {}
    for index in range(env.horizon):
        data = live.data
        blocks = [
            data.qvel[3:6] * 0.2,
            -data.body("pelvis").xmat[6:9],
            np.array(COMMAND),
            data.qpos[7 + selected] - rest,
            data.qvel[6 + selected] * 0.05,
            action,
        ]
        for series, block in zip(groups.values(), blocks, strict=True):
            series.append(block.copy())
            if len(series) == 1:
                series[:] = series * 5
            series[:] = series[-5:]
        expected = np.concatenate([np.ravel(series) for series in groups.values()]).astype(
            np.float32
        )
        equal("480 维历史观测", obs, expected)
        action = env.expert()
        target = np.array(spec["offset"]) + np.array(spec["scale"]) * action
        live.step(COMMAND)
        equal("部署输入", p.observation, obs)
        equal("策略动作", p.action, action)
        equal("目标角", p.target[selected], target)
        next_obs, _, fell, timed_out, _ = env.step(action)
        equal("基座和关节位置", data.qpos, env.robot.data.qpos)
        equal("全部速度", data.qvel, env.robot.data.qvel)
        equal("力矩", data.actuator_force, env.robot.data.actuator_force)
        check(not fell and timed_out == (index + 1 == env.horizon), "回合终止")
        check(np.all(np.abs(data.actuator_force) <= model.actuator_ctrlrange[:, 1]), "实际力矩")
        if index == 49:
            sample = {"input_s": 0.98, "result_s": 1.0, "obs": obs.tolist(), "joints": []}
            for i, j in enumerate(selected.tolist()):
                sample["joints"].append(
                    {
                        "name": live.names[j],
                        "policy_index": i,
                        "motor_index": j,
                        "action": float(action[i]),
                        "offset_rad": spec["offset"][i],
                        "scale": spec["scale"][i],
                        "target_rad": target[i],
                        "actual_rad": data.qpos[7 + j],
                        "kp": p.kp[j],
                        "kd": p.kd[j],
                        "effort_nm": data.actuator_force[j],
                        "limit_nm": model.actuator_ctrlrange[j, 1],
                    }
                )
        matched += 1
        obs = next_obs
    env.reset()
    start = perf_counter()
    for _ in range(env.horizon):
        env.step(env.expert())
    rate = env.horizon / (perf_counter() - start)
    env.close()
    return {
        "matched": matched,
        "control_hz": 50,
        "physics_hz": 500,
        "observations": fields,
        "sample": sample,
        "steps_per_second": rate,
        "speedup": rate / 50,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, prog="./sim gait")
    parser.add_argument("--json", type=Path, help="导出 0.98 秒的全部输入与 1.00 秒的关节对照")
    args = parser.parse_args()
    if args.json and args.json.exists():
        parser.error("文件已存在，请使用新文件名")
    report = audit()
    print(f"两条闭环的 {report['matched']} 帧观测、动作、目标角、位置、速度与力矩逐项相同。")
    print("分组范围为 Python 左闭右开切片，每组从最旧到最新排 5 帧。")
    for field in report["observations"]:
        print(f"  {field['name']:<22} [{field['start']:>3}:{field['stop']:>3}]")
    knee = report["sample"]["joints"][9]
    print(
        f"左膝策略下标 {knee['policy_index']} → 电机下标 {knee['motor_index']}。"
        f"目标 {knee['target_rad']:.5f} rad，实测 {knee['actual_rad']:.5f} rad，限幅 ±{knee['limit_nm']:g} N·m。"
    )
    print(
        f"单环境含专家推理 {report['steps_per_second']:.0f} 步/秒，约为实时的 {report['speedup']:.1f} 倍。"
    )
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        with args.json.open("x") as stream:
            json.dump(report, stream, allow_nan=False, ensure_ascii=False, indent=2)
        print("已导出", args.json)


if __name__ == "__main__":
    main()
