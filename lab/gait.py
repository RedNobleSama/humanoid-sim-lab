"""与仿真部署共用观测和 PD 的多机型 Gymnasium 任务，支持外部策略和专家动作。"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import gymnasium as gym
import mujoco as mj
import numpy as np
import yaml

from robots import DEFAULT, add_robot, get_robot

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
    """每个环境对应一个机器人。step 不会自动重置，超时和跌倒分别报告。"""

    def __init__(self, horizon=300, *, robot=DEFAULT):
        if type(horizon) is not int or horizon < 1:
            raise ValueError("horizon 必须是正整数")
        self.horizon = horizon
        self.robot = Robot(robot=robot)
        spec = self.robot.spec
        self.action_space = gym.spaces.Box(-np.inf, np.inf, (spec.actions,), np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (spec.observations,), np.float32)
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
                angles + self.np_random.uniform(-jitter, jitter, r.spec.axes),
                *r.model.jnt_range[1:].T,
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


def configuration(robot):
    """按已核对的部署顺序独立构造映射，避免训练与部署一起读错同一张表。"""
    key = robot.spec.key
    if key == "g1":
        cfg = yaml.safe_load((ASSETS / "deploy.yaml").read_text())
        action = cfg["actions"]["JointPositionAction"]
        ids = [robot.names.index(n + "_joint") for n in JOINTS]
        if not np.array_equal(robot.policy.kp, cfg["stiffness"]) or not np.array_equal(
            robot.policy.kd, cfg["damping"]
        ):
            raise ValueError("G1 部署增益不符")
        return (
            np.array(ids),
            np.array(cfg["default_joint_pos"]),
            np.array(action["offset"]),
            np.array(action["scale"]),
            5,
        )
    if key == "t1":
        ids = np.array([2, 6, 10, 3, 7, 11, 17, 4, 8, 12, 18, 5, 9, 13, 19, 14, 20, 15, 21, 16, 22])
        rest = np.array(
            [
                0.2,
                0.2,
                0,
                -1.3,
                1.3,
                -0.2,
                -0.2,
                0,
                0,
                0,
                0,
                -0.5,
                0.5,
                0,
                0,
                0.4,
                0.4,
                -0.2,
                -0.2,
                0,
                0,
            ]
        )
        return ids, rest, rest, np.full(21, 0.25), 10
    if key == "n1":
        rest = np.deg2rad([-14, 0, 0, 29.5, 0, -13.7] * 2 + [0])
        return np.arange(13), rest, rest, np.ones(13), 20
    raise ValueError("尚未核对该机型的训练接口")


def expected_observations(robot, selected, rest, depth):
    """逐帧从原始物理量和上次动作重建输入，独立于训练环境的 observe。"""
    key = robot.spec.key
    history = []
    action = np.zeros(len(selected))
    while True:
        d = robot.data
        angular, gravity, command = (
            d.qvel[3:6],
            -d.body(robot.spec.base).xmat[6:9],
            np.array(COMMAND),
        )
        q, dq = d.qpos[7 + selected] - rest, d.qvel[6 + selected]
        if key == "g1":
            blocks = [angular * 0.2, gravity, command, q, dq * 0.05, action]
            history = (history + [blocks])[-depth:] if history else [blocks] * depth
            flat = np.concatenate([np.ravel(group) for group in zip(*history, strict=True)])
        else:
            if key == "t1":
                frame = [angular, gravity, command, q, dq, action]
            else:
                frame = [command * [1, 1, 0.25], angular * 0.25, gravity, q, dq * 0.1, action]
            history = (history + [np.concatenate(frame).clip(-100, 100)])[-depth:]
            values = np.concatenate(history)
            flat = np.pad(values, (robot.spec.observations - len(values), 0))
        action = yield flat.astype(np.float32)


def audit(robot=DEFAULT):
    """逐项比对部署、训练两条闭环与另行构造的观测。"""
    env = GaitEnv(robot=robot)
    live = Robot(robot=robot)
    selected, rest, offset, scale, depth = configuration(live)
    p = live.policy
    model = live.model
    n = live.spec.actions
    held = np.setdiff1d(np.arange(live.spec.axes), selected)
    caps = np.where(
        model.actuator_ctrllimited, model.actuator_ctrlrange[:, 1], model.actuator_forcerange[:, 1]
    )

    def check(condition, what):
        if not condition:
            raise ValueError(f"接口对照失败，检查{what}")

    check(np.array_equal(selected, p.ids), "关节名和电机编号")
    check(p.dt == 0.02 and live.substeps == 10 and model.opt.timestep == 0.002, "频率")
    check(np.all(caps > 0), "力矩限幅")
    if robot == "g1":
        check(
            list(p.history) == list(GROUPS) and all(h.maxlen == depth for h in p.history.values()),
            "观测分组",
        )
        check(
            np.all(model.actuator_ctrllimited)
            and np.all(model.jnt_actfrclimited[1:])
            and np.array_equal(model.actuator_ctrlrange, model.jnt_actfrcrange[1:]),
            "力矩限制",
        )
    elif robot == "t1":
        check(np.all(model.actuator_forcelimited) and held.tolist() == [0, 1], "头部与力矩限制")
    else:
        check(
            np.all(model.actuator_ctrllimited) and held.tolist() == list(range(13, 23)),
            "双臂与力矩限制",
        )
    matched = 0

    def equal(label, a, b):
        check(np.array_equal(a, b), f"{label}，第 {matched + 1} 帧")

    equal("初态", p.target[selected], rest)
    fields = []
    start = 0
    groups = (
        list(GROUPS)
        if robot != "n1"
        else ["velocity_commands", "base_ang_vel", "projected_gravity", *list(GROUPS)[3:]]
    )
    for label in groups:
        width = (3 if GROUPS[label] == 3 else n) * (depth if robot == "g1" else 1)
        fields.append({"name": label, "start": start, "stop": start + width})
        start += width
    oracle = expected_observations(live, selected, rest, depth)
    expected = next(oracle)
    obs, _ = env.reset()
    sample = {}
    for index in range(env.horizon):
        data = live.data
        equal(f"{live.spec.observations} 维历史观测", obs, expected)
        action = env.expert()
        target = offset + scale * action
        live.step(COMMAND)
        equal("部署输入", p.observation, obs)
        equal("策略动作", p.action, action)
        equal("目标角", p.target[selected], target)
        equal("非动作关节保持", p.target[held], np.zeros(len(held)))
        expected = oracle.send(action)
        next_obs, _, fell, timed_out, _ = env.step(action)
        equal("基座和关节位置", data.qpos, env.robot.data.qpos)
        equal("全部速度", data.qvel, env.robot.data.qvel)
        equal("力矩", data.actuator_force, env.robot.data.actuator_force)
        check(not fell and timed_out == (index + 1 == env.horizon), "回合终止")
        check(np.all(np.abs(data.actuator_force) <= caps), "实际力矩")
        if index == 49:
            sample = {"input_s": 0.98, "result_s": 1.0, "obs": obs.tolist(), "joints": []}
            for i, j in enumerate(selected.tolist()):
                sample["joints"].append(
                    {
                        "name": live.names[j],
                        "policy_index": i,
                        "motor_index": j,
                        "action": float(action[i]),
                        "offset_rad": offset[i],
                        "scale": scale[i],
                        "target_rad": target[i],
                        "actual_rad": data.qpos[7 + j],
                        "kp": p.kp[j],
                        "kd": p.kd[j],
                        "effort_nm": data.actuator_force[j],
                        "limit_nm": caps[j],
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
        "robot": robot,
        "stack": depth,
        "held": [live.names[i] for i in held],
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
    add_robot(parser)
    args = parser.parse_args()
    if args.json and args.json.exists():
        parser.error("文件已存在，请使用新文件名")
    report = audit(args.robot)
    spec = get_robot(args.robot)
    print(
        f"{spec.label} · {spec.observations} 维观测 · {spec.actions} 维动作 · {len(report['held'])} 轴保持"
    )
    print(f"两条闭环的 {report['matched']} 帧观测、动作、目标角、位置、速度与力矩逐项相同。")
    if args.robot == DEFAULT:
        print("分组范围为 Python 左闭右开切片，每组从最旧到最新排 5 帧。")
    else:
        print(f"下表为单帧切片，共 {report['stack']} 帧，由旧到新排列，复位时在前面补零。")
    for field in report["observations"]:
        print(f"  {field['name']:<22} [{field['start']:>3}:{field['stop']:>3}]")
    knee = next(j for j in report["sample"]["joints"] if j["name"] == spec.knees[0])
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
