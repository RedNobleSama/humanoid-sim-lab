"""在独立的 MuJoCo 模型中一次改变一个条件。每个种子始终对应同一初始关节偏移。"""

import csv
import hashlib
import io
from collections import deque
from dataclasses import dataclass

import mujoco as mj
import numpy as np

from isaac.measure import SECONDS, TICKS, first_violation, pose, protocol, trajectory
from robots import DEFAULT

from .robot import STOP, Robot
from .trace import VERSION, Sampler

SEEDS = (11, 23, 37, 41, 53, 67, 79, 89)
POLICIES = ("expert", "student")
JITTER = 0.015


@dataclass(frozen=True)
class Condition:
    label: str
    friction: float = 1.0
    base_ratio: float = 1.0
    command_ticks: int = 0
    action_ticks: int = 0
    observation_ticks: int = 0


CONDITIONS = {
    "base": Condition("基线"),
    **{f"grip{n:02d}": Condition(f"足底摩擦 {n / 100:.2f}", friction=n / 100) for n in (50, 20, 5)},
    **{f"mass{n}": Condition(f"基座质量 ×{n / 10:g}", base_ratio=n / 10) for n in (15, 20, 30)},
    **{
        f"cmd{ms}": Condition(f"速度指令晚 {ms} ms", command_ticks=ms // 20)
        for ms in (100, 400, 800)
    },
    **{f"act{ms}": Condition(f"关节目标晚 {ms} ms", action_ticks=ms // 20) for ms in (20, 40, 80)},
    **{
        f"obs{ms}": Condition(f"整帧观测晚 {ms} ms", observation_ticks=ms // 20)
        for ms in (20, 40, 80)
    },
}


def feet_ids(model, spec):
    bodies = {model.body(name).id for name in spec.feet}
    return [
        i
        for i in range(model.ngeom)
        if model.geom_bodyid[i] in bodies and (model.geom_contype[i] or model.geom_conaffinity[i])
    ]


def prepare(code, model_file=None, *, robot=DEFAULT):
    condition = CONDITIONS[code]
    robot = Robot(model_file, robot=robot)
    model, spec = robot.model, robot.spec
    floor = model.geom(spec.floor).id
    feet = feet_ids(model, spec)
    ids = [floor, *feet]
    if (
        {model.geom_bodyid[i] for i in feet} != {model.body(name).id for name in spec.feet}
        or not np.all(model.geom_friction[ids, 0] == 1)
        or robot.dt != 0.02
    ):
        raise ValueError("模型接触参数或采样周期已改变，请复核扰动协议")
    # 两侧的接触材料取相同滑动摩擦，随后从实际接触记录验证。
    model.geom_friction[ids, 0] = condition.friction
    if condition.base_ratio != 1:
        # 固定几何外形与质心，调整浮动基座刚体密度。转动惯量随质量同比缩放。
        base = model.body(spec.base).id
        model.body_mass[base] *= condition.base_ratio
        model.body_inertia[base] *= condition.base_ratio
        mj.mj_setConst(model, robot.data)
    return robot


def score(rows, robot):
    cases, height = protocol(robot)
    walk = cases["walk"]
    metrics, errors = trajectory(walk, rows, robot=robot)
    failure = first_violation(rows, height, not errors)
    reason = None
    if failure is not None:
        z, up = rows[failure][3], rows[failure][5]
        if not height[0] <= z <= height[1]:
            reason = f"基座高度 {z:.5f} m 超出 [{height[0]:.2f}, {height[1]:.2f}] m"
        elif up < 0.5:
            reason = f"机身向上轴的竖直分量 {up:.5f} 低于 0.5"
        else:
            reason = errors[0].removeprefix("MuJoCo ")
    return {
        **metrics,
        "failure_s": None if failure is None else rows[failure][0],
        "failure_reason": reason,
        "speed_error": abs(metrics["x"] / SECONDS - walk.speed),
        "errors": errors,
        "passed": not errors,
    }


def trace_score(data):
    """从 CSV 重新计算指标与异常时刻。全程采样包括首次跌倒后的帧。"""
    if data.version != VERSION or len(data.frames) != TICKS:
        raise ValueError(f"扰动回放需要 {TICKS} 帧 MuJoCo 完整记录")
    rows = []
    for frame in data.frames:
        w, x, y, z = frame["quat"]
        rows.append([frame["t"], *pose(frame["position"], (x, y, z, w))])
    return score(rows, data.robot)


def episode(robot, code, seed):
    c = CONDITIONS[code]
    spec = robot.spec
    walk = protocol(spec.key)[0]["walk"]
    robot.reset()
    d = robot.data
    d.qpos[7:] = np.clip(
        d.qpos[7:] + np.random.default_rng(seed).uniform(-JITTER, JITTER, spec.axes),
        *robot.model.jnt_range[1:].T,
    )
    mj.mj_forward(robot.model, d)
    initial = hashlib.sha256(d.qpos.tobytes() + d.qvel.tobytes()).hexdigest()
    sampler = Sampler(robot)
    feet = set(feet_ids(robot.model, spec))
    timeline = io.StringIO(newline="")
    writer = csv.writer(timeline)
    writer.writerow(sampler.header)
    queue = deque(np.zeros(spec.actions, dtype=np.float32) for _ in range(c.action_ticks))
    rows = []
    friction = None
    for tick in range(TICKS):
        command = STOP if tick < c.command_ticks else (walk.speed, 0.0, 0.0)
        if c.action_ticks:
            # 启动阶段保持默认目标。下一帧的 last_action 仍表示已送到 PD 的动作。
            obs = robot.observation(robot.policy.command(command))
            queue.append(robot.policy.predict(obs))
            robot.step_action(command, queue.popleft())
        elif c.observation_ticks:
            # 延迟完整的策略输入，保留原来的历史顺序。启动时重复第一帧，PD 仍读当前 q 和 dq。
            obs = robot.observation(robot.policy.command(command)).copy()
            if tick == 0:
                queue.extend([obs] * c.observation_ticks)
            queue.append(obs)
            robot.step_action(command, robot.policy.predict(queue.popleft()))
        else:
            robot.step(command)
        if friction is None:
            for contact in d.contact:
                a, b = map(int, contact.geom)
                if (a == sampler.floor and b in feet) or (b == sampler.floor and a in feet):
                    friction = float(contact.friction[0])
                    if friction != c.friction or contact.friction[1] != c.friction:
                        raise ValueError("实测接触摩擦与设定不符")
                    break
        writer.writerow(sampler.sample(active=True))
        w, x, y, z = d.qpos[3:7]
        rows.append([round((tick + 1) * robot.dt, 5), *pose(d.qpos[:3], (x, y, z, w))])
    if friction is None:
        raise ValueError("没有观测到足底与地面接触")
    content = timeline.getvalue().encode("utf-8")
    result = {
        "seed": seed,
        "initial": initial,
        "friction": friction,
        "base_kg": float(robot.model.body_mass[robot.model.body(spec.base).id]),
        **score(rows, spec.key),
        "sha256": hashlib.sha256(content).hexdigest(),
    }
    return result, content
