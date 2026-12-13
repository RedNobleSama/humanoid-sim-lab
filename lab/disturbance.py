"""在独立的 MuJoCo 模型中一次改变一个条件。每个种子始终对应同一初始关节偏移。"""

import csv
import hashlib
import io
from collections import deque
from dataclasses import dataclass

import mujoco as mj
import numpy as np

from isaac.measure import CASES, SECONDS, TICKS, pose, trajectory

from .robot import STOP, Robot
from .trace import Sampler

WALK = CASES["walk"]
SEEDS = (11, 23, 37, 41, 53, 67, 79, 89)
POLICIES = ("expert", "student")
JITTER = 0.015


@dataclass(frozen=True)
class Condition:
    label: str
    friction: float = 1.0
    pelvis_ratio: float = 1.0
    command_ticks: int = 0
    action_ticks: int = 0


CONDITIONS = {
    "base": Condition("基线"),
    **{f"grip{n:02d}": Condition(f"足底摩擦 {n / 100:.2f}", friction=n / 100) for n in (50, 20, 5)},
    **{f"mass{n}": Condition(f"骨盆质量 ×{n / 10:g}", pelvis_ratio=n / 10) for n in (15, 20, 30)},
    **{
        f"cmd{ms}": Condition(f"速度指令晚 {ms} ms", command_ticks=ms // 20)
        for ms in (100, 400, 800)
    },
    **{f"act{ms}": Condition(f"关节目标晚 {ms} ms", action_ticks=ms // 20) for ms in (20, 40, 80)},
}


def feet_ids(model):
    bodies = {model.body(s + "_ankle_roll_link").id for s in ("left", "right")}
    return [
        i
        for i in range(model.ngeom)
        if model.geom_bodyid[i] in bodies and (model.geom_contype[i] or model.geom_conaffinity[i])
    ]


def prepare(code, model_file=None):
    condition = CONDITIONS[code]
    robot = Robot(model_file)
    model = robot.model
    ids = [model.geom("floor").id, *feet_ids(model)]
    if len(ids) != 9 or not np.all(model.geom_friction[ids, 0] == 1) or robot.dt != 0.02:
        raise ValueError("模型接触参数或采样周期已改变，请复核扰动协议")
    # 两侧的接触材料取相同滑动摩擦，随后从实际接触记录验证。
    model.geom_friction[ids, 0] = condition.friction
    if condition.pelvis_ratio != 1:
        # 固定几何外形与质心，调整骨盆刚体密度。转动惯量随质量同比缩放。
        pelvis = model.body("pelvis").id
        model.body_mass[pelvis] *= condition.pelvis_ratio
        model.body_inertia[pelvis] *= condition.pelvis_ratio
        mj.mj_setConst(model, robot.data)
    return robot


def episode(robot, code, seed):
    c = CONDITIONS[code]
    robot.reset()
    d = robot.data
    d.qpos[7:] += np.random.default_rng(seed).uniform(-JITTER, JITTER, 29)
    mj.mj_forward(robot.model, d)
    initial = hashlib.sha256(d.qpos.tobytes() + d.qvel.tobytes()).hexdigest()
    sampler = Sampler(robot)
    feet = set(feet_ids(robot.model))
    timeline = io.StringIO(newline="")
    writer = csv.writer(timeline)
    writer.writerow(sampler.header)
    queue = deque([np.zeros(29, dtype=np.float32) for _ in range(c.action_ticks)])
    rows = []
    friction = None
    for tick in range(TICKS):
        command = STOP if tick < c.command_ticks else (WALK.speed, 0.0, 0.0)
        if c.action_ticks:
            # 启动阶段保持默认目标。下一帧的 last_action 仍表示已送到 PD 的动作。
            obs = robot.observation(robot.policy.command(command))
            queue.append(robot.policy.predict(obs))
            robot.step_action(command, queue.popleft())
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
    metrics, errors = trajectory(WALK, rows)
    content = timeline.getvalue().encode("utf-8")
    result = {
        "seed": seed,
        "initial": initial,
        "friction": friction,
        **metrics,
        "speed_error": abs(metrics["x"] / SECONDS - WALK.speed),
        "errors": errors,
        "passed": not errors,
        "sha256": hashlib.sha256(content).hexdigest(),
    }
    return result, content
