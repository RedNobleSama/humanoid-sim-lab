"""50 Hz 步态记录。保留第一版的全部列与顺序，尾部增加姿态和控制采样。"""

import csv
import math
from dataclasses import dataclass

import mujoco as mj
import numpy as np

from robots import DEFAULT, ROBOTS, get_robot

VERSION = 2  # MuJoCo 完整记录
LAB_VERSION = 3  # 独立后端没有足底传感器，显式记录后端，省去足底字段
DT = 0.02
CONTACT_N = 1.0
BASE = (
    "time_s",
    "cmd_vx",
    "cmd_vy",
    "cmd_wz",
    "world_x",
    "world_y",
    "height_m",
    "body_vx",
    "body_vy",
    "body_vz",
)
EXTRA = (
    "trace_version",
    "base_qw",
    "base_qx",
    "base_qy",
    "base_qz",
    "active",
    "left_foot_n",
    "right_foot_n",
)


def columns(names, *, version=VERSION):
    basic = [*BASE, *names]
    if version == 1:
        return basic
    if version not in (VERSION, LAB_VERSION):
        raise ValueError("未知的轨迹版本")
    extras = EXTRA if version == VERSION else (*EXTRA[:6], "backend")
    return [*basic, *extras, *("target_" + n for n in names), *("effort_" + n for n in names)]


def lab_sample(state, backend, target):
    """v3 保存实际的世界位姿、机身速度和关节信号，缺测的足底力不填零。"""
    return [
        state["time"],
        *state["command"],
        *state["position"],
        *state["linear"],
        *state["q"],
        LAB_VERSION,
        *state["quaternion"],
        1,
        backend,
        *target,
        *state["effort"],
    ]


class Sampler:
    """读取当前控制周期结束时的状态，不推进物理或更新策略。"""

    def __init__(self, robot):
        self.robot = robot
        model = robot.model
        self.floor = model.geom(robot.spec.floor).id
        self.feet = {model.body(name).id: i for i, name in enumerate(robot.spec.feet)}
        self.header = columns(robot.names)
        if (
            robot.dt != DT
            or not np.all(model.actuator_gear[:, 0] == 1)
            or not np.all(model.actuator_gear[:, 1:] == 0)
        ):
            raise ValueError(f"请核对 {robot.spec.label} 采样周期和直驱电机传动比")

    def loads(self):
        """两只脚各自与地面的法向力之和 (N)。排除自碰撞和身体其他部位。"""
        m, d = self.robot.model, self.robot.data
        values = [0.0, 0.0]
        wrench = np.empty(6)
        for index, contact in enumerate(d.contact):
            a, b = contact.geom
            if self.floor != a and self.floor != b:
                continue
            foot = self.feet.get(m.geom_bodyid[b if a == self.floor else a])
            if foot is not None and contact.efc_address >= 0:
                mj.mj_contactForce(m, d, index, wrench)
                values[foot] += float(wrench[0])
        return values

    def sample(self, *, active):
        r = self.robot
        d = r.data
        # 电机关闭时无有效位置指令。留空，避免沿用历史目标或伪造零目标。
        targets = r.policy.target if active else [None] * len(r.names)
        return [
            round(d.time, 6),
            *r.cmd,
            *d.qpos[:3],
            *r.velocity,
            *d.qpos[7:],
            VERSION,
            *d.qpos[3:7],
            int(active),
            *self.loads(),
            *targets,
            *d.actuator_force,
        ]


@dataclass(frozen=True)
class Trace:
    names: list[str]
    version: int
    frames: list[dict]
    robot: str = DEFAULT

    def locate(self, seconds):
        if seconds is None:
            return min(49, len(self.frames) - 1)
        start, end = self.frames[0]["t"], self.frames[-1]["t"]
        if not math.isfinite(seconds) or not start <= seconds <= end:
            raise ValueError(f"时间应在 {start:.2f} 至 {end:.2f} s 范围内")
        # 取最接近的采样点，正中间选较晚一帧。原始 CSV 从 0.02 s 开始。
        return min(len(self.frames) - 1, math.floor(seconds / DT + 0.5 + 1e-9) - 1)


def parse(stream, names=None, *, robot=None):
    reader = csv.reader(stream, strict=True)
    try:
        header = next(reader, None)
        # T1 和 N1 同为 23 轴。逐项核对名称与顺序，并允许其他机型安装不完整。
        from .geometry import joint_names

        candidates = []
        for key in ROBOTS if robot is None else [robot]:
            spec = get_robot(key)
            if not header or len(header) not in {
                len(columns([""] * spec.axes, version=v)) for v in (1, VERSION, LAB_VERSION)
            }:
                continue
            if not (spec.assets / spec.scene).is_file():
                continue
            try:
                expected = joint_names(key)
            except (OSError, ValueError):
                if robot is not None:
                    raise
                continue
            if names is not None and list(names) != expected:
                continue
            for version in (1, VERSION, LAB_VERSION):
                if header == columns(expected, version=version):
                    candidates.append((key, expected, version))
        if len(candidates) != 1:
            raise ValueError("无法唯一匹配 CSV 的关节名称、顺序与格式，请核对 --robot 和模型资源")
        robot, names, version = candidates[0]
        frames = []
        for row in reader:
            try:
                if len(row) != len(header):
                    raise ValueError("列数与表头不符")
                frame = decode(row, version, len(frames) + 1, len(names))
                if frames and frame.get("backend") != frames[0].get("backend"):
                    raise ValueError("同一份记录不能混用多个物理后端")
                frames.append(frame)
            except ValueError as exc:
                raise ValueError(f"CSV 第 {reader.line_num} 行，{exc}") from exc
    except csv.Error as exc:
        raise ValueError(f"CSV 第 {reader.line_num} 行，无法解析数据") from exc
    if not frames:
        raise ValueError("步态记录没有采样")
    return Trace(names, version, frames, robot)


def decode(row, version, tick, count):
    def numbers(values):
        try:
            data = [float(value) for value in values]
        except (TypeError, ValueError):
            raise ValueError("采样字段缺失或不是数值") from None
        if not all(map(math.isfinite, data)):
            raise ValueError("采样必须是有限数值")
        return data

    split = len(BASE) + count
    values = numbers(row[:split])
    t = values[0]
    if not math.isclose(t, tick * DT, rel_tol=0, abs_tol=1e-8):
        raise ValueError(f"时间异常，应为 {tick * DT:.2f} s，实际为 {t:g} s。请检查漏帧或重复帧")
    frame = {
        "t": t,
        "cmd": values[1:4],
        "position": values[4:7],
        "velocity": values[7:10],
        "q": values[10:],
    }
    if version == 1:
        return frame
    extra = numbers(row[split : split + 6])
    if extra[0] != version or extra[5] not in (0, 1):
        raise ValueError("采样版本或电机开关无效")
    quat, active = extra[1:5], bool(extra[5])
    if abs(math.hypot(*quat) - 1) > 1e-6:
        raise ValueError("基座四元数不是单位四元数")
    if version == LAB_VERSION:
        feet = None
        backend = row[split + 6]
        if backend not in ("physx", "newton") or not active:
            raise ValueError("独立后端或电机状态无效")
        frame["backend"] = backend
    else:
        feet = numbers(row[split + 6 : split + 8])
        if min(feet) < 0:
            raise ValueError("地面法向力不能为负")
    targets, effort = row[-2 * count : -count], numbers(row[-count:])
    if not active and (any(targets) or any(effort)):
        raise ValueError("撤力时目标列应为空，电机力矩应为零")
    frame.update(
        quat=quat,
        active=active,
        feet=feet,
        target=numbers(targets) if active else None,
        effort=effort,
    )
    return frame
