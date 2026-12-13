"""固定基座、关闭重力与碰撞，观察单个关节跟踪平滑目标时的角度和力矩。"""

import argparse
import csv
import hashlib
import io
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import mujoco as mj
import numpy as np

from robots import DEFAULT, add_robot, get_robot

from . import geometry, replay

DEFAULT_JOINT = "left_hip_pitch_joint"
DT = 0.02
TICKS = 200
HEIGHT = 0.90


@dataclass(frozen=True)
class Rig:
    model: mj.MjModel
    joints: dict
    fingerprint: str


@lru_cache(maxsize=8)
def rig(robot):
    """只复用只读模型。每次试验创建全新的 MjData，不复用在线仿真实例的状态。"""
    spec = get_robot(robot)
    spec.check_assets()
    names = geometry.joint_names(robot)
    controller = spec.policy(names, None)
    xml = mj.MjSpec.from_file(str(spec.assets / spec.scene))
    for key in list(xml.keys):
        xml.delete(key)
    free = xml.joints[0]
    if free.type != mj.mjtJoint.mjJNT_FREE:
        raise ValueError("首个关节必须是浮动基座")
    xml.delete(free)
    xml.body(spec.base).pos[2] = HEIGHT
    xml.option.gravity[:] = 0
    xml.option.disableflags |= int(mj.mjtDisableBit.mjDSBL_CONTACT)
    m = xml.compile()
    if (
        (m.nu, m.nv, m.nq, m.njnt) != (spec.axes,) * 4
        or names != [m.joint(i).name for i in range(m.nu)]
        or not np.all(m.jnt_type == mj.mjtJoint.mjJNT_HINGE)
        or not np.all(m.jnt_limited)
        or not np.array_equal(m.actuator_trnid[:, 0], np.arange(m.nu))
        or not np.all(m.actuator_gear == [1, 0, 0, 0, 0, 0])
        or not np.isclose(round(DT / m.opt.timestep) * m.opt.timestep, DT)
    ):
        raise ValueError("固定基座后关节顺序、限位或步长不匹配")
    actions = {motor: i for i, motor in enumerate(controller.ids)}
    joints = {}
    for i, name in enumerate(names):
        low, high = np.rad2deg(m.jnt_range[i]).tolist()
        rest = math.degrees(controller.target[i])  # G1 的 rest 使用策略顺序，target 才是电机顺序。
        limits = m.actuator_ctrlrange[i] if m.actuator_ctrllimited[i] else m.actuator_forcerange[i]
        joints[name] = {
            "motor": i,
            "action": actions.get(i),
            "rest": rest,
            "axis": m.jnt_axis[i].tolist(),
            "limits": [low, high],
            "torque": limits.tolist(),
            "range": [max(-45, math.ceil(low - rest)), min(45, math.floor(high - rest))],
            "kp": float(controller.kp[i]),
            "kd": float(controller.kd[i]),
        }
    digest = hashlib.sha256(spec.manifest.read_bytes() + replay.encode(joints).encode()).hexdigest()
    return Rig(m, joints, digest)


def settings(robot, name, degrees, gain):
    setup = rig(robot)
    if name not in setup.joints:
        raise ValueError(f"未知关节，请用 ./sim joint --robot {robot} --list 查看")
    joint = setup.joints[name]
    lo, hi = joint["range"]
    if degrees is None:
        degrees = min(20, hi) if hi >= 10 or hi >= -lo else max(-20, lo)
    if not lo <= degrees <= hi:
        raise ValueError(f"角度增量应在 {lo}° 到 {hi}° 之间，不能超过模型限位")
    if not 0.5 <= gain <= 1.5:
        raise ValueError("Kp 倍率应为 0.5 到 1.5")
    return setup, joint, float(degrees)


def target_angle(seconds, rest, delta):
    """五次多项式。起点和终点的一阶与二阶导数均为零。"""
    u = min(1.0, max(0.0, min(seconds, 4.0 - seconds) - 0.5))
    return rest + delta * u**3 * (10 - 15 * u + 6 * u**2)


def sample(robot, name=DEFAULT_JOINT, degrees=None, gain=1.0):
    setup, joint, degrees = settings(robot, name, degrees, gain)
    motor = joint["motor"]
    m = setup.model
    d = mj.MjData(m)
    rest, kp, kd = np.array([[v[k] for k in ("rest", "kp", "kd")] for v in setup.joints.values()]).T
    kp[motor] *= gain
    d.qpos[:] = target = np.deg2rad(rest)
    steps = round(DT / m.opt.timestep)
    rows = []
    for substep in range(TICKS * steps + 1):
        seconds = substep * m.opt.timestep
        target[motor] = math.radians(target_angle(seconds, joint["rest"], degrees))
        d.ctrl[:] = kp * (target - d.qpos) - kd * d.qvel
        if substep % steps == 0:
            # 同一时间戳下重新计算限幅后的实际驱动力矩，再推进下一步。
            mj.mj_forward(m, d)
            if abs(d.time - seconds) > 1e-6 or not np.isfinite(d.qpos).all():
                raise ValueError("仿真状态异常，请减小幅度或增益")
            rows.append(
                [round(seconds, 6), target[motor], d.qvel[motor], d.qfrc_actuator[motor], *d.qpos]
            )
        if substep < TICKS * steps:
            mj.mj_step(m, d)
    return recording(robot, name, degrees, gain, rows)


def header(setup):
    return [
        "joint_lab_v1",
        "robot",
        "joint",
        "delta_deg",
        "kp_scale",
        "time_s",
        "target_rad",
        "velocity_rad_s",
        "effort_nm",
        *(f"q_{name}_rad" for name in setup.joints),
    ]


def recording(robot, name, degrees, gain, rows):
    setup, joint, degrees = settings(robot, name, degrees, gain)
    if len(rows) != TICKS + 1:
        raise ValueError("关节记录应从 0 到 4 秒，包含 201 帧")
    gain = float(gain)
    stream = io.StringIO()
    writer = csv.writer(stream)
    writer.writerow(header(setup))
    frames = []
    for tick, row in enumerate(rows):
        if len(row) != len(setup.joints) + 4 or not all(map(math.isfinite, row)):
            raise ValueError("关节记录缺列或含无效数值")
        t, target, velocity, effort, *q = row
        expected = math.radians(target_angle(t, joint["rest"], degrees))
        if (
            abs(t - tick * DT) > 1e-8
            or abs(target - expected) > 1e-8
            or max(map(abs, q)) > 4 * math.pi
            or abs(velocity) > 1e3
            or not joint["torque"][0] - 1e-6 <= effort <= joint["torque"][1] + 1e-6
        ):
            raise ValueError(f"第 {tick} 帧时间、角度或力矩与实验设置不符")
        writer.writerow([setup.fingerprint, robot, name, degrees, gain, *row])
        frames.append(
            {
                "t": t,
                "position": [0, 0, HEIGHT],
                "quat": [1, 0, 0, 0],
                "q": q,
                "target": math.degrees(target),
                "angle": math.degrees(q[joint["motor"]]),
                "velocity": velocity,
                "effort": effort,
            }
        )
    poses = geometry.poses(frames, robot)
    compact = [{k: v for k, v in f.items() if k not in ("position", "quat", "q")} for f in frames]
    return {
        "robot": robot,
        "label": get_robot(robot).label,
        "joint": name,
        "degrees": degrees,
        "gain": gain,
        "joints": setup.joints,
        "frames": compact,
        "csv": stream.getvalue(),
        "layout": {**geometry.layout(robot), "fixedBase": HEIGHT},
        "poses": poses,
    }


def read_csv(path, robot=None):
    if not path.is_file() or path.stat().st_size > 2_000_000:
        raise ValueError("文件不存在或超出关节记录大小限制")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        fields, *data = csv.reader(stream, strict=True)
    if not data or len(data[0]) < 5:
        raise ValueError("未找到关节实验数据")
    meta = data[0][:5]
    fingerprint, key, name, delta, gain = meta
    if robot is not None and robot != key:
        raise ValueError("关节记录与所选机型不一致")
    setup = rig(key)
    if (
        fields != header(setup)
        or setup.fingerprint != fingerprint
        or any(row[:5] != meta for row in data)
    ):
        raise ValueError("关节记录的模型、列名或实验设置不一致")
    return recording(
        key, name, float(delta), float(gain), [list(map(float, row[5:])) for row in data]
    )


def page(robot, record=None):
    html = (replay.PUBLIC / "joint.html").read_text()
    offline = record is not None
    if offline:
        html = html.replace('<a id="back" href="/">返回实验台</a>', "<span>离线回放</span>")
        for key in ("matchup", "joint"):
            css = (replay.PUBLIC / f"{key}.css").read_text()
            html = html.replace(
                f'<link rel="stylesheet" href="/{key}.css">', f"<style>{css}</style>"
            )
        for key in ("pose", "joint"):
            js = (replay.PUBLIC / f"{key}.js").read_text()
            html = html.replace(f'<script src="/{key}.js"></script>', f"<script>{js}</script>")
    else:
        html = html.replace('href="/"', f'href="/?robot={get_robot(robot).key}"')
    return html.replace(
        "__JOINT__",
        replay.encode(
            {"robot": robot, "record": record, "model": geometry.meshes(robot) if offline else None}
        ),
    )


def main():
    parser = argparse.ArgumentParser(prog="./sim joint", description=__doc__)
    add_robot(parser, default=None)
    parser.add_argument("--list", action="store_true", help="显示本机型所有关节的局部轴和限位")
    parser.add_argument("--joint", help="MJCF 关节名，默认左髋俯仰")
    parser.add_argument("--degrees", type=float, help="相对初始角的变化量，单位度，默认优先 +20")
    parser.add_argument("--kp-scale", type=float, help="只改变所选关节的 Kp，默认 1")
    parser.add_argument("--csv", type=Path, help="保存全关节位置、选中关节的目标、速度和力矩")
    parser.add_argument("--html", type=Path, help="保存可离线逐帧回放的三维网页")
    parser.add_argument("--replay", type=Path, help="从已有的关节 CSV 还原姿态，不重新仿真")
    args = parser.parse_args()
    robot = args.robot or DEFAULT
    outputs = [p.resolve() for p in (args.csv, args.html) if p]
    if len(set(outputs)) != len(outputs) or any(p.exists() for p in outputs):
        parser.error("请选择不同的、尚未使用的输出文件名")
    changed = any(x is not None for x in (args.joint, args.degrees, args.kp_scale))
    if args.list and (outputs or changed or args.replay):
        parser.error("--list 仅与 --robot 配合使用")
    try:
        if args.list:
            for name, info in rig(robot).joints.items():
                lo, hi = info["limits"]
                print(f"{name:<30}  {info['axis']}   {lo:7.2f}° 至 {hi:7.2f}°")
            return
        if args.replay:
            if changed or args.csv:
                parser.error("--replay 读取原始参数，仅可同时使用 --html 和 --robot")
            record = read_csv(args.replay, args.robot)
            robot = record["robot"]
        else:
            record = sample(
                robot,
                args.joint or DEFAULT_JOINT,
                args.degrees,
                args.kp_scale if args.kp_scale is not None else 1.0,
            )
        name = record["joint"]
        info = record["joints"][name]
        frames = record["frames"]
        print(f"{record['label']} · {name} · 固定基座 · 关闭重力与碰撞 · 50 Hz 采样")
        print(f"局部轴 {info['axis']}   限位 {info['limits'][0]:.2f}° 至 {info['limits'][1]:.2f}°")
        print(
            f"初始 {info['rest']:.2f}°   目标 {frames[100]['target']:.2f}°   Kp {info['kp'] * record['gain']:g}   Kd {info['kd']:g}"
        )
        print("时间 s   目标 °   实测 °    速度 rad/s    力矩 N·m")
        for f in frames[::50]:
            print(
                f"{f['t']:5.2f} {f['target']:8.3f} {f['angle']:8.3f} {f['velocity']:11.4f} {f['effort']:11.4f}"
            )
        for path in (args.csv, args.html):
            if path:
                content = record["csv"] if path == args.csv else page(robot, record)
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("x", encoding="utf8", newline="") as file:
                    file.write(content)
                print(f"已保存 {path}")
    except (ValueError, OSError, csv.Error) as exc:
        parser.exit(1, f"关节实验未完成。{exc}\n")


if __name__ == "__main__":
    main()
