"""在原生 MuJoCo 和 Isaac Lab 的 PhysX 或 Newton 中分别运行同一份行走策略。

两路各自读取本路的物理反馈，相同的是策略、指令、控制周期、PD 和力矩限幅。
USD 和 MJCF 并非完全相同的机器人资产。这里比较行为，不要求每一步重合。
"""

import argparse
import csv
import math
from pathlib import Path

from lab import trained
from lab.robot import Robot
from robots import add_robot

from .measure import pose
from .report import write_report


def rollout(steps, speed, reference, backend, *, turn=0.0, lateral=0.0, stop_on_fall=True):
    from .drive import open_drive

    rows = []
    with open_drive(reference, backend) as drive:
        velocity = drive.policy.command((speed, lateral, turn))
        for i in range(steps):
            reference.step(velocity)
            drive.step(velocity)
            native = reference.data.qpos[:3]
            lab_root = drive.root
            lab_pose = lab_root[:3]
            w, x, y, z = reference.data.qpos[3:7]
            row = [
                round((i + 1) * reference.dt, 5),
                *pose(native, (x, y, z, w)),
                *pose(lab_pose, lab_root[3:]),
            ]
            rows.append(row)
            if (i + 1) % 50 == 0 or i + 1 == steps:
                print(
                    f"{row[0]:5.2f} s    MuJoCo x={native[0]:6.3f} m    Isaac Lab x={lab_pose[0]:6.3f} m"
                )
            if stop_on_fall and (reference.fallen or drive.fallen):
                raise RuntimeError(f"{row[0]:.2f} 秒时有模型失稳，试着降低速度")
    return rows


def compare(steps, speed, reference, backend):
    # 保留早期报告的 7 列协议，标准化回归额外保留航向和竖直方向余弦。
    rows = rollout(steps, speed, reference, backend)
    return [row[:4] + row[6:9] for row in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--backend",
        choices=("physx", "newton"),
        default="physx",
        help="Isaac Lab 后端。独立 PhysX 或 Newton / MJWarp，均使用 CPU",
    )
    parser.add_argument("--speed", type=float, default=0.5)
    parser.add_argument("--seconds", type=float, default=6)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--html", type=Path, help="生成可离线查看的交互轨迹图")
    add_robot(parser)
    trained.attach(parser)
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or args.seconds < 0.02:
        parser.error("时长至少 0.02 秒")
    for path in (args.csv, args.html):
        if path and path.exists():
            parser.error(f"{path} 已存在，请换个文件名")
    if args.csv and args.html and args.csv.resolve() == args.html.resolve():
        parser.error("CSV 和 HTML 需要不同的文件名")
    reference = Robot(trained.select(parser, args), robot=args.robot)
    lo, hi = reference.spec.limits[0]
    if not lo <= args.speed <= hi:
        parser.error(f"速度应在 [{lo}, {hi}]")
    print(f"{reference.spec.label} · MuJoCo 与 {args.backend}")
    rows = compare(round(args.seconds / reference.dt), args.speed, reference, args.backend)
    _, mx, my, _, bx, by, _ = rows[-1]
    print(f"两路均未跌倒，末端 X 相差 {abs(mx - bx):.3f} m，Y 相差 {abs(my - by):.3f} m")
    print(f"两处落点在水平面上相距 {math.hypot(mx - bx, my - by):.3f} m")
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("x", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                ["time_s", "mj_x", "mj_y", "mj_z", *(f"{args.backend}_{c}" for c in "xyz")]
            )
            writer.writerows(rows)
        print(f"已保存数据 {args.csv}")
    if args.html:
        write_report(args.html, rows, args.speed, args.backend, robot=args.robot)
        print(f"用浏览器打开 {args.html} 可查看交互轨迹图。")


if __name__ == "__main__":
    main()
