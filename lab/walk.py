"""从命令行定量测试步态。运行 python -m lab.walk --help 查看参数。"""

import argparse
import csv
import math
import os
import threading
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from queue import Empty, SimpleQueue

import numpy as np

from robots import add_robot

from . import trained
from .render import aim, video
from .robot import STOP, Robot
from .trace import Sampler


def experiment(args):
    robot = Robot(args.model_file, robot=args.robot)
    print(f"{robot.spec.label} · {len(robot.names)} 轴 · MuJoCo")
    velocity = robot.policy.command((args.speed, args.lateral, args.yaw))
    steps = round(args.seconds / robot.dt)
    with ExitStack() as stack:
        writer = None
        if args.csv:
            args.csv.parent.mkdir(parents=True, exist_ok=True)
            stream = stack.enter_context(args.csv.open("x", newline=""))
            writer = csv.writer(stream)
            sampler = Sampler(robot)
            writer.writerow(sampler.header)
        frame = stack.enter_context(video(robot, args.video)) if args.video else None
        print(
            "电机关闭，观察自由跌落"
            if args.passive
            else f"目标速度 vx={velocity[0]:.2f} m/s，vy={velocity[1]:.2f} m/s，转向 {velocity[2]:.2f} rad/s"
        )
        min_z = robot.data.qpos[2]
        fell = False
        speeds = []
        for i in range(steps):
            robot.step(STOP if args.passive else velocity, active=not args.passive)
            d = robot.data
            min_z = min(min_z, d.qpos[2])
            fell = fell or robot.fallen
            speeds.append(robot.velocity[0])
            if writer:
                writer.writerow(sampler.sample(active=not args.passive))
            if frame and i % 2 == 0:
                frame()
        x, y = robot.data.qpos[:2]
        print(
            f"仿真 {d.time:.2f} s  |  位移 x={x:.3f} m, y={y:.3f} m  |  最低基座高度 {min_z:.3f} m"
        )
        print(
            f"机身前向平均速度 {np.mean(speeds):.3f} m/s  |  结束时{'倒地' if robot.fallen else '直立'}"
        )
        for path in [args.csv, args.video]:
            if path:
                print(f"已保存 {path}")
        if not args.passive and fell:
            raise SystemExit("检测到跌倒，试试减小目标速度。")


@contextmanager
def passive_view(robot, keys):
    """在解释器回收 GLFW 前等待 MuJoCo 的图形线程销毁渲染上下文。"""
    if not (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")):
        raise SystemExit("本终端没有图形会话。可用 ./sim start --no-open 或 ./sim walk。")
    import mujoco.viewer

    before = set(threading.enumerate())
    window = mujoco.viewer.launch_passive(
        robot.model, robot.data, key_callback=keys.put, show_left_ui=False, show_right_ui=False
    )
    # MuJoCo 3.12 的 Handle.close 只请求退出，Python 仍可能先执行 glfw.terminate。
    workers = [t for t in threading.enumerate() if t not in before and t.daemon]
    try:
        yield window
    finally:
        window.close()
        for thread in workers:
            thread.join()


def viewer(args):
    robot = Robot(args.model_file, robot=args.robot)
    keys = SimpleQueue()
    print(f"{robot.spec.label} · {len(robot.names)} 轴 · MuJoCo")
    velocity = robot.policy.command((args.speed, args.lateral, args.yaw))
    print("W/S 前进/后退，A/D 侧移，Q/E 转向，X 站定，R 重置。拖动鼠标旋转，滚轮缩放。")
    commands = {
        "W": (0.55, 0, 0),
        "S": (robot.spec.reverse, 0, 0),
        "A": (0, robot.spec.strafe, 0),
        "D": (0, -robot.spec.strafe, 0),
        "Q": (0.4, 0, 0.2),
        "E": (0.4, 0, -0.2),
        "X": STOP,
    }
    with passive_view(robot, keys) as window:
        with window.lock():
            aim(window.cam, robot)
        next_tick = time.monotonic()
        while window.is_running():
            try:
                while True:
                    key = chr(keys.get_nowait()).upper()
                    if key == "R":
                        robot.reset()
                        velocity = STOP
                    else:
                        velocity = commands.get(key, velocity)
            except Empty:
                pass
            # Backspace in MuJoCo also resets time.
            if abs(robot.data.time - robot.ticks * robot.dt) > 1e-5:
                robot.reset()
            robot.step(velocity)
            with window.lock():
                window.cam.lookat[:2] = robot.data.qpos[:2]
            window.sync()
            next_tick = max(next_tick + robot.dt, time.monotonic())
            time.sleep(max(0, next_tick - time.monotonic()))
            if args.seconds and robot.data.time >= args.seconds - 1e-9:
                return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["walk", "view"])
    parser.add_argument("--speed", type=float, default=0.5, help="前向 m/s")
    parser.add_argument("--lateral", type=float, default=0, help="向左 m/s")
    parser.add_argument("--yaw", type=float, default=0, help="左转 rad/s")
    parser.add_argument("--seconds", type=float, help="仿真时长，步长 0.02 s")
    parser.add_argument("--csv", type=Path, help="导出 50 Hz 数据（walk）")
    parser.add_argument("--video", type=Path, help="导出 MP4（walk）")
    parser.add_argument("--passive", action="store_true", help="撤去控制作对照（walk）")
    add_robot(parser)
    trained.attach(parser)
    args = parser.parse_args()
    args.model_file = trained.select(parser, args)
    if args.seconds is not None and (not math.isfinite(args.seconds) or args.seconds < 0.02):
        parser.error("--seconds 至少为 0.02 秒")
    if not all(math.isfinite(x) for x in (args.speed, args.lateral, args.yaw)):
        parser.error("速度必须为有限数值")
    try:
        if args.mode == "view":
            if args.passive or args.video or args.csv:
                parser.error("只有 walk 支持 --passive、--video 和 --csv")
            viewer(args)
        else:
            args.seconds = args.seconds or 6
            experiment(args)
    except FileExistsError as exc:
        parser.error(f"{exc} 请换一个新的输出文件名。")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
