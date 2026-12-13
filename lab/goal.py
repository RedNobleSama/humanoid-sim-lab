"""用相同的 ROS 2 定距节点控制不同仿真后端，或验证里程计中断处理。"""

import argparse
import csv
import io
import json
import math
import subprocess
import time
from pathlib import Path

from robots import DEFAULT
from ros2.distance import STALE_S, travel_budget

from . import archive, backends, geometry, replay, trained
from .robot import STOP
from .ros import TIMEOUT, Bridge, ros_exec
from .trace import LAB_VERSION, Sampler, columns, lab_sample, parse


def experiment(
    distance=2.0, *, check_loss=False, backend="mujoco", model_file=None, robot_key=DEFAULT
):
    with backends.simulation(backend, model_file, robot=robot_key) as robot:
        return run_node(robot, distance, check_loss, backend)


def run_node(robot, distance, check_loss, backend):
    sampler = Sampler(robot) if backend == "mujoco" else None
    stream = io.StringIO()
    writer = csv.writer(stream)
    writer.writerow(sampler.header if sampler else columns(robot.names, version=LAB_VERSION))
    lost = stopped = started = restored = applied = None
    events = {}
    with Bridge(check=True, robot=robot.spec.key) as bridge:
        command = ros_exec(
            "python3", "/lab/goal.py", "--json", "--distance", str(distance), name=bridge.name
        )
        with subprocess.Popen(command, text=True, stdout=subprocess.PIPE) as process:
            try:
                tick = time.monotonic()
                # 每个 20 ms 仿真步必须在反馈看门狗到期前完成。留出节点发现与退出时间。
                deadline = tick + 15 + travel_budget(distance) * STALE_S / robot.dt
                while process.poll() is None:
                    now = time.monotonic()
                    if now >= deadline:
                        raise TimeoutError("定距节点运行超时")
                    cmd = bridge.read()
                    sample_time = round((robot.ticks + 1) * robot.dt, 6)
                    if cmd[0] > 0 and started is None:
                        started = now
                        events["start"] = sample_time
                    if started is not None:
                        if 0 < cmd[0] < 0.5:
                            events.setdefault("slow", sample_time)
                        if cmd == STOP:
                            events.setdefault("zero", sample_time)
                    if check_loss and started is not None:
                        if lost is None and now - started >= 0.65:
                            lost = now
                            events["loss"] = sample_time
                        if lost is not None:
                            if stopped is not None and cmd != STOP:
                                raise RuntimeError("失去反馈后节点又开始移动")
                            if cmd == STOP and stopped is None:
                                if bridge.last_cmd != STOP or bridge.changed_at < lost:
                                    raise RuntimeError("没有收到来自闭环节点的显式零指令")
                                # 每个物理步可能排队多条相同的零指令，分开记录首次收到和实际应用。
                                stopped = bridge.changed_at
                                applied = time.monotonic()
                            if now - lost >= 0.65 and restored is None:
                                restored = now
                                events["restore"] = sample_time
                    robot.step(cmd)
                    if robot.fallen:
                        raise RuntimeError("机器人失稳，本轮未通过")
                    state = robot.state()
                    writer.writerow(
                        sampler.sample(active=True)
                        if sampler
                        else lab_sample(state, backend, robot.policy.target)
                    )
                    if lost is not None and restored is None:
                        state["send_odom"] = False
                    bridge.publish(state)
                    tick = max(tick + robot.dt, time.monotonic())
                    time.sleep(max(0, tick - time.monotonic()))
                if process.returncode:
                    raise RuntimeError("ROS 2 定距节点异常退出")
                output = process.stdout.read().strip().splitlines()
                if not output:
                    raise RuntimeError("ROS 2 节点退出时缺少结果")
                result = json.loads(output[-1])
            finally:
                if process.poll() is None:
                    process.terminate()
    result["final_planar_speed_m_s"] = math.hypot(*robot.velocity[:2])
    result["events_s"] = events
    result["backend"] = backend
    result["robot"] = robot.spec.key
    result["base"] = robot.spec.base
    result["controller"] = robot.spec.goal
    result["policy"] = robot.policy.model_file.parent.name if robot.policy.model_file else "expert"
    result["policy_sha256"] = archive.digest(
        robot.policy.model_file or (robot.spec.assets / robot.spec.weights)
    )
    result["samples"] = robot.ticks
    result["test"] = "loss" if check_loss else "distance"
    if check_loss:
        result["zero_delay_s"] = None if stopped is None else stopped - lost
        result["apply_delay_s"] = None if applied is None else applied - lost
        result["feedback_restored"] = restored is not None
    return result, stream.getvalue()


def passed(result):
    if not (0 <= result["final_planar_speed_m_s"] < 0.12) or not {"start", "zero"}.issubset(
        result["events_s"]
    ):
        return False
    if result["test"] == "loss":
        delay = result["zero_delay_s"]
        return (
            result["status"] == "stale"
            and result["feedback_restored"]
            and delay is not None
            and 0 < delay < min(0.4, TIMEOUT)
            and delay <= (result.get("apply_delay_s", delay) or 0) < TIMEOUT
        )
    return result["status"] == "reached" and result["error_m"] <= result["tolerance_m"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, prog="./sim ros-goal", allow_abbrev=False)
    parser.add_argument(
        "--distance", type=float, default=2.0, help="目标在起点正前方，范围 0.5 至 5 m"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check-loss", action="store_true", help="前进后暂时切断 /odom，再恢复并检查停车"
    )
    mode.add_argument(
        "--live", action="store_true", help="使用已经启动的 ./sim ros 实验台，默认使用新的隔离仿真"
    )
    parser.add_argument("--csv", type=Path, help="保存可回放的 50 Hz 信号与姿态")
    parser.add_argument("--html", type=Path, help="保存可离线旋转的三维回放")
    parser.add_argument("--json", type=Path, help="保存节点状态与测量指标")
    backends.options(parser)
    parser.set_defaults(robot=None)
    args = parser.parse_args()
    if not 0.5 <= args.distance <= 5:
        parser.error("目标距离为 0.5 至 5 m")
    paths = [p for p in (args.csv, args.html, args.json) if p]
    if len({p.resolve() for p in paths}) != len(paths) or any(p.exists() for p in paths):
        parser.error("请给每份输出选择不同的新文件名")
    if args.live:
        if args.backend != "mujoco" or args.policy != "expert":
            parser.error("实时模式由已启动的实验台选择后端和策略，请去掉 --backend 与 --policy")
        if paths:
            parser.error("实时实验台只打印终端结果，保存文件时请去掉 --live")
        check = ["--expect-robot", args.robot] if args.robot else []
        cmd = ros_exec("python3", "/lab/goal.py", "--distance", str(args.distance), *check)
        raise SystemExit(subprocess.call(cmd))
    args.robot = args.robot or DEFAULT
    try:
        model = trained.select(parser, args)
        print(
            f"正在启动独立的 ROS 2 Jazzy 仿真。机型 {args.robot}，物理后端 {args.backend}。",
            flush=True,
        )
        result, trace_csv = experiment(
            args.distance,
            check_loss=args.check_loss,
            backend=args.backend,
            model_file=model,
            robot_key=args.robot,
        )
        for p in paths:
            p.parent.mkdir(exist_ok=True, parents=True)
        if args.csv:
            with args.csv.open("x", newline="") as f:
                f.write(trace_csv)
        if args.html:
            data = parse(io.StringIO(trace_csv), geometry.joint_names(args.robot), robot=args.robot)
            title = (
                "ROS 2 · 反馈中断练习" if args.check_loss else f"ROS 2 · 前进 {args.distance:g} m"
            )
            title += (
                " · "
                + args.robot.upper()
                + " · "
                + args.backend
                + (" · 学生" if model else " · 专家")
            )
            payload = replay.payload(
                data, title, at=result["events_s"].get("zero", data.frames[-1]["t"])
            )
            payload["mission"] = result
            with args.html.open("x", encoding="utf-8") as f:
                f.write(replay.page(payload))
        if args.json:
            with args.json.open("x", encoding="utf-8") as f:
                json.dump(result, f, indent=2, allow_nan=False)
                f.write("\n")
        if args.check_loss:
            delay = result["zero_delay_s"]
            print(
                "显式零指令延迟 "
                + ("未收到" if delay is None else f"{delay:.3f} s")
                + (
                    f"   物理循环采纳 {result['apply_delay_s']:.3f} s"
                    if result["apply_delay_s"] is not None
                    else ""
                )
                + ("   已恢复里程计" if result["feedback_restored"] else "   未恢复里程计")
            )
        else:
            print(
                f"目标 {args.distance:.2f} m   前进 {result['forward_m']:.4f} m   侧移 {result['lateral_m']:+.4f} m"
            )
            print(
                f"终点平面误差 {100 * result['error_m']:.2f} cm   允许 {100 * result['tolerance_m']:.0f} cm"
            )
        print(
            f"节点状态 {result['status']}   末端水平速度 {result['final_planar_speed_m_s']:.3f} m/s"
        )
        for p in paths:
            print(f"已保存 {p}")
        if not passed(result):
            raise RuntimeError("定距实验没有通过，请检查上方的状态和读数")
        print("ROS 2 闭环验证通过。")
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"本轮未完成。{exc}\n")


if __name__ == "__main__":
    main()
