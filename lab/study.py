"""用独立的 MuJoCo 实例重复两个入门实验，网页和命令行共用同一份计算。"""

import argparse
import csv
import json
from pathlib import Path

from robots import DEFAULT, add_robot, get_robot

from .robot import Robot

ASSETS = Path(__file__).resolve().parents[1] / "web"
SPEEDS = (0.2, 0.25, 0.3, 0.35, 0.5, 0.8)
GAINS = (1.0, 0.6, 0.5, None)  # None 表示关闭全部力矩，不等价于 Kp=0、Kd 不变。


def distance_parts(speed, x0, x1, x6):
    """按世界坐标 X 的净位移分段。保留符号，超出参考线时差距为负。"""
    first = speed - (x1 - x0)
    late = speed * 5 - (x6 - x1)
    return {
        "early": first,
        "late": late,
        "total": first + late,
        "mean_late": (x6 - x1) / 5,
        "distance": x6 - x0,
    }


def observe(robot, *, speed=0.0, gain=1.0, seconds=6):
    """独立复位，包含零时刻。每帧采集世界坐标、机身速度和左膝的实际状态。"""
    robot.reset()
    knee = robot.names.index(robot.spec.knees[0])
    original = robot.policy.kp
    trace = {"time": [], "x": [], "z": [], "body_vx": [], "knee": [], "torque": []}
    fell_at = None
    try:
        if gain is not None:
            robot.policy.kp = original * gain
        for tick in range(round(seconds / robot.dt) + 1):
            if tick:
                robot.step((speed, 0.0, 0.0), active=gain is not None)
            t = round(tick * robot.dt, 8)
            if robot.fallen and fell_at is None:
                fell_at = t
            d = robot.data
            trace["time"].append(t)
            trace["x"].append(float(d.qpos[0]))
            trace["z"].append(float(d.qpos[2]))
            trace["body_vx"].append(float(robot.velocity[0]))
            trace["knee"].append(float(d.qpos[7 + knee]))
            trace["torque"].append(float(d.actuator_force[knee]))
    finally:
        robot.policy.kp = original
    return {"speed": speed, "gain": gain, "fell_at": fell_at, **trace}


def collect(robot_key=DEFAULT):
    robot = Robot(robot=robot_key)
    walks = []
    for speed in SPEEDS:
        run = observe(robot, speed=speed)
        x = run["x"]
        run["parts"] = distance_parts(speed, x[0], x[round(1 / robot.dt)], x[-1])
        walks.append(run)
    stands = [observe(robot, gain=k, seconds=3) for k in GAINS]
    return {
        "dt": robot.dt,
        "robot": robot_key,
        "fallHeight": robot.spec.fall_height,
        "walks": walks,
        "stands": stands,
    }


def summary(data):
    print(get_robot(data["robot"]).label)
    print("目标 m/s    6 秒位移     首秒差距     后 5 秒差距    总差距")
    for run in data["walks"]:
        d = run["parts"]
        print(
            f"{run['speed']:6.2f}     {d['distance']:7.3f} m    {100 * d['early']:6.2f} cm"
            f"    {100 * d['late']:7.2f} cm   {100 * d['total']:7.2f} cm"
        )
    print("差距 = 目标速度 × 时间 − 世界坐标 X 净位移，按时间分段。")
    print("\n站立实验       1 秒高度    3 秒高度    首次触发跌倒判据")
    for run in data["stands"]:
        label = "全部撤力" if run["gain"] is None else f"Kp × {run['gain']:.1f}"
        event = "3 秒内未触发" if run["fell_at"] is None else f"{run['fell_at']:.2f} s"
        z = run["z"]
        print(f"{label}      {z[round(1 / data['dt'])]:.3f} m     {z[-1]:.3f} m     {event}")


def export_csv(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "case",
                "cmd_vx_m_s",
                "kp_ratio",
                "active",
                "time_s",
                "world_x_m",
                "height_m",
                "body_vx_m_s",
                "left_knee_rad",
                "left_knee_Nm",
            ]
        )
        for case in ("walks", "stands"):
            for run in data[case]:
                active = run["gain"] is not None
                prefix = [case, run["speed"], run["gain"], int(active)]
                samples = (run[k] for k in ("time", "x", "z", "body_vx", "knee", "torque"))
                for row in zip(*samples, strict=True):
                    writer.writerow([*prefix, *row])


def page(data, *, offline=False):
    """网页只渲染本次采集的数字，离线版不需要浏览器联网。"""
    text = (ASSETS / "study.html").read_text()
    if offline:
        css = (ASSETS / "study.css").read_text()
        js = (ASSETS / "study.js").read_text()
        text = text.replace('<link rel="stylesheet" href="/study.css" />', f"<style>{css}</style>")
        text = text.replace('<script src="/study.js"></script>', f"<script>{js}</script>")
        text = text.replace('<a href="/">返回实验台</a>', "<span>本地实验记录</span>")
    spec = get_robot(data["robot"])
    text = text.replace("__LABEL__", spec.label).replace("__AXES__", str(spec.axes))
    text = text.replace("__ROBOT__", spec.key).replace('href="/"', f'href="/?robot={spec.key}"')
    return text.replace("__DATA__", json.dumps(data, allow_nan=False, separators=(",", ":")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--html", type=Path, help="保存可交互的离线实验分析")
    parser.add_argument("--csv", type=Path, help="导出十组实验的 50 Hz 采样数据")
    add_robot(parser)
    args = parser.parse_args()
    paths = [p.resolve() for p in (args.html, args.csv) if p]
    if len(set(paths)) != len(paths):
        parser.error("HTML 和 CSV 需要不同的输出路径")
    for p in paths:
        if p.exists():
            parser.error(f"{p} 已存在，请换个文件名")
    try:
        data = collect(args.robot)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    summary(data)
    if args.html:
        args.html.parent.mkdir(exist_ok=True, parents=True)
        with args.html.open("x", encoding="utf-8") as stream:
            stream.write(page(data, offline=True))
        print(f"已保存交互分析 {args.html}")
    if args.csv:
        export_csv(args.csv, data)
        print(f"已保存实验数据 {args.csv}")


if __name__ == "__main__":
    main()
