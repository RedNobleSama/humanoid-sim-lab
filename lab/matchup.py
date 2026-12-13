"""用相同的机身前向速度指令对照两种机型，每组从各自的默认姿态开始。"""

import argparse
import csv
import math
from pathlib import Path

from robots import DEFAULT, ROBOTS, get_robot

from . import geometry, replay
from .trace import CONTACT_N, DT

PAIR = ("g1", "t1")
SPEEDS = (0.30, 0.50, 0.80)
DURATION = 6
PUBLIC = Path(__file__).resolve().parents[1] / "web"


def collect(speeds=SPEEDS, pair=PAIR):
    """固定指令和仿真时间，保留独立的控制器、传感器和物理状态。"""
    machines = [get_robot(key) for key in pair]
    if len(machines) != 2 or len(set(pair)) != 2:
        raise ValueError("请选择两个不同的机型")
    results = []
    for speed in speeds:
        if not math.isfinite(speed) or any(
            not s.limits[0][0] <= speed <= s.limits[0][1] for s in machines
        ):
            raise ValueError("前向指令必须在两款机器人的共同速度范围内")
        records = []
        for spec in machines:
            data = replay.rollout(spec.key, speed, round(DURATION / DT))
            if any(f["cmd"] != [speed, 0.0, 0.0] for f in data.frames):
                raise ValueError("两台机器人没有收到相同的指令")
            knee = data.names.index(spec.knees[0])
            records.append(
                {
                    "robot": spec.key,
                    "label": spec.label,
                    "axes": spec.axes,
                    "actions": spec.actions,
                    "layout": geometry.layout(spec.key),
                    "poses": geometry.poses(data.frames, spec.key),
                    "limit": CONTACT_N,
                    "joint": knee,
                    "fall": replay.first_fall(data),
                    "frames": [
                        {
                            "t": f["t"],
                            "x": f["position"][0],
                            "y": f["position"][1],
                            "vx": f["velocity"][0],
                            "knee": f["q"][knee],
                            "feet": f["feet"],
                        }
                        for f in data.frames
                    ],
                }
            )
        results.append({"speed": speed, "records": records})
    return results


def save_csv(path, results):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "robot",
                "time_s",
                "cmd_vx",
                "target_x_m",
                "world_x_m",
                "world_y_m",
                "body_vx_m_s",
                "left_knee_rad",
                "left_foot_n",
                "right_foot_n",
                "fell_by_now",
            ]
        )
        for run in results:
            for record in run["records"]:
                for i, frame in enumerate(record["frames"]):
                    writer.writerow(
                        [
                            record["robot"],
                            frame["t"],
                            run["speed"],
                            frame["t"] * run["speed"],
                            frame["x"],
                            frame["y"],
                            frame["vx"],
                            frame["knee"],
                            *frame["feet"],
                            int(record["fall"] is not None and i >= record["fall"]),
                        ]
                    )


def choose_pair(choices, origin, left=None, right=None):
    """保留默认 G1 + T1 顺序。从第三款机型进入时与已安装的首款机型对照。"""
    if len(choices) < 2:
        raise ValueError("请先安装至少两款机型，再用 ./sim start 打开双机对照。")
    if left is None and right is None:
        first = next(iter(choices))
        return first, (origin if origin != first else next(key for key in choices if key != first))
    if left not in choices or right not in choices or left == right:
        raise ValueError("请选择两个不同且已安装的机型")
    return left, right


def page(results, *, offline=False, origin=DEFAULT, choices=None):
    html = (PUBLIC / "matchup.html").read_text()
    if offline:
        models = {r["robot"]: geometry.meshes(r["robot"]) for r in results[0]["records"]}
        css = (PUBLIC / "matchup.css").read_text()
        html = html.replace('<link rel="stylesheet" href="/matchup.css">', f"<style>{css}</style>")
        html = html.replace('<a href="/">返回实验台</a>', "<span>离线回放</span>")
        for name in ("pose", "matchup"):
            js = (PUBLIC / f"{name}.js").read_text()
            html = html.replace(f'<script src="/{name}.js"></script>', f"<script>{js}</script>")
    else:
        models = None
        html = html.replace('href="/"', f'href="/?robot={get_robot(origin).key}"')
    return html.replace(
        "__MATCHUP__",
        replay.encode(
            {
                "runs": results,
                "models": models,
                "choices": None if offline else choices,
                "origin": None if offline else get_robot(origin).key,
            }
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, prog="./sim matchup")
    parser.add_argument(
        "--robots",
        "--pair",
        nargs=2,
        choices=tuple(ROBOTS),
        default=PAIR,
        help="按左右顺序选两款机型，默认 g1 t1",
    )
    parser.add_argument(
        "--speed", type=float, help="只测一档前向指令，默认对照 0.30、0.50、0.80 m/s"
    )
    parser.add_argument("--csv", type=Path, help="导出两款机型的同步采样")
    parser.add_argument("--html", type=Path, help="导出双机三维回放")
    args = parser.parse_args()
    paths = [p.resolve() for p in (args.csv, args.html) if p]
    if len(set(paths)) != len(paths) or any(path.exists() for path in paths):
        parser.error("请选择不同的、尚未使用的输出文件名")
    try:
        results = collect([args.speed] if args.speed is not None else SPEEDS, pair=args.robots)
        print("6 秒对照      指令 m/s   参考 X m   实测 X m   实测 Y m   首次跌倒")
        for run in results:
            for record in run["records"]:
                f = record["frames"][-1]
                fall = record["fall"]
                state = "未触发" if fall is None else f"{record['frames'][fall]['t']:.2f} s"
                print(
                    f"{record['label']:<10}   {run['speed']:.2f}      {f['t'] * run['speed']:6.3f}   "
                    f"{f['x']:8.3f}   {f['y']:+8.3f}    {state}"
                )
        if args.csv:
            save_csv(args.csv, results)
        if args.html:
            args.html.parent.mkdir(exist_ok=True, parents=True)
            with args.html.open("x", encoding="utf8") as stream:
                stream.write(page(results, offline=True))
        for path in (args.csv, args.html):
            if path:
                print(f"已保存 {path}")
    except (ValueError, OSError) as exc:
        parser.exit(1, f"双机对照未完成。{exc}\n")


if __name__ == "__main__":
    main()
