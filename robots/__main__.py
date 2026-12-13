"""只读取本地清单，不下载资源。"""

import argparse

from . import DEFAULT, ROBOTS, add_robot, get_robot


def main():
    parser = argparse.ArgumentParser(prog="./sim robots", description=__doc__)
    add_robot(parser, default=None)
    parser.add_argument("--port", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.port:
        print(get_robot(args.robot or DEFAULT).port)
        return
    for key, spec in ROBOTS.items():
        if args.robot and key != args.robot:
            continue
        status = "资源齐全" if spec.ready() else f"运行 ./sim setup --robot {key}"
        print(
            f"{key:4} {spec.label} · {spec.axes} 轴 / {spec.observations} 维观测 / {spec.actions} 个策略动作 · {status}"
        )
        print(f"     {', '.join(spec.backends)} · ./sim start --robot {key} · 端口 {spec.port}")


if __name__ == "__main__":
    main()
