"""一个后端占用一个独立进程，四组实验分别重建场景和策略。"""

import argparse
import json

from robots import DEFAULT, add_robot

from .compare import Robot, rollout
from .measure import TICKS, protocol


def collect(backend, model_file=None, *, robot=DEFAULT):
    rows = {}
    cases, _ = protocol(robot)
    for key, case in cases.items():
        print(
            f"\n{backend}  ·  {case.name}   vx={case.speed:g} m/s   vy={case.lateral:g} m/s   wz={case.turn:g} rad/s",
            flush=True,
        )
        rows[key] = rollout(
            TICKS,
            case.speed,
            Robot(model_file, robot=robot),
            backend,
            turn=case.turn,
            lateral=case.lateral,
            stop_on_fall=False,
        )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=["physx", "newton"])
    parser.add_argument("output")
    parser.add_argument("--model")
    add_robot(parser)
    args = parser.parse_args()
    results = collect(args.backend, args.model, robot=args.robot)
    with open(args.output, "x") as f:
        json.dump(results, f, allow_nan=False)
