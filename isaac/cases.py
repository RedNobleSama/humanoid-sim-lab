"""一个后端占用一个独立进程，四组实验分别重建场景和策略。"""

import argparse
import json

from .compare import Robot, rollout
from .measure import CASES, TICKS


def collect(backend, model_file=None):
    rows = {}
    for key, case in CASES.items():
        print(
            f"\n{backend}  ·  {case.name}   vx={case.speed:g} m/s   wz={case.turn:g} rad/s",
            flush=True,
        )
        rows[key] = rollout(
            TICKS, case.speed, Robot(model_file), backend, turn=case.turn, stop_on_fall=False
        )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=["physx", "newton"])
    parser.add_argument("output")
    parser.add_argument("--model")
    args = parser.parse_args()
    results = collect(args.backend, args.model)
    with open(args.output, "x") as f:
        json.dump(results, f, allow_nan=False)
