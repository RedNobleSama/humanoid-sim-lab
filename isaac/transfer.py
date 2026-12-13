"""在独立进程里实测专家、第一轮和最终学生策略，隔离 PhysX 生命周期。"""

import json
import sys
from pathlib import Path

from lab.robot import Robot

from .cases import collect
from .compare import rollout
from .measure import TICKS


def main(directory, robot):
    model = directory / "student.onnx"
    final = collect("physx", model, robot=robot)
    walks = {}
    for key, path in [("expert", None), ("first", directory / "first.onnx")]:
        print(f"复测 {key} · 0.50 m/s")
        walks[key] = rollout(TICKS, 0.5, Robot(path, robot=robot), "physx", stop_on_fall=False)
    walks["student"] = final["walk"]
    for name, values in [("walk", walks), ("suite", final)]:
        with (directory / (name + ".json")).open("x") as out:
            json.dump(values, out, allow_nan=False)


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
