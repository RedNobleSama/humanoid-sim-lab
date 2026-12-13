"""用相同的机器人接口运行不同物理模型。只在选择独立后端时导入 Isaac Lab。"""

from contextlib import contextmanager

from . import trained
from .robot import Robot


def options(parser):
    trained.attach(parser)
    parser.add_argument(
        "--backend",
        choices=("mujoco", "physx", "newton"),
        default="mujoco",
        help="默认 MuJoCo，可选独立 PhysX 或 Newton / MJWarp",
    )


@contextmanager
def simulation(backend, model_file=None):
    reference = Robot(model_file)
    if backend == "mujoco":
        yield reference
        return
    from isaac.drive import open_drive

    with open_drive(reference, backend) as drive:
        yield drive
