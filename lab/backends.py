"""用相同的机器人接口运行不同物理模型。只在选择独立后端时导入 Isaac Lab。"""

from contextlib import contextmanager

from robots import DEFAULT, add_robot, get_robot

from . import trained
from .robot import STOP, Robot


def options(parser):
    add_robot(parser)
    trained.attach(parser)
    parser.add_argument(
        "--backend",
        choices=("mujoco", "physx", "newton"),
        default="mujoco",
        help="默认 MuJoCo，可选独立 PhysX 或 Newton / MJWarp",
    )


@contextmanager
def simulation(backend, model_file=None, *, robot=DEFAULT):
    get_robot(robot).validate(backend, student=model_file is not None)
    reference = Robot(model_file, robot=robot)
    if backend == "mujoco":
        yield reference
        return
    print(f"正在准备 {backend} 物理环境。首次启动需要编译，完成后才开始计时。", flush=True)
    from isaac.drive import open_drive

    with open_drive(reference, backend) as drive:
        # 第一次步进和读取状态可能触发 Warp 即时编译。此时还没有 ROS 2 客户端等待里程计。
        drive.step(STOP)
        drive.state()
        drive.reset()
        yield drive
