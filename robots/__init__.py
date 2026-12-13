"""机型注册表。机型名只查固定表，不用作用户提供的文件名或模块路径。"""

from .booster_t1 import T1
from .fourier_n1 import N1
from .unitree_g1 import G1

ROBOTS = {spec.key: spec for spec in (G1, T1, N1)}
DEFAULT = G1.key


def get_robot(key=DEFAULT):
    if not isinstance(key, str) or key not in ROBOTS:
        raise ValueError(f"未知机型，请选择 {', '.join(ROBOTS)}")
    return ROBOTS[key]


def add_robot(parser, *, default=DEFAULT):
    parser.add_argument(
        "--robot", choices=tuple(ROBOTS), default=default, help="机型，使用 ./sim robots 查看"
    )
