"""分机型的双引擎回归协议。航向角单位为度，角速度指令为弧度每秒。"""

import math
from dataclasses import asdict, dataclass

from robots import DEFAULT, get_robot

SECONDS = 6
TICKS = 300
HEIGHT = (0.70, 0.90)


@dataclass(frozen=True)
class Case:
    name: str
    speed: float
    turn: float
    x: tuple
    y: tuple
    yaw: tuple
    gap_m: float
    gap_deg: float
    lateral: float = 0.0


# 工程回归用的容差。指令与验收范围一起版本管理，评估前固定。
CASES = {
    "stand": Case("原地站立", 0.0, 0.0, (-0.08, 0.08), (-0.08, 0.08), (-12, 12), 0.1, 15),
    "slow": Case("低速前进", 0.30, 0.0, (1.2, 2.1), (-0.30, 0.30), (-15, 15), 0.4, 18),
    "walk": Case("正常前进", 0.50, 0.0, (2.35, 3.2), (-0.45, 0.45), (-18, 18), 0.55, 20),
    "turn": Case("向左转弯", 0.40, 0.20, (1.10, 2.50), (0.55, 1.9), (32, 95), 0.90, 32),
}


# G1 的协议与旧版归档保持一致。T1 的基座更低，且小幅前进指令可能只触发原地踏步。
T1_CASES = {
    "stand": Case("原地站立", 0, 0, (-0.10, 0.10), (-0.10, 0.10), (-12, 12), 0.10, 12),
    "walk": Case("正常前进", 0.50, 0, (1.9, 2.8), (-0.35, 0.35), (-16, 16), 0.45, 18),
    "strafe": Case("向左侧移", 0, 0, (-0.5, 0.5), (2.1, 3.1), (-24, 24), 0.55, 22, lateral=0.45),
    "turn": Case("向左转弯", 0.50, 0.25, (1.1, 2.2), (1.0, 2.1), (60, 110), 0.65, 25),
}
N1_CASES = {
    "stand": Case("原地站立", 0, 0, (-0.08, 0.08), (-0.08, 0.08), (-12, 12), 0.10, 12),
    "walk": Case("正常前进", 0.50, 0, (2.5, 3.4), (-0.55, 0.55), (-16, 16), 0.45, 18),
    "strafe": Case(
        "向左侧移", 0, 0, (-0.55, 0.55), (0.95, 1.75), (-30, 30), 0.45, 22, lateral=0.30
    ),
    "turn": Case("向左转弯", 0.50, 0.20, (2.0, 3.0), (0.85, 1.9), (34, 85), 0.65, 24),
}
PROTOCOLS = {"g1": (CASES, HEIGHT), "t1": (T1_CASES, (0.61, 0.75)), "n1": (N1_CASES, (0.62, 0.75))}


def protocol(robot=DEFAULT):
    if robot not in PROTOCOLS:
        raise ValueError(f"{get_robot(robot).label} 暂无跨仿真回归协议")
    return PROTOCOLS[robot]


def pose(xyz, xyzw):
    x, y, z, w = map(float, xyzw)
    if (
        not all(math.isfinite(v) for v in (*xyz, x, y, z, w))
        or abs(math.hypot(x, y, z, w) - 1) > 0.001
    ):
        raise ValueError("基座位置或四元数无效")
    heading = math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    return [*map(float, xyz), heading, 1 - 2 * (x * x + y * y)]


def angle_gap(a, b):
    return abs((a - b + 180) % 360 - 180)


def is_fallen(height, up, threshold=0.48):
    """骨盆高度或机身向上轴的竖直分量低于阈值。训练、回归与回放共用。"""
    return height < threshold or up < 0.5


def first_violation(rows, height, passed, columns=(3,)):
    """返回第一个不合格的帧下标。只有终点位置或航向不合格时，定位到末帧。"""
    lo, hi = height
    return next(
        (
            i
            for i, row in enumerate(rows)
            if any(not lo <= row[z] <= hi or row[z + 2] < 0.5 for z in columns)
        ),
        None if passed else len(rows) - 1,
    )


def trajectory(case, rows, col=1, engine="MuJoCo", *, robot=DEFAULT):
    """评价一条轨迹，包含世界 X、Y、Z，航向与向上轴的竖直分量。"""
    _, height = protocol(robot)
    threshold = get_robot(robot).fall_height
    base = "骨盆" if robot == "g1" else "基座"
    errors = []
    x, y, z, yaw, _ = rows[-1][col : col + 5]
    low = min(r[col + 2] for r in rows)
    high = max(r[col + 2] for r in rows)
    fell = next((r[0] for r in rows if is_fallen(r[col + 2], r[col + 4], threshold)), None)
    for value, limits, label in (
        (x, case.x, "终点 X (m)"),
        (y, case.y, "终点 Y (m)"),
        (yaw, case.yaw, "终点航向 (°)"),
        (low, height, f"最低{base} (m)"),
        (high, height, f"最高{base} (m)"),
    ):
        if not limits[0] <= value <= limits[1]:
            errors.append(f"{engine} {label} {value:.3f} 超出 [{limits[0]:g}, {limits[1]:g}]")
    if fell is not None:
        errors.append(f"{engine} 在 {fell:.2f} s 首次触发跌倒判据")
    return {"x": x, "y": y, "z": z, "yaw": yaw, "min_z": low, "max_z": high, "fall_s": fell}, errors


def summarize(case, rows, *, robot=DEFAULT):
    """行格式为 t、MuJoCo 的 x/y/z/yaw/up、第二后端的 x/y/z/yaw/up。"""
    cases, height = protocol(robot)
    if case not in cases.values():
        raise ValueError("机型与测试用例不匹配")
    if len(rows) != TICKS or any(
        len(row) != 11 or not all(map(math.isfinite, row)) or abs(row[0] - (i + 1) * 0.02) > 1e-7
        for i, row in enumerate(rows)
    ):
        raise ValueError("每项应有 300 帧有效数据，时间间隔 0.02 s")
    errors = []
    metrics = []
    for col, engine in ((1, "MuJoCo"), (6, "Isaac Lab")):
        result, issues = trajectory(case, rows, col, engine, robot=robot)
        metrics.append(result)
        errors.extend(issues)
    last = rows[-1]
    gap = math.hypot(last[1] - last[6], last[2] - last[7])
    dyaw = angle_gap(last[4], last[9])
    if gap > case.gap_m:
        errors.append(f"终点平面差 {gap:.3f} m 大于 {case.gap_m:g} m")
    if dyaw > case.gap_deg:
        errors.append(f"终点航向差 {dyaw:.2f}° 大于 {case.gap_deg:g}°")
    config = asdict(case)
    if robot == "g1":
        config.pop("lateral")  # 保留现有 G1 学生、扰动与回归记录的字段。
    return {
        "case": config,
        "height": height,
        "metrics": metrics,
        "gap_m": gap,
        "gap_deg": dyaw,
        "errors": errors,
        "passed": not errors,
    }
