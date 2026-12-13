"""G1 双引擎回归协议。角度单位为度。只依赖标准库便于独立核对结果。"""

import math
from dataclasses import asdict, dataclass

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


# 工程回归用的容差。指令与验收范围一起版本管理，评估前固定。
CASES = {
    "stand": Case("原地站立", 0.0, 0.0, (-0.08, 0.08), (-0.08, 0.08), (-12, 12), 0.1, 15),
    "slow": Case("低速前进", 0.30, 0.0, (1.2, 2.1), (-0.30, 0.30), (-15, 15), 0.4, 18),
    "walk": Case("正常前进", 0.50, 0.0, (2.35, 3.2), (-0.45, 0.45), (-18, 18), 0.55, 20),
    "turn": Case("向左转弯", 0.40, 0.20, (1.10, 2.50), (0.55, 1.9), (32, 95), 0.90, 32),
}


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


def is_fallen(height, up):
    """骨盆高度或机身向上轴的竖直分量低于阈值。训练、回归与回放共用。"""
    return height < 0.48 or up < 0.5


def trajectory(case, rows, col=1, engine="MuJoCo"):
    """评价一条轨迹，包含世界 X、Y、Z，航向与向上轴的竖直分量。"""
    errors = []
    x, y, z, yaw, _ = rows[-1][col : col + 5]
    low = min(r[col + 2] for r in rows)
    high = max(r[col + 2] for r in rows)
    fell = next((r[0] for r in rows if is_fallen(r[col + 2], r[col + 4])), None)
    for value, limits, label in (
        (x, case.x, "终点 X (m)"),
        (y, case.y, "终点 Y (m)"),
        (yaw, case.yaw, "终点航向 (°)"),
        (low, HEIGHT, "最低骨盆 (m)"),
        (high, HEIGHT, "最高骨盆 (m)"),
    ):
        if not limits[0] <= value <= limits[1]:
            errors.append(f"{engine} {label} {value:.3f} 超出 [{limits[0]:g}, {limits[1]:g}]")
    if fell is not None:
        errors.append(f"{engine} 在 {fell:.2f} s 首次触发跌倒判据")
    return {"x": x, "y": y, "z": z, "yaw": yaw, "min_z": low, "max_z": high, "fall_s": fell}, errors


def summarize(case, rows):
    """行格式为 t、MuJoCo 的 x/y/z/yaw/up、第二后端的 x/y/z/yaw/up。"""
    if len(rows) != TICKS or any(
        len(row) != 11 or not all(map(math.isfinite, row)) or abs(row[0] - (i + 1) * 0.02) > 1e-7
        for i, row in enumerate(rows)
    ):
        raise ValueError("每项应有 300 帧有效数据，时间间隔 0.02 s")
    errors = []
    metrics = []
    for col, engine in ((1, "MuJoCo"), (6, "Isaac Lab")):
        result, issues = trajectory(case, rows, col, engine)
        metrics.append(result)
        errors.extend(issues)
    last = rows[-1]
    gap = math.hypot(last[1] - last[6], last[2] - last[7])
    dyaw = angle_gap(last[4], last[9])
    if gap > case.gap_m:
        errors.append(f"终点平面差 {gap:.3f} m 大于 {case.gap_m:g} m")
    if dyaw > case.gap_deg:
        errors.append(f"终点航向差 {dyaw:.2f}° 大于 {case.gap_deg:g}°")
    return {
        "case": asdict(case),
        "height": HEIGHT,
        "metrics": metrics,
        "gap_m": gap,
        "gap_deg": dyaw,
        "errors": errors,
        "passed": not errors,
    }
