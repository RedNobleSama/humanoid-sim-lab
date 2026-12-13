"""从里程计到仿真速度命令的状态机。只依赖标准库，可以把反馈逐帧送入测试。"""

import math
from dataclasses import astuple, dataclass

STOP = (0.0, 0.0, 0.0)
STALE_S = 0.25  # 墙钟。即使仿真暂停也必须到期。
TOLERANCE_M = 0.08
BRAKE_M = 0.070
PERIOD = 0.04


@dataclass(frozen=True)
class Feedback:
    stamp: float
    x: float
    y: float
    z: float
    yaw: float
    up: float
    speed: float


def feedback(stamp, xyz, wxyz, velocity):
    if not all(math.isfinite(v) for v in (*xyz, *wxyz, *velocity, stamp)):
        raise ValueError("里程计包含无效数值")
    if abs(math.hypot(*wxyz) - 1) > 1e-3:
        raise ValueError("里程计朝向无效")
    w, x, y, z = wxyz
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    up = 1 - 2 * (x * x + y * y)
    return Feedback(stamp, *xyz, yaw, up, math.hypot(*velocity[:2]))


def travel_budget(distance):
    """从首条里程计开始计时。单位为仿真秒。"""
    return 12 + 5 * distance


class DistanceGoal:
    def __init__(self, distance, now, *, approach=0.30, brake=BRAKE_M, fall_height=0.48):
        if not 0.5 <= distance <= 5:
            raise ValueError("距离应在 0.5 至 5 m 之间")
        self.distance = distance
        self.approach, self.brake, self.fall_height = approach, brake, fall_height
        self.started = now
        self.first_stamp = None
        self.phase = "waiting"
        self.current = self.origin = None
        self.last_wall = self.still_since = self.braked_at = None
        self.forward = self.lateral = 0.0
        self.done = False

    def finish(self, reason):
        if not self.done:
            self.phase = reason
            self.done = True
        return STOP

    def observe(self, f, now):
        if self.done:
            return
        if not all(map(math.isfinite, astuple(f))) or f.stamp < 0:
            self.finish("invalid")
            return
        if self.current is not None:
            if now - self.last_wall >= STALE_S:
                self.finish("stale")
                return
            if f.stamp < self.current.stamp:
                self.finish("rewind")
                return
            if f.stamp == self.current.stamp:
                return  # 重复帧不能延长反馈有效期
        if f.up < 0.5 or f.z < self.fall_height:
            self.finish("fallen")
            return
        if self.first_stamp is None:
            self.first_stamp = f.stamp
        self.last_wall = now
        self.current = f
        if f.speed >= 0.1:
            self.still_since = None
        elif self.still_since is None:
            self.still_since = f.stamp
        if self.origin:
            # 目标位于开始行走时的正前方，不假设世界 X 就是机器人前方。
            dx, dy = f.x - self.origin.x, f.y - self.origin.y
            c, s = math.cos(self.origin.yaw), math.sin(self.origin.yaw)
            self.forward, self.lateral = c * dx + s * dy, -s * dx + c * dy

    def command(self, now):
        if self.done:
            return STOP
        f = self.current
        if f is None:
            return self.finish("no_feedback") if now - self.started > 6 else STOP
        if now - self.last_wall >= STALE_S:
            return self.finish("stale")
        # 行程按里程计的仿真时间计量。CPU 跑得慢时仍有相同的迈步时间。
        # 上面的反馈超时继续按真实时间计算，包括暂停或连续重复同一帧的情况。
        if f.stamp - self.first_stamp > travel_budget(self.distance):
            return self.finish("timeout")
        still = 0 if self.still_since is None else f.stamp - self.still_since
        if self.phase == "waiting":
            if still < 0.30:
                return STOP
            self.origin = f
            self.phase = "walking"
        remaining = self.distance - self.forward
        if self.phase == "walking" and remaining > self.brake:
            angle = self.origin.yaw - f.yaw
            angle = math.atan2(math.sin(angle), math.cos(angle))
            # 保留机型能稳定迈步的接近速度，进入刹车距离后只发零指令。
            return (
                min(0.5, max(self.approach, 1.3 * remaining)),
                min(0.08, max(-0.08, -0.95 * self.lateral)),
                min(0.12, max(-0.12, 1.5 * angle)),
            )
        if self.phase == "walking":
            self.phase = "braking"
            self.braked_at = f.stamp
            self.still_since = None
        # 站定后才核对终点。刹车已触发就不再发前进命令，避免小误差引起反复起步。
        if f.stamp - self.braked_at >= 1 and still >= 0.3:
            return self.finish("reached" if self.error <= TOLERANCE_M else "missed")
        return STOP

    @property
    def error(self):
        return math.hypot(self.forward - self.distance, self.lateral)

    def result(self):
        return {
            "status": self.phase,
            "goal_m": self.distance,
            "forward_m": self.forward,
            "lateral_m": self.lateral,
            "error_m": self.error,
            "speed_m_s": self.current.speed if self.current else None,
            "start_s": self.origin.stamp if self.origin else None,
            "origin_xy_yaw": [self.origin.x, self.origin.y, self.origin.yaw]
            if self.origin
            else None,
            "brake_s": self.braked_at,
            "last_odom_s": self.current.stamp if self.current else None,
            "tolerance_m": TOLERANCE_M,
            "watchdog_s": STALE_S,
        }
