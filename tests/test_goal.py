"""定距状态机与真实 MuJoCo 的闭环测试。ROS 话题往返由 ./sim ros-goal 单独覆盖。"""

import math

import pytest

from lab.goal import passed
from lab.robot import Robot
from ros2.distance import STOP, DistanceGoal, Feedback, feedback


def frame(t, *, x=0, y=0, yaw=0, speed=0, up=1):
    return Feedback(t, x, y, 0.79, yaw, up, speed)


def ready(yaw=0):
    node = DistanceGoal(2, 0)
    assert node.command(0) == STOP
    for i in range(5):
        t = i * 0.1
        node.observe(frame(t, yaw=yaw), t)
    assert node.command(0.4)[0] == 0.5
    return node


def test_rotated_start_braking_and_stop():
    goal = ready(math.pi / 2)
    goal.observe(frame(0.5, x=-0.04, y=1.8, yaw=math.pi / 2, speed=0.38), 0.5)
    assert goal.forward == pytest.approx(1.8)
    assert goal.lateral == pytest.approx(0.04)
    vx, vy, wz = goal.command(0.5)
    assert vx == 0.3 and vy < 0 and abs(wz) < 1e-8
    goal.observe(frame(0.6, y=1.94, yaw=math.pi / 2, speed=0.25), 0.6)
    assert goal.command(0.6) == STOP and not goal.done
    for i in range(7, 18):
        t = i * 0.1
        goal.observe(frame(t, y=2.01, yaw=math.pi / 2), t)
        assert goal.command(t) == STOP
    assert goal.phase == "reached" and goal.error == pytest.approx(0.01)


def test_no_forward_after_stale_duplicate_or_rewind():
    goal = ready()
    goal.observe(frame(0.4), 0.61)
    assert goal.command(0.66) == STOP and goal.phase == "stale"
    goal.observe(frame(0.7), 0.7)
    assert goal.command(0.7) == STOP
    for sample, reason, dt in [
        (frame(0.1), "rewind", 0.5),
        (frame(0.5, x=math.nan), "invalid", 0.5),
        (frame(0.5, up=0.3), "fallen", 0.5),
        (frame(0.7), "stale", 0.7),
    ]:
        node = ready()
        node.observe(sample, dt)
        assert node.command(dt) == STOP and node.phase == reason
    node = DistanceGoal(2, 0)
    assert node.command(6.1) == STOP and node.phase == "no_feedback"


def test_odometry_validation_and_out_of_tolerance():
    for value in [0, 5.01, math.nan]:
        with pytest.raises(ValueError):
            DistanceGoal(value, 0)
    for q in [(0, 0, 0, 0), (math.nan, 0, 0, 0)]:
        with pytest.raises(ValueError):
            feedback(0, (0, 0, 0.79), q, (0, 0, 0))
    node = ready()
    for i in range(5, 17):
        t = i * 0.1
        node.observe(frame(t, x=2.02, y=0.14), t)
        assert node.command(t) == STOP
    assert node.phase == "missed"


def test_real_g1_reaches_two_meters_then_stays_still():
    robot = Robot()
    goal = DistanceGoal(2, 0)
    command = STOP
    for i in range(400):
        robot.step(command)
        s = robot.state()
        now = s["time"]
        goal.observe(feedback(now, s["position"], s["quaternion"], s["linear"]), now)
        if i % 2:
            command = goal.command(now)
        if goal.done:
            break
    assert goal.phase == "reached" and goal.error < 0.08
    assert goal.current.speed < 0.1 and command == STOP
    assert goal.braked_at > goal.origin.stamp
    assert not robot.fallen


def test_loss_exercise_requires_explicit_stop_and_recovery():
    ok = {
        "test": "loss",
        "status": "stale",
        "zero_delay_s": 0.28,
        "feedback_restored": True,
        "final_planar_speed_m_s": 0.04,
        "events_s": {"start": 1.0, "zero": 1.94},
    }
    assert passed(ok)
    for patch in [
        {"zero_delay_s": 0.5},
        {"feedback_restored": False},
        {"final_planar_speed_m_s": 0.3},
        {"events_s": {}},
        {"status": "reached"},
    ]:
        assert not passed(ok | patch)


def test_slow_physics_counts_travel_in_sim_time_but_late_feedback_in_wall_time():
    goal = DistanceGoal(2, 0)
    # 模拟慢五倍的 CPU。25 秒墙钟只走过 5 秒仿真，反馈间隔仍满足要求。
    for i in range(251):
        goal.observe(frame(0.02 * i), 0.1 * i)
        cmd = goal.command(0.1 * i)
    assert cmd[0] == 0.5 and not goal.done
    assert goal.command(25.26) == STOP and goal.phase == "stale"
    # 里程计从非零时刻接入，行程预算相对第一帧计算。
    goal = DistanceGoal(2, 0)
    goal.observe(frame(100), 0)
    goal.observe(frame(122.01), 0.1)
    assert goal.command(0.1) == STOP and goal.phase == "timeout"


def test_duplicate_zero_commands_preserve_first_receipt():
    import json
    import socket
    import time

    from lab.ros import Bridge

    bus = Bridge(check=True, robot="t1")
    try:
        now = time.monotonic()
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sender:
            for t, cmd in [(now - 0.3, (0.5, 0, 0)), (now - 0.1, STOP), (now, STOP)]:
                sender.sendto(json.dumps([t, cmd]).encode(), str(bus.bus / "command"))
        assert bus.read() == STOP
        assert bus.changed_at == now - 0.1 and bus.received == now
    finally:
        bus.close()
