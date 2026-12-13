"""Test the same commands that travel over the browser's WebSocket."""

import time
from types import SimpleNamespace

import mujoco as mj
import numpy as np
import pytest

from lab.render import PoseDisplay
from lab.robot import STOP, Robot
from lab.web import Session


@pytest.fixture(scope="module")
def robot():
    return Robot()


def test_trial_stops_on_the_exact_tick(robot):
    lesson = Session(robot)
    lesson.command({"op": "trial"})
    for _ in range(300):
        assert not lesson.paused
        lesson.advance()
    state = lesson.values()
    assert state["t"] == 6 and state["paused"] and state["lesson"] == "done"
    assert 2.5 < state["x"] < 3.0
    assert len(lesson.trace) == 301 and len(state["knees"]) == 2
    assert max(abs(row[1] - row[2]) for row in lesson.trace) > 0.2
    lesson.command({"op": "step"})
    assert lesson.values()["t"] == 6.02 and lesson.paused
    assert lesson.lesson == "" and len(lesson.trace) == 301


def test_drop_reset_and_move(robot):
    lesson = Session(robot)
    lesson.command({"op": "drop"})
    for _ in range(50):
        lesson.advance()
    assert lesson.values()["t"] == 1 and lesson.paused and not lesson.active and robot.fallen
    assert lesson.rate == 0.25 and lesson.values()["z"] < 0.2
    lesson.command({"op": "move", "value": [0.5, 0, 0]})
    assert lesson.rate == 1.0 and lesson.active and not robot.fallen
    assert lesson.cmd == (0.5, 0, 0)
    lesson.command({"op": "reset"})
    assert lesson.cmd == STOP and len(lesson.trace) == 1


def test_command_filter_and_pause(robot):
    lesson = Session(robot)
    lesson.command({"op": "pause"})
    lesson.command({"op": "view", "value": "side"})
    lesson.command({"op": "rate", "value": 0.5})
    assert lesson.paused and lesson.view == "side" and lesson.rate == 0.5
    for item in ({"op": "shell"}, {"op": "rate", "value": 100}, {"op": "view", "value": "bad"}):
        with pytest.raises(ValueError):
            lesson.command(item)


def test_ros_takes_priority_then_returns_to_stand(robot):
    published = []
    bridge = SimpleNamespace(
        read=lambda: (0.4, 0.0, 0.0), received=time.monotonic(), publish=published.append
    )
    lesson = Session(robot, bridge)
    lesson.advance()
    assert lesson.source == "ros" and published[-1]["command"][0] == 0.4
    with pytest.raises(ValueError):
        lesson.command({"op": "move", "value": [1, 0, 0]})
    bridge.received -= 1
    lesson.advance()
    assert lesson.source == "local" and lesson.cmd == STOP


def test_pose_display_reconstructs_geometry_without_integrating(robot, monkeypatch):
    robot.reset()
    for _ in range(64):
        robot.step((0.5, 0.05, -0.15))
    snapshot = robot.state()

    def no_step(*_):
        raise AssertionError("显示模型不应推进物理")

    monkeypatch.setattr(mj, "mj_step", no_step)
    monkeypatch.setattr(mj, "mj_forward", no_step)
    display = PoseDisplay(robot.model)
    display.update(snapshot)
    np.testing.assert_array_equal(display.data.qpos, robot.data.qpos)
    np.testing.assert_allclose(display.data.geom_xpos, robot.data.geom_xpos, atol=1e-10)
    np.testing.assert_allclose(display.data.geom_xmat, robot.data.geom_xmat, atol=1e-10)
    assert display.data.time == snapshot["time"] and display.data is not robot.data
    assert robot.state() == snapshot


def test_session_and_bridge_read_same_backend_sample(robot):
    published = []
    bridge = SimpleNamespace(read=lambda: STOP, received=-1e6, publish=published.append)
    # 让界面只能访问公共接口，不能读取 MuJoCo 内部的 qpos。
    proxy = SimpleNamespace(
        backend="physx",
        names=robot.names,
        reset=robot.reset,
        step=robot.step,
        policy=robot.policy,
        state=robot.state,
    )
    session = Session(proxy, bridge)
    session.advance()
    state = session.values()
    packet = published[-1]
    assert state["backend"] == "physx" and state["t"] == packet["time"] == 0.02
    assert state["startHeight"] == pytest.approx(0.793)
    assert [state["x"], state["y"], state["z"]] == packet["position"]
    assert state["vx"] == packet["linear"][0]
    assert state["knees"] == [packet["q"][i] for i in session.knees]


def test_queued_ros_command_stays_expired_after_pause():
    import json
    import socket

    from lab.ros import Bridge

    bus = Bridge(check=True)
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sender:
            packet = json.dumps([time.monotonic() - 1, [0.45, 0, 0]])
            sender.sendto(packet.encode(), str(bus.bus / "command"))
            assert bus.read() == STOP
            packet = json.dumps([time.monotonic(), [0.3, 0, 0]])
            sender.sendto(packet.encode(), str(bus.bus / "command"))
            assert bus.read() == (0.3, 0, 0)
    finally:
        bus.close()
