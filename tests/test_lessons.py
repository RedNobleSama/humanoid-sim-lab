"""Test the same commands that travel over the browser's WebSocket."""

import time
from types import SimpleNamespace

import pytest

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
