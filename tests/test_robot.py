"""Use real assets, real ONNX inference and real physics. No GPU or ROS required."""

import json

import numpy as np
import pytest

from lab.robot import Robot


@pytest.fixture(scope="module")
def sim():
    return Robot()


@pytest.fixture
def robot(sim):
    sim.reset()
    return sim


def run(robot, n, speed=0.0):
    for _ in range(n):
        robot.step((speed, 0, 0))


def test_frequency_and_order(robot):
    assert robot.model.nu == 29
    assert robot.dt == 0.02 and robot.substeps == 10
    assert robot.names[3] == "left_knee_joint"
    assert robot.names[9] == "right_knee_joint"
    assert np.allclose(robot.data.qpos[7 + robot.policy.ids], robot.policy.rest)
    assert robot.policy.session.get_inputs()[0].shape == [1, 480]


def test_stand_and_measure_imu(robot):
    run(robot, 150)
    state = robot.state()
    json.dumps(state, allow_nan=False)
    assert len(state["q"]) == len(state["dq"]) == len(state["effort"]) == 29
    assert not state["fallen"]
    assert np.linalg.norm(state["position"][:2]) < 0.08
    assert 0.73 < state["position"][2] < 0.83
    assert 8 < state["acceleration"][2] < 12
    assert np.isclose(np.linalg.norm(state["quaternion"]), 1)


@pytest.mark.parametrize("speed,low,high", [(-0.4, -2.7, -1.2), (0.5, 2.3, 3.15), (0.8, 3.7, 5.1)])
def test_walk(robot, speed, low, high):
    run(robot, 300, speed)
    assert low < robot.data.qpos[0] < high
    assert not robot.fallen
    assert np.all(np.abs(robot.data.actuator_force) <= robot.model.actuator_ctrlrange[:, 1] + 1e-6)


def test_command_validation(robot):
    np.testing.assert_allclose(robot.policy.command([8, -4, 2]), [1.0, -0.3, 0.2])
    for bad in ([1, 2], [np.nan, 0, 0], [0, np.inf, 0]):
        with pytest.raises(ValueError):
            robot.step(bad)


def test_reset_clears_history(robot):
    run(robot, 80, 0.5)
    final = robot.data.qpos.copy()
    run(robot, 50, -0.4)
    robot.reset()
    assert all(not history for history in robot.policy.history.values())
    assert robot.state()["time"] == 0
    run(robot, 80, 0.5)
    np.testing.assert_allclose(robot.data.qpos, final, atol=1e-8)


def test_unpowered_falls(robot):
    for _ in range(50):
        robot.step(active=False)
    assert robot.fallen
