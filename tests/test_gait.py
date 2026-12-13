"""既对照部署轨迹，也检查观测时间、命令裁剪与外部动作的所有权。"""

import gymnasium as gym
import numpy as np
import pytest

from lab.gait import GaitEnv, audit


def test_gait_matches_live_inference():
    report = audit()
    frame = report["sample"]
    assert report["matched"] == 300 and len(frame["obs"]) == 480
    knee = frame["joints"][9]
    assert (knee["name"], knee["motor_index"]) == ("left_knee_joint", 3)
    assert knee["limit_nm"] == 139
    assert knee["target_rad"] == pytest.approx(0.24124, abs=1e-5)
    assert knee["actual_rad"] == pytest.approx(0.26418, abs=1e-5)


def test_observe_once_and_no_action_alias():
    env = GaitEnv(horizon=2)
    with pytest.raises(gym.error.ResetNeeded):
        env.expert()
    obs, _ = env.reset(options={"command": [[0, 0, 0], [3, -1, 1]]})
    obs.fill(51)
    a = env.expert()
    b = env.expert()
    np.testing.assert_array_equal(a, b)
    obs, reward, failed, timeout, info = env.step(a)
    a.fill(25)
    np.testing.assert_array_equal(obs[-29:], b)
    np.testing.assert_array_equal(env.robot.policy.action, b)
    assert not obs[30:42].any() and not obs[335:-29].any()
    np.testing.assert_allclose(obs[42:45], [1, -0.3, 0.2])
    np.testing.assert_allclose(info["command"], [0, 0, 0])
    assert reward <= 1 and not failed and not timeout and env.observation_space.contains(obs)
    _, _, _, timeout, info = env.step(env.expert())
    assert timeout and info["time"] == 0.04
    with pytest.raises(gym.error.ResetNeeded):
        env.step(b)


def test_seed_initial_state_and_invalid_actions():
    env = GaitEnv(horizon=5)

    def initial(seed):
        return env.reset(seed=seed, options={"jitter": 0.02})[0]

    a, b, c = initial(27), initial(3), initial(27)
    assert np.array_equal(a, c) and not np.array_equal(a, b)
    for action in (np.zeros(37), np.full(29, np.nan)):
        with pytest.raises(ValueError, match="29"):
            env.step(action)
    assert env.robot.ticks == 0
    env.step(np.full(29, 20.0))
    limits = env.robot.model.actuator_ctrlrange[:, 1]
    torque = np.abs(env.robot.data.actuator_force)
    assert np.all(torque <= limits) and (torque == limits).any()
    for bad in ({"jitter": 0.2}, {"speed": 0.2}, {"command": [1, 2]}, {"command": [1, 0, np.inf]}):
        with pytest.raises(ValueError):
            env.reset(options=bad)
