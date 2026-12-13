"""每个注册机型都需通过的仿真接口测试。只装一个机型时可用 ./sim check --robot t1。"""

import csv
import io
import json
import os
from dataclasses import replace

import numpy as np
import pytest

from lab import archive, geometry, replay, trace
from lab.robot import STOP, Robot
from lab.web import Session
from robots import ROBOTS, get_robot
from ros2.distance import DistanceGoal, feedback

KEYS = [os.environ["SIM_CHECK_ROBOT"]] if "SIM_CHECK_ROBOT" in os.environ else list(ROBOTS)


@pytest.fixture(scope="module", params=KEYS)
def machine(request):
    return Robot(robot=request.param)


@pytest.fixture
def robot(machine):
    machine.reset()
    return machine


def test_profile_is_aligned_with_model_and_policy(robot):
    spec, m = robot.spec, robot.model
    assert spec.axes == m.nu == len(robot.names) == len(set(robot.names))
    assert spec.actions == len(set(robot.policy.ids)) == len(robot.policy.action)
    assert robot.dt == 0.02 and robot.substeps == 10
    np.testing.assert_allclose(robot.policy.bounds, spec.limits)
    assert set(spec.knees).issubset(robot.names)
    assert robot.names == geometry.joint_names(spec.key)
    layout = geometry.layout(spec.key)
    assert len(layout["parents"]) == m.nbody - 1
    for i, name in enumerate(robot.names):
        assert layout["jointBodies"][i] + 1 == m.joint(name).bodyid[0]
    assert layout["feet"] == [m.body(name).id - 1 for name in spec.feet]
    robot.step()
    assert robot.policy.observation.shape == ({"g1": 480, "t1": 720, "n1": 960}[spec.key],)
    assert robot.state()["base"] == spec.base
    assert robot.state()["robot"] == spec.key


def test_standing_and_imu(robot):
    for _ in range(150):
        robot.step()
    state = robot.state()
    json.dumps(state, allow_nan=False)
    assert not state["fallen"]
    assert np.linalg.norm(state["position"][:2]) < 0.08
    assert 8 < state["acceleration"][2] < 12
    assert len(state["angular"]) == 3
    assert all(len(state[k]) == robot.spec.axes for k in ("q", "dq", "effort"))


def test_walk_session_limits_and_reproducible_reset(robot):
    m = robot.model
    bounds = np.where(m.actuator_ctrllimited[:, None], m.actuator_ctrlrange, m.actuator_forcerange)
    session = Session(robot)
    session.command({"op": "trial"})
    for _ in range(300):
        session.advance()
        effort = robot.data.actuator_force
        assert np.all(effort >= bounds[:, 0] - 1e-6) and np.all(effort <= bounds[:, 1] + 1e-6)
        assert not robot.fallen
    snapshot = session.values()
    assert snapshot["robot"] == robot.spec.key
    assert snapshot["t"] == 6 and snapshot["paused"] and snapshot["lesson"] == "done"
    target = {"g1": 2.761, "t1": 2.316, "n1": 2.933}[robot.spec.key]
    assert snapshot["x"] == pytest.approx(target, abs=0.12)
    assert abs(snapshot["y"]) < 0.3
    assert max(abs(row[1] - row[2]) for row in session.trace) > 0.16
    for index, name in enumerate(robot.spec.knees):
        assert snapshot["knees"][index] == robot.data.joint(name).qpos[0]
    end = robot.data.qpos.copy()
    session.command({"op": "drop"})
    for _ in range(50):
        session.advance()
    assert robot.fallen and not session.active and not any(robot.data.actuator_force)
    session.command({"op": "reset"})
    assert robot.ticks == 0 and not robot.fallen and robot.policy.observation is None
    for _ in range(300):
        robot.step((0.5, 0, 0))
    np.testing.assert_allclose(robot.data.qpos, end, atol=1e-8)


def test_reverse_strafe_and_command_validation(robot):
    for command in ((1, 2), (0, np.inf, 0), (np.nan, 0, 0)):
        with pytest.raises(ValueError):
            robot.step(command)
    assert robot.ticks == 0
    for command, axis, sign in [
        ((robot.spec.reverse, 0, 0), 0, -1),
        ((0, robot.spec.strafe, 0), 1, 1),
    ]:
        robot.reset()
        for _ in range(150):
            robot.step(command)
        assert sign * robot.data.qpos[axis] > 0.1 and not robot.fallen


def test_odom_loop_with_profile_settings(robot):
    goal = DistanceGoal(2, 0, **robot.spec.goal)
    command = STOP
    for i in range(450):
        robot.step(command)
        s = robot.state()
        now = s["time"]
        goal.observe(feedback(now, s["position"], s["quaternion"], s["linear"]), now)
        if i % 2:
            command = goal.command(now)
        if goal.done:
            break
    assert goal.phase == "reached" and goal.error < 0.08
    assert command == STOP and goal.current.speed < 0.1 and not robot.fallen


def test_replay_identifies_recording_and_respects_contact_source(robot):
    sampler = trace.Sampler(robot)
    robot.step((0.5, 0, 0))
    for version in (1, trace.VERSION, trace.LAB_VERSION):
        header = trace.columns(robot.names, version=version)
        stream = io.StringIO()
        row = (
            trace.lab_sample(robot.state(), "physx", robot.policy.target)
            if version == trace.LAB_VERSION
            else sampler.sample(active=True)[: len(header)]
        )
        csv.writer(stream).writerows([header, row])
        for names in (None, robot.names):
            stream.seek(0)
            data = trace.parse(stream, names)
            assert data.robot == robot.spec.key and data.version == version
            assert (data.frames[0].get("feet") is not None) == (version == trace.VERSION)
            record = replay.payload(data, "单帧")
            assert record["joint"] == robot.names.index(robot.spec.knees[0])
            assert bool(record["poses"]) == (version != 1)
        stream.seek(0)
        with pytest.raises(ValueError, match="关节"):
            trace.parse(stream, robot=next(key for key in ROBOTS if key != robot.spec.key))


def test_archive_repeat_and_replay_keep_robot(robot, monkeypatch, tmp_path):
    monkeypatch.setattr(archive, "STORE", tmp_path)
    key = robot.spec.key
    params = {
        "robot": key,
        "seconds": 0.4,
        "speed": 0.5,
        "lateral": 0.0,
        "yaw": 0.0,
        "passive": False,
    }
    first = archive.run("walk", params)
    saved = archive.read(first["id"])
    assert saved["parameters"]["robot"] == key
    assert robot.spec.weights in saved["environment"]["assets_sha256"]
    assert robot.spec.lock in saved["environment"]["locks_sha256"]
    assert all(source in saved["environment"]["source_sha256"] for source in robot.spec.sources)
    later = archive.run("walk", params, saved)
    assert later["comparison"]["identical_csv"]
    data, _ = replay.from_archive("latest", key)
    assert data.robot == key and len(data.frames) == 20
    other = next(profile for profile in ROBOTS if profile != key)
    assert first["id"] not in {item["key"] for item in replay.catalog(other)}
    with pytest.raises(ValueError, match="属于"):
        replay.from_archive(first["id"], other)


def test_registry_and_unsupported_options():
    ports = [spec.web_port(backend) for spec in ROBOTS.values() for backend in spec.backends]
    assert len(ports) == len(set(ports)) and 8930 not in ports
    for invalid in ("../t1", "T1", None, [], "g1;t1"):
        with pytest.raises(ValueError, match="机型"):
            get_robot(invalid)
    with pytest.raises(ValueError, match="学生"):
        replace(get_robot("n1"), student=False).validate(student=True)
    with pytest.raises(ValueError, match="尚未接入"):
        get_robot("t1").validate("kit")


@pytest.mark.skipif("t1" not in KEYS, reason="未选择 T1")
def test_t1_history_policy_order_and_fixed_camera():
    from robots.booster_t1.policy import T1Policy

    robot = Robot(robot="t1")
    p = robot.policy
    with pytest.raises(ValueError):
        T1Policy(["nonexistent"] + robot.names[1:])
    with pytest.raises(ValueError):
        p.set_action(np.zeros(23))
    with pytest.raises(ValueError):
        p.predict(np.full(720, np.nan))
    assert (robot.spec.axes, robot.spec.actions, p.ids[5], p.ids[15]) == (23, 21, 11, 14)
    assert robot.names[11] == "left_hip_pitch_joint"
    assert robot.model.nbody == 26 and robot.model.body("head_realsense_rgb_link").mass[0] == 0
    assert len(geometry.meshes("t1")["parts"]) == 25
    robot.step((0.5, 0, 0))
    assert np.count_nonzero(p.history[:-1]) == 0
    np.testing.assert_allclose(p.history[-1, :9], [0, 0, 0, 0, 0, -1, 0.5, 0, 0])
    # 锁定策略的首帧 TorchScript 参考值。完整比对见 isaac.verify_t1。
    np.testing.assert_allclose(
        p.action[[0, 5, 15, 18]], [0.130271, -0.107341, -0.199953, -0.511839], atol=2e-6
    )
    prior = p.action.copy()
    robot.step()
    np.testing.assert_array_equal(p.history[-1, -21:], prior)
    np.testing.assert_allclose(p.target[p.ids], p.rest[p.ids] + 0.25 * p.action)
    np.testing.assert_array_equal(p.target[:2], [0, 0])
    robot.reset()
    assert not np.any(p.history) and not np.any(p.action)


@pytest.mark.skipif("n1" not in KEYS, reason="未选择 N1")
def test_n1_initial_pose_contact_and_network_mapping():
    import mujoco as mj

    from robots.fourier_n1.policy import N1Policy

    r = Robot(robot="n1")
    m, d, p = r.model, r.data, r.policy
    assert m.body_mass.sum() == pytest.approx(39.727, abs=1e-5)
    assert d.qpos[2] == pytest.approx(0.70) and d.ncon == 0
    floor = m.geom(r.spec.floor).id
    for name in r.spec.feet:
        # 同一只脚包含网格与薄碰撞盒。只查网格会高估离地距离。
        ids = np.flatnonzero(
            (m.geom_bodyid == m.body(name).id) & ((m.geom_contype | m.geom_conaffinity) != 0)
        )
        gaps = [mj.mj_geomDistance(m, d, floor, i, 1.0, None) for i in ids]
        assert min(gaps) == pytest.approx(0.008476, abs=1e-5)
    assert len(geometry.meshes("n1")["parts"]) == 29
    np.testing.assert_array_equal(m.joint("left_hip_pitch_joint").axis, [0, 1, 0])
    np.testing.assert_allclose(m.jnt_range[1], [-2.617, 2.617])
    np.testing.assert_allclose(m.actuator_ctrlrange[0], [-95, 95])
    np.testing.assert_allclose(np.rad2deg(p.rest[:6]), [-14, 0, 0, 29.5, 0, -13.7])
    assert r.names[4:6] == ["left_ankle_roll_joint", "left_ankle_pitch_joint"]
    assert r.names[12] == "waist_yaw_joint"
    assert r.names[0] == "left_hip_pitch_joint"
    with pytest.raises(ValueError):
        N1Policy(r.names[:-1] + [r.names[0]])
    with pytest.raises(ValueError):
        p.set_action(np.zeros(21))
    with pytest.raises(ValueError):
        p.predict(np.zeros(720))
    with pytest.raises(ValueError):
        p.predict(np.full(960, np.nan))
    r.step((0.5, 0, 0))
    assert p.history.shape == (20, 48) and not p.history[:-1].any()
    np.testing.assert_allclose(p.history[-1, :9], [0.5, 0, 0, 0, 0, 0, 0, 0, -1])
    np.testing.assert_allclose(p.action[:3], [-0.05230083, 0.15928784, -0.03563765], atol=2e-6)
    previous = p.action.copy()
    angular = d.sensor(r.spec.gyro).data.copy()
    dq = d.qvel[6:19].copy()
    r.step((0.1, -0.2, 0.2))
    np.testing.assert_allclose(p.history[-1, :3], [0.1, -0.2, 0.05])
    np.testing.assert_allclose(p.history[-1, 3:6], angular * 0.25, atol=1e-7)
    np.testing.assert_allclose(p.history[-1, 22:35], dq * 0.1, atol=1e-6)
    np.testing.assert_array_equal(p.history[-1, 35:], previous)
    np.testing.assert_array_equal(p.target[13:], np.zeros(10))
    assert d.ncon > 0
    p.set_action(np.full(13, 1e3))
    np.testing.assert_allclose(p.target[:13], p.rest[:13] + p.upper)
    r.reset()
    assert not p.history.any() and not p.action.any()
    # 电机顺序变化时仍按同一组名字分配动作。
    rev = N1Policy(list(reversed(r.names)))
    rev.set_action(previous)
    np.testing.assert_allclose(rev.target[::-1][:13], p.rest[:13] + previous)
    np.testing.assert_allclose(rev.target[::-1][13:], 0)


def test_joint_rig_and_replay_preserve_initial_robot(robot, tmp_path):
    from lab import joint

    key = robot.spec.key
    start = robot.data.qpos.copy()
    record = joint.sample(key)
    info = record["joints"][record["joint"]]
    assert info["motor"] == robot.names.index("left_hip_pitch_joint")
    assert info["action"] == robot.policy.ids.tolist().index(info["motor"])
    assert list(record["joints"]) == robot.names
    rig = joint.rig(key)
    assert rig.model.nq == robot.spec.axes
    assert not rig.model.opt.gravity.any()
    assert record["frames"][100]["target"] == pytest.approx(info["rest"] + 20)
    assert len(record["frames"]) == 201
    assert record["frames"][0]["angle"] == pytest.approx(info["rest"])
    assert record["frames"][50]["angle"] < record["frames"][50]["target"]
    assert record["frames"][-1]["target"] == pytest.approx(info["rest"])
    assert all(info["torque"][0] <= f["effort"] <= info["torque"][1] for f in record["frames"])
    assert record["frames"][50]["angle"] > joint.sample(key, gain=0.6)["frames"][50]["angle"]
    np.testing.assert_array_equal(robot.data.qpos, start)
    assert robot.ticks == 0 and robot.policy.observation is None
    f = tmp_path / "bench.csv"
    f.write_text(record["csv"])
    assert joint.read_csv(f) == record
    html = joint.page(key, record)
    assert "<script src=" not in html and "__JOINT__" not in html
    assert 'rel="stylesheet"' not in html
    assert "left_hip_pitch_joint" in html
    if key == "n1":
        assert record["frames"][50]["angle"] == pytest.approx(-6.317, abs=0.01)
        assert record["joints"]["left_wrist_yaw_joint"]["action"] is None
        assert "FFTAI/Wiki-GRx-Mujoco" in html
    if key == "t1":
        assert record["joints"]["aahead_yaw_joint"]["action"] is None
    with pytest.raises(ValueError, match="机型"):
        joint.read_csv(f, next(k for k in ROBOTS if k != key))
    lines = record["csv"].splitlines()
    for problem in (
        lines[:-1],
        lines[:5] + lines[6:7] + lines[5:6] + lines[7:],
        [lines[0].replace("target_rad", "actual"), *lines[1:]],
    ):
        f.write_text("\n".join(problem))
        with pytest.raises(ValueError):
            joint.read_csv(f)
    for invalid in (
        {"name": "../" + key},
        {"degrees": np.nan},
        {"degrees": 46},
        {"gain": 0},
        {"gain": np.inf},
    ):
        with pytest.raises(ValueError):
            joint.sample(key, **invalid)
    lo, hi = info["range"]
    assert lo < 0 < hi
    assert joint.sample(key, degrees=-10)["frames"][100]["target"] == pytest.approx(
        info["rest"] - 10
    )


@pytest.mark.parametrize("key", KEYS)
def test_gym_and_deployment_match_every_control_tick(key):
    from lab.gait import GaitEnv, audit

    spec = get_robot(key)
    env = GaitEnv(3, robot=key)
    initial, _ = env.reset(seed=27, options={"jitter": 0.01})
    assert env.observation_space.contains(initial)
    assert initial.shape == (spec.observations,)
    assert env.action_space.contains(env.expert())
    assert env.expert().shape == (spec.actions,)
    if key != "g1":
        result = audit(key)
        assert result["matched"] == 300
        assert result["stack"] * result["observations"][-1]["stop"] == spec.observations
        assert len(result["held"]) == spec.axes - spec.actions
        assert len(result["sample"]["joints"]) == spec.actions
        if key == "t1":
            assert result["held"] == ["aahead_yaw_joint", "aahead_pitch_joint"]
            assert result["sample"]["joints"][15]["motor_index"] == 14
    env.close()
