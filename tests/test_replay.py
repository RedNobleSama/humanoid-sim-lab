"""真实 G1 采样、回放精度、足底接触、格式兼容与只读边界。"""

import base64
import csv
import io
import json

import mujoco as mj
import numpy as np
import pytest

from lab import archive, geometry, replay, trace
from lab.robot import Robot


def as_csv(rows):
    stream = io.StringIO()
    csv.writer(stream).writerows(rows)
    stream.seek(0)
    return stream


@pytest.fixture(scope="module")
def walk_rows():
    robot = Robot()
    sampler = trace.Sampler(robot)
    rows = [sampler.header]
    for _ in range(300):
        robot.step((0.5, 0.0, 0.0))
        rows.append(sampler.sample(active=True))
    return rows


def test_time_alignment_and_all_joints(walk_rows):
    data = trace.parse(as_csv(walk_rows), geometry.joint_names())
    assert data.version == 2 and len(data.frames) == 300
    assert data.locate(None) == data.locate(1) == 49
    assert data.locate(1.01) == 50
    assert data.locate(6) == 299
    for t in [0, 6.01, float("nan")]:
        with pytest.raises(ValueError, match="时间"):
            data.locate(t)
    f = data.frames[49]
    assert f["t"] == 1 and len(f["q"]) == len(f["effort"]) == len(f["target"]) == 29
    assert f["q"][3] == pytest.approx(0.26418, abs=0.005)
    assert f["target"][3] == pytest.approx(0.24124, abs=0.005)
    assert f["effort"][3] == pytest.approx(-5.01, abs=0.2)
    assert all(f["feet"][0] <= trace.CONTACT_N for f in data.frames[22:32])
    assert data.frames[21]["feet"][0] > trace.CONTACT_N
    assert data.frames[32]["feet"][0] > trace.CONTACT_N


def test_kinematics_reconstructs_real_pose_without_inference(monkeypatch):
    r = Robot()
    sample = trace.Sampler(r)
    rows = [sample.header]
    for _ in range(85):
        r.step((0.42, 0.01, 0.18))
        rows.append(sample.sample(active=True))
    data = trace.parse(as_csv(rows), r.names)

    def forbidden(*args, **kwargs):
        raise AssertionError("查看归档不能重新推理或推进时间")

    monkeypatch.setattr(Robot, "step", forbidden)
    monkeypatch.setattr(mj, "mj_step", forbidden)
    monkeypatch.setattr(type(r.policy), "infer", forbidden)
    model = geometry.model()
    d = mj.MjData(model)
    geometry.kinematics(model, d, data.frames[-1])
    np.testing.assert_array_equal(d.qpos, r.data.qpos)
    np.testing.assert_allclose(d.xpos, r.data.xpos, atol=1e-12)
    np.testing.assert_allclose(d.xmat, r.data.xmat, atol=1e-12)
    poses = np.frombuffer(base64.b64decode(geometry.poses(data.frames)), dtype="<f4").reshape(
        -1, 30, 7
    )
    np.testing.assert_allclose(poses[-1, :, :3], r.data.xpos[1:], atol=1e-6)
    np.testing.assert_allclose(poses[-1, :, 3:], r.data.xquat[1:], atol=1e-6)
    assert d.time == 1.7


def test_legacy_trace_does_not_invent_orientation_or_controls(walk_rows):
    data = trace.parse(as_csv([row[:39] for row in walk_rows]), geometry.joint_names())
    assert data.version == 1 and len(data.frames[0]["q"]) == 29
    assert set(data.frames[-1]) == {"position", "cmd", "q", "velocity", "t"}
    content = replay.payload(data, "old.csv")
    assert content["poses"] is None
    assert data.frames[-1]["position"] == walk_rows[-1][4:7]
    assert 'id="model">null</script>' in replay.page(content)


@pytest.mark.parametrize(
    "field,value,message",
    [
        ("time_s", 0.02, "时间异常"),
        ("time_s", 0.06, "时间异常"),
        ("time_s", -0.1, "时间异常"),
        ("trace_version", 5, "版本"),
        ("base_qw", 0, "四元数"),
        ("body_vx", "nan", "有限"),
        ("left_foot_n", -1, "法向力"),
        ("active", 0, "撤力"),
        ("effort_right_knee_joint", "", "缺失"),
    ],
)
def test_invalid_sample_fails_at_its_line(walk_rows, field, value, message):
    bad = walk_rows[2].copy()
    bad[walk_rows[0].index(field)] = value
    with pytest.raises(ValueError, match="第 3 行.*" + message):
        trace.parse(as_csv([*walk_rows[:2], bad]), geometry.joint_names())


def test_rejects_missing_or_out_of_order_fields(walk_rows):
    names = geometry.joint_names()
    with pytest.raises(ValueError, match="名称"):
        trace.parse(as_csv(walk_rows[:2]), names[::-1])
    with pytest.raises(ValueError, match="没有采样"):
        trace.parse(as_csv(walk_rows[:1]), names)
    with pytest.raises(ValueError, match="列数"):
        trace.parse(as_csv([walk_rows[0], walk_rows[1][:-1]]), names)
    one = trace.parse(as_csv(walk_rows[:2]), names)
    assert one.locate(None) == one.locate(0.02) == 0


def test_support_and_passive_force_are_separate():
    stand, _ = replay.demo("stand")
    drop, _ = replay.demo("drop")
    mass = geometry.model().body_mass.sum()
    weight = mass * abs(geometry.model().opt.gravity[2])
    assert all(min(f["feet"]) > 100 for f in stand.frames[49:])
    assert sum(stand.frames[-1]["feet"]) == pytest.approx(weight, rel=0.025)
    assert all(f["target"] is None and not any(f["effort"]) for f in drop.frames)
    assert any(sum(f["feet"]) > 100 for f in drop.frames)
    assert drop.frames[-1]["feet"] == [0, 0] and drop.frames[-1]["position"][2] < 0.2


def test_offline_contains_real_model_and_escapes_user_title(walk_rows):
    data = trace.parse(as_csv(walk_rows[:4]), geometry.joint_names())
    content = replay.payload(data, "</script><test>.csv", joint="right_knee_joint")
    html = replay.page(content)
    assert "<script src=" not in html and '<link rel="stylesheet"' not in html
    assert "</script><test>" not in html
    extracted = json.loads(html.split('id="record">')[1].split("</script>")[0])
    assert content == extracted and content["joint"] == 9
    model = json.loads(html.split('id="model">')[1].split("</script>")[0])
    assert "BSD 3-Clause" in model["license"]
    assert len(model["parts"]) == 36
    assert {p["body"] for p in model["parts"]} == set(range(30))
    for part in model["parts"]:
        vertices = np.frombuffer(base64.b64decode(part["vertices"]), dtype="<i2").reshape(-1, 6)
        faces = np.frombuffer(base64.b64decode(part["triangles"]), dtype="<u2").reshape(-1, 3)
        assert faces.max() < len(vertices)


def test_archive_selection_integrity_and_local_only(tmp_path, monkeypatch):
    monkeypatch.setattr(archive, "STORE", tmp_path)
    with pytest.raises(ValueError, match="还没有步态"):
        replay.from_archive("latest")
    p = {"speed": 0.5, "yaw": 0.0, "lateral": 0.0, "seconds": 1.0, "passive": False}
    record = archive.run("walk", p)
    key = record["id"]
    assert record["protocol"]["trace_version"] == 2
    original = tmp_path / key / "trace.csv"
    before = original.read_bytes()
    (tmp_path / "20261213-141111-study-aabbcc").mkdir()
    assert replay.catalog()[0]["key"] == key
    assert len(replay.ids()) == 1
    assert replay.from_archive("latest")[1] == key
    assert replay.for_web(key)["frames"][-1]["t"] == 1
    assert original.read_bytes() == before
    for source in [str(original), "../" + key, "20261213-141111-study-aabbcc"]:
        with pytest.raises(ValueError, match="walk"):
            replay.for_web(source)
    original.write_bytes(before + b"\n")
    with pytest.raises(ValueError, match="已改变"):
        replay.for_web(key)
