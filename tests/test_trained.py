"""学生策略加载、可重复的采样计划与本地报告边界。"""

import json

import numpy as np
import pytest

from isaac import imitate
from lab import archive, trained


def test_instruction_plan_is_reproducible_and_has_a_change():
    a, b = [imitate.instructions(np.random.default_rng(42), 2) for _ in range(2)]
    commands = a[0]["command"]
    np.testing.assert_array_equal(commands, b[0]["command"])
    assert commands.shape == (250, 3)
    assert not np.array_equal(commands[124], commands[125])
    assert np.all(np.abs(commands[:, 1]) <= 0.3) and np.all(np.abs(commands[:, 2]) <= 0.2)
    assert a[1] == b[1] and a[0]["jitter"] == b[0]["jitter"]


def test_model_loading_requires_matching_run_and_digest(tmp_path, monkeypatch):
    monkeypatch.setattr(trained, "STORE", tmp_path)
    assert trained.model() is None
    assert 'id="data">null' in trained.latest_page()
    with pytest.raises(ValueError, match="imitate"):
        trained.model("student")
    key = "20261213-120500-aaaaaa"
    base = tmp_path / key
    base.mkdir()
    sample = base / "student.onnx"
    sample.write_bytes(b"test data")
    assert trained.index() == []
    (base / "manifest.json").write_text(
        json.dumps({"version": 1, "sha256": {"student.onnx": archive.digest(sample)}})
    )
    assert trained.model(key) == trained.model("student") == sample
    for other in ["../../data", "student.onnx", "..", key + "/../" + key]:
        with pytest.raises(ValueError):
            trained.model(other)
    sample.write_bytes(b"changed")
    with pytest.raises(ValueError, match="校验"):
        trained.model(key)
    sample.unlink()
    sample.symlink_to(base / "manifest.json")
    with pytest.raises(ValueError, match="链接"):
        trained.model(key)


def test_training_report_is_offline_and_does_not_load_local_html():
    unsafe = "</script><b>test</b>"
    output = trained.page({"id": unsafe}, offline=True)
    assert unsafe not in output
    assert "<script src=" not in output and '<link rel="stylesheet"' not in output
    assert '<div id="links" hidden>' in output
    assert "__TRAINING__" not in output


def test_t1_training_is_isolated_from_g1_and_n1(tmp_path, monkeypatch):
    monkeypatch.setattr(trained, "STORE", tmp_path)
    run_id = "20261213-224500-12ee12"
    t = tmp_path / "t1" / run_id
    t.mkdir(parents=True)
    file = t / "student.onnx"
    file.write_bytes(b"test-t1")
    meta = {
        "version": 2,
        "id": run_id,
        "robot": "t1",
        "sha256": {"student.onnx": archive.digest(file)},
    }
    (t / "manifest.json").write_text(json.dumps(meta))
    assert trained.index() == []
    assert trained.model("student", "t1") == file
    assert trained.model(run_id, "t1") == file
    with pytest.raises(ValueError):
        trained.model(run_id, "g1")
    with pytest.raises(ValueError):
        trained.model(run_id, "n1")
    for other in ({"id": "20261213-231500-aabbaa"}, {"robot": "g1"}, {"version": 1}):
        (t / "manifest.json").write_text(json.dumps(meta | other))
        with pytest.raises(ValueError, match="校验"):
            trained.model("student", "t1")
    html = trained.page({"robot": "t1"})
    assert "加速进化 T1" in html and "720 维" in html and "21 个动作" in html
    assert "G1" not in html and "/replay?robot=t1#first" in html


def test_t1_exploration_covers_stance_strafe_forward_turn_and_reverse():
    plan = [imitate.t1_instructions(np.random.default_rng(n), n) for n in range(14)]
    samples = np.stack([p["command"][0] for p, _ in plan])
    assert not samples[0].any()
    assert abs(samples[1, 1]) > 0.3 and samples[1, 0] == 0
    assert samples[5, 0] > 0.4 and samples[5, 2] != 0
    assert samples[9, 0] < 0
    assert all(0 < p["jitter"] <= 0.02 and 0 <= noise <= 0.14 for p, noise in plan)
    assert not np.array_equal(plan[3][0]["command"][0], plan[3][0]["command"][-1])


def test_n1_exploration_uses_command_limits_and_angular_noise():
    from robots import N1

    limits = np.array(N1.limits)
    plan = [imitate.n1_instructions(np.random.default_rng(42 + i), i) for i in range(16)]
    commands = np.stack([p["command"] for p, _ in plan])
    assert commands.shape == (16, imitate.STEPS, 3)
    assert (commands >= limits[:, 0]).all() and (commands <= limits[:, 1]).all()
    assert not commands[0].any() and commands[8, 0, 0] < 0
    assert abs(commands[1, 0, 1]) >= 0.2 and commands[4, 0, 2] != 0
    assert not np.array_equal(commands[3, 124], commands[3, 125])
    assert all(0 < p["jitter"] <= 0.02 and 0 <= noise <= 0.032 for p, noise in plan)


def test_n1_student_identity_and_joint_targets(tmp_path, monkeypatch):
    from lab.robot import Robot
    from robots import N1
    from robots.fourier_n1 import policy

    monkeypatch.setattr(trained, "STORE", tmp_path)
    name = "20261213-210000-abcde1"
    root = tmp_path / "n1" / name
    root.mkdir(parents=True)
    file = root / "student.onnx"
    file.write_bytes(b"n1")
    meta = {"version": 2, "robot": "n1", "id": name, "sha256": {file.name: archive.digest(file)}}
    (root / "manifest.json").write_text(json.dumps(meta))
    assert trained.model("student", "n1") == file
    for other in ("t1", "g1"):
        with pytest.raises(ValueError):
            trained.model(name, other)

    def student(spec, model):
        assert spec is N1 and model == file
        return lambda obs: np.arange(13, dtype=np.float32) / 100

    monkeypatch.setattr(policy, "StudentNetwork", student)
    r = Robot(file, robot="n1")
    r.step((0.5, 0, 0))
    p = r.policy
    assert p.model_file == file and p.observation.shape == (960,)
    assert not p.observation[:-48].any()
    np.testing.assert_allclose(p.target[p.ids] - p.rest[p.ids], np.arange(13) / 100)
    held = np.setdiff1d(np.arange(N1.axes), p.ids)
    assert len(held) == 10
    np.testing.assert_array_equal(p.target[held], p.rest[held])
    html = trained.page({"robot": "n1"})
    assert "960 维" in html and "13 个动作" in html and "/stress?robot=n1" in html
    (root / "manifest.json").write_text(json.dumps(meta | {"robot": "t1"}))
    with pytest.raises(ValueError, match="校验"):
        trained.model("student", "n1")
