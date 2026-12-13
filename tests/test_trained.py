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
