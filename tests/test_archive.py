"""本地实验归档的可复现性、原件保护和参数校验。"""

import json

import pytest

from lab import archive


@pytest.fixture
def store(tmp_path, monkeypatch):
    path = tmp_path / "examples"
    monkeypatch.setattr(archive, "STORE", path)
    return path


@pytest.fixture
def walk():
    return {"seconds": 0.4, "speed": 0.5, "passive": False, "lateral": 0.0, "yaw": 0.0}


def test_record_then_repeat_preserves_original(store, walk, capsys):
    first = archive.run("walk", walk)
    folder = store / first["id"]
    manifest = (folder / "manifest.json").read_bytes()
    env = first["environment"]
    assert env["packages"]["mujoco"] and env["packages"]["onnxruntime"]
    assert len(env["assets_sha256"]["policy.onnx"]) == 64
    assert str(archive.ROOT).encode() not in manifest
    baseline = archive.read("latest")
    baseline["environment"]["commit"] = "different-version"
    second = archive.run("walk", walk, baseline)
    assert second["id"] != first["id"]
    assert second["comparison"]["environment_changes"] == ["commit"]
    assert second["comparison"]["identical_csv"]
    assert all(v == 0 for v in second["comparison"]["delta"].values())
    assert second["comparison"]["original"] == first["id"]
    assert (folder / "manifest.json").read_bytes() == manifest
    assert archive.read(first["id"]) == first
    assert archive.read("latest") == second
    archive.listing()
    output = capsys.readouterr().out
    assert "当前环境与原记录有差异" in output and "复测自" in output


def test_changed_data_and_unknown_arguments_are_rejected(store, walk):
    first = archive.run("walk", walk)
    folder = store / first["id"]
    trace = folder / "trace.csv"
    trace.write_text(trace.read_text() + "changed\n")
    with pytest.raises(ValueError, match="原始数据"):
        archive.read(first["id"])
    first["parameters"]["path"] = "wrong"
    (folder / "manifest.json").write_text(json.dumps(first))
    with pytest.raises(ValueError, match="参数"):
        archive.read(first["id"])
    with pytest.raises(ValueError, match="完整编号"):
        archive.read("../" + first["id"])


def test_failed_attempt_leaves_no_half_record(store, monkeypatch, walk):
    def fail(*_):
        raise RuntimeError("模拟中断")

    monkeypatch.setattr(archive, "invoke", fail)
    with pytest.raises(RuntimeError, match="模拟中断"):
        archive.run("walk", walk)
    assert not list(store.iterdir())
    with pytest.raises(ValueError, match="尚无实验"):
        archive.read("latest")


def test_experiment_parameters(walk):
    for bad in ({"seconds": 0.0}, {"speed": float("nan")}, {"lateral": 0.31}, {"passive": True}):
        with pytest.raises(ValueError):
            archive.validate("walk", walk | bad)
    with pytest.raises(ValueError, match="物理后端"):
        archive.validate("compare", {"backend": "other", "speed": 0.5, "seconds": 6})
    archive.validate("study", {})
    archive.validate("compare", {"backend": "physx", "speed": 0.5, "seconds": 6})


def test_comparison_metrics_are_relative_to_the_same_world_frame(tmp_path):
    f = tmp_path / "trace.csv"
    f.write_text("time_s,mj_x,mj_y,mj_z,physx_x,physx_y,physx_z\n1,0.4,-0.2,0.78,0.1,0.2,0.79\n")
    values = archive.measure("compare", {"backend": "physx"}, f)
    assert values["xy_gap_m"] == pytest.approx(0.5)
