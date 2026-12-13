"""复测图表与导出共用的数据，始终使用真实 G1 和部署策略。"""

import csv
import json
import re

import numpy as np
import pytest

from lab import study
from lab.robot import Robot


@pytest.fixture(scope="module")
def data():
    return study.collect()


def test_distance_uses_signed_world_displacement():
    parts = study.distance_parts(0.5, 10, 10.2, 13.1)
    assert parts["early"] == pytest.approx(0.3)
    assert parts["late"] == pytest.approx(-0.4)
    assert parts["total"] == pytest.approx(-0.1)
    assert parts["mean_late"] == pytest.approx(0.58)


def test_gait_sweep_retains_the_initial_frame_and_first_second(data):
    runs = {run["speed"]: run for run in data["walks"]}
    assert list(runs) == list(study.SPEEDS)
    for speed, run in runs.items():
        assert len(run["time"]) == 301
        assert (run["time"][0], run["time"][50], run["time"][-1]) == (0.0, 1.0, 6.0)
        assert run["x"][0] == 0
        assert run["parts"]["total"] == pytest.approx(speed * 6 - run["x"][-1])
    half = runs[0.5]["parts"]
    assert 0.1 < half["early"] < 0.18
    assert 0.04 < half["late"] < 0.16
    assert 2.6 < half["distance"] < 2.95
    assert runs[0.2]["x"][-1] < runs[0.25]["x"][-1]


def test_stand_comparisons_and_controller_isolation(data):
    base, reduced, weak, passive = data["stands"]
    assert len(base["z"]) == 151
    assert base["fell_at"] is None and reduced["fell_at"] is None
    assert weak["fell_at"] is not None and 1.0 < weak["fell_at"] <= 3.0
    assert 0 < passive["fell_at"] < 0.6
    assert passive["z"][50] < 0.20
    assert np.allclose(passive["torque"], 0.0)
    robot = Robot()
    original = robot.policy.kp.copy()
    study.observe(robot, gain=0.5, seconds=1)
    assert np.array_equal(robot.policy.kp, original)
    repeated = study.observe(robot, seconds=3)
    np.testing.assert_allclose(repeated["z"], base["z"], atol=1e-6)


def test_offline_analysis_and_csv(data, tmp_path):
    html = study.page(data, offline=True)
    assert '<link rel="stylesheet"' not in html
    assert "<script src=" not in html and 'href="/"' not in html
    raw = re.search(r'<script id="data" type="application/json">(.*?)</script>', html, re.DOTALL)
    assert json.loads(raw.group(1)) == data
    out = tmp_path / "study.csv"
    study.export_csv(out, data)
    with out.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 6 * 301 + 4 * 151
    assert rows[-1]["active"] == "0" and rows[-1]["kp_ratio"] == ""
    assert float(rows[-1]["height_m"]) == data["stands"][-1]["z"][-1]
    with pytest.raises(FileExistsError):
        study.export_csv(out, data)
