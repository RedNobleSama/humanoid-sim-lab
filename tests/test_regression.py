"""固定跨仿真验收规则和离线归档。这里使用人工边界值验证判定逻辑。"""

import json
import math

import pytest

from isaac import regression
from isaac.measure import CASES, TICKS, angle_gap, pose, summarize


def synthetic(case):
    sample = [sum(case.x) / 2, sum(case.y) / 2, 0.79, sum(case.yaw) / 2, 1.0]
    return [[(i + 1) / 50, *sample, *sample] for i in range(TICKS)]


def test_quaternion_order_and_wrapped_heading():
    h = math.sqrt(0.5)
    assert pose([0.1, 0.2, 0.79], [0, 0, h, h]) == pytest.approx([0.1, 0.2, 0.79, 90, 1])
    assert pose([0.1, 0.2, 0.79], [h, 0, 0, h])[-1] == pytest.approx(0)
    assert angle_gap(179, -179) == 2 and angle_gap(-179, 179) == 2
    with pytest.raises(ValueError):
        pose((0.0, 0.0, 0.79), [0, 0, 0, 0])


def test_short_fall_is_not_masked_by_final_pose():
    c = CASES["turn"]
    rows = synthetic(c)
    assert summarize(c, rows)["passed"]
    rows[10][5] = 0.4
    rows[99][8] = 0.45
    rows[111][8] = 0.42
    report = summarize(c, rows)
    assert not report["passed"]
    a, b = report["metrics"]
    assert a["fall_s"] == 0.22 and b["fall_s"] == 2 and b["min_z"] == 0.42
    assert b["z"] == 0.79


def test_large_pair_gap_fails_even_if_each_endpoint_is_in_range():
    c = CASES["walk"]
    rows = synthetic(c)
    rows[-1][2] = -0.35
    rows[-1][7] = 0.35
    rows[-1][4] = 12
    rows[-1][9] = -12
    result = summarize(c, rows)
    assert not result["passed"]
    assert len(result["errors"]) == 2
    assert result["gap_m"] == pytest.approx(0.7)
    assert result["gap_deg"] == pytest.approx(24)


def test_every_case_and_frame_required():
    with pytest.raises(ValueError, match="缺少"):
        regression.scores({"newton": {"stand": []}})
    rows = synthetic(CASES["slow"])
    for bad in [rows[:-1], rows[::-1], rows[:10] + rows[9:-1]]:
        with pytest.raises(ValueError, match="300 帧"):
            summarize(CASES["slow"], bad)
    rows[44][5] = math.inf
    with pytest.raises(ValueError):
        summarize(CASES["slow"], rows)


def test_archive_is_self_contained_and_recomputed(tmp_path, monkeypatch):
    monkeypatch.setattr(regression, "STORE", tmp_path)
    assert 'id="data" type="application/json">null' in regression.latest_page()
    folder = tmp_path / "20261213-114422-physx-abcdef"
    folder.mkdir()
    trials = {"physx": {k: synthetic(c) for k, c in CASES.items()}}
    results = regression.save(folder, trials, {"commit": "12345678", "dirty": True})
    assert results == regression.check(folder)
    assert regression.summary(results)
    assert regression.load_trace(folder / "trace.csv") == trials
    html = (folder / "report.html").read_text()
    assert "1234567*" in html and "__SUITE__" not in html
    assert "<script src=" not in html and '<link rel="stylesheet"' not in html
    assert '<script src="/regression.js">' in regression.latest_page()
    with pytest.raises(FileExistsError):
        regression.run("physx", folder)
    meta = folder / "manifest.json"
    record = json.loads(meta.read_text())
    record["results"][0]["passed"] = False
    meta.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="重算"):
        regression.check(folder)
    (folder / "trace.csv").write_text("unverified")
    with pytest.raises(ValueError, match="不匹配"):
        regression.check(folder)


def test_aborted_worker_never_publishes_incomplete_archive(tmp_path, monkeypatch):
    monkeypatch.setattr(regression.archive, "versions", lambda _: {"source_sha256": {}})

    def fail(*_, **kwargs):
        raise RuntimeError("模拟异常")

    monkeypatch.setattr(regression.subprocess, "run", fail)
    with pytest.raises(RuntimeError):
        regression.run("physx", tmp_path / "abort")
    assert list(tmp_path.iterdir()) == []
