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
    monkeypatch.setattr(regression.archive, "versions", lambda *args: {"source_sha256": {}})

    def fail(*_, **kwargs):
        raise RuntimeError("模拟异常")

    monkeypatch.setattr(regression.subprocess, "run", fail)
    with pytest.raises(RuntimeError):
        regression.run("physx", tmp_path / "abort")
    assert list(tmp_path.iterdir()) == []


def test_t1_uses_its_own_protocol_and_diagnostic_frames(tmp_path, monkeypatch):
    from isaac.measure import T1_CASES

    monkeypatch.setattr(regression, "STORE", tmp_path)
    assert T1_CASES["strafe"].lateral == 0.45
    samples = {k: synthetic(c) for k, c in T1_CASES.items()}
    for rows in samples.values():
        for r in rows:
            r[3] = r[8] = 0.68
    assert all(r["passed"] for r in regression.scores({"physx": samples}, "t1"))
    with pytest.raises(ValueError):
        regression.scores({"physx": samples}, "g1")
    samples["strafe"][8][8] = 0.46
    samples["strafe"][20][3] = 0.40
    samples["turn"][-1][2] = 0
    folder = tmp_path / "t1" / "20261213-114422-physx-abcdef"
    folder.mkdir(parents=True)
    results = regression.save(folder, {"physx": samples}, {}, "t1")
    assert results == regression.check(folder, "t1")
    assert results[2]["failure"] == 8 and results[2]["fall"] == 20
    assert results[2]["metrics"][1]["fall_s"] is None
    assert results[3]["failure"] == 299
    assert results[2]["csv_start"] == 602
    html = regression.latest_page("t1")
    assert "加速进化 T1" in html and "G1" not in html and "0.41 m" in html
    assert '"csv_start":602' in html
    assert "没有本地回归" in regression.latest_page()
    with pytest.raises(ValueError, match="机型"):
        regression.check(folder, "g1")
    path = folder / "trace.csv"
    path.write_text(path.read_text().replace("t1,physx,walk", "g1,physx,walk", 1))
    with pytest.raises(ValueError, match="机型"):
        regression.load_trace(path)


def test_existing_g1_archives_remain_readable(tmp_path):
    import csv

    trials = {"newton": {k: synthetic(c) for k, c in CASES.items()}}
    trace = tmp_path / "trace.csv"
    with trace.open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(regression.HEADER)
        for key, rows in trials["newton"].items():
            writer.writerows(["newton", key, *row] for row in rows)
    html = tmp_path / "report.html"
    html.write_text("G1")
    results = regression.scores(trials)
    assert all("lateral" not in item["case"] for item in results)
    meta = {
        "schema": 1,
        "created": "2026",
        "environment": {},
        "seconds": 6,
        "results": results,
        "csv_sha256": regression.archive.digest(trace),
        "html_sha256": regression.archive.digest(html),
    }
    (tmp_path / "manifest.json").write_text(json.dumps(meta))
    assert regression.validated(tmp_path)["robot"] == "g1"
    with pytest.raises(ValueError):
        regression.validated(tmp_path, "t1")


def test_same_axis_count_is_not_the_same_baseline():
    from isaac.measure import N1_CASES, T1_CASES, protocol

    assert protocol("n1")[0]["strafe"].lateral == 0.30
    assert protocol("t1")[0]["strafe"].lateral == 0.45
    rows = synthetic(N1_CASES["strafe"])
    for row in rows:
        row[3] = row[8] = 0.68
    assert summarize(N1_CASES["strafe"], rows, robot="n1")["passed"]
    assert not summarize(T1_CASES["strafe"], rows, robot="t1")["passed"]
    with pytest.raises(ValueError, match="机型"):
        summarize(N1_CASES["strafe"], rows, robot="t1")
