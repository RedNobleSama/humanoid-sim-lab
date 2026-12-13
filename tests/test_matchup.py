"""跨品牌实验使用真实物理和策略。独立的机型检查不依赖另一份资产。"""

import csv
import json
from dataclasses import replace

import pytest

from isaac.report import write_report
from lab import matchup, replay, trained
from lab.robot import Robot
from lab.web import Session
from robots import G1, N1, T1
from scripts.assets import resources


def test_assets_are_pinned_and_only_share_the_download_mechanism(tmp_path):
    for spec, count in [(G1, 42), (T1, 29), (N1, 33)]:
        manifest = json.loads(spec.manifest.read_text())
        items = list(resources(False, spec.key))
        assert len(items) == len(manifest["files"]) == count
        for path, sha, url in items:
            assert path.resolve().is_relative_to(spec.assets)
            assert len(sha) == 64
            assert any(
                "/" + rev + "/" in url and len(rev) == 40 for rev in manifest["revisions"].values()
            )
        assert spec.ready() and not replace(spec, asset_dir=str(tmp_path)).ready()
        with pytest.raises(ValueError, match="setup --robot " + spec.key):
            replace(spec, asset_dir=str(tmp_path)).check_assets()


def test_pair_has_separate_controls_and_recordings(tmp_path, monkeypatch):
    a, b = [Session(Robot(robot=key)) for key in matchup.PAIR]
    a.command({"op": "trial"})
    b.command({"op": "drop"})
    for _ in range(50):
        a.advance()
        b.advance()
    assert b.robot.fallen and not a.robot.fallen
    before = a.values()
    b.command({"op": "reset"})
    b.advance()
    assert before == a.values() and b.robot.ticks == 1
    assert len(a.trace) == 51 and len(b.trace) == 2
    monkeypatch.setattr(trained, "STORE", tmp_path)
    with pytest.raises(ValueError, match="N1 训练记录"):
        replay.for_web("student", "n1")


def test_matchup_matches_time_axes_and_identity(tmp_path):
    runs = matchup.collect()
    assert [run["speed"] for run in runs] == [0.3, 0.5, 0.8]
    for run in runs:
        left, right = run["records"]
        assert [left["robot"], right["robot"]] == ["g1", "t1"]
        assert [left["joint"], right["joint"]] == [3, 14]
        assert left["fall"] is None and right["fall"] is None
        assert len(left["frames"]) == len(right["frames"]) == 300
        assert all(a["t"] == b["t"] for a, b in zip(left["frames"], right["frames"], strict=True))
        assert all(max(frame["feet"]) >= 0 for r in (left, right) for frame in r["frames"])
    assert runs[0]["records"][1]["frames"][-1]["x"] < 0.2
    assert runs[2]["records"][1]["frames"][-1]["x"] > 4.0
    html = matchup.page(runs, offline=True)
    assert (
        "<script src=" not in html and 'rel="stylesheet"' not in html and "__MATCHUP__" not in html
    )
    assert "加速进化 T1" in html and "宇树 G1" in html
    path = tmp_path / "pair.csv"
    matchup.save_csv(path, runs)
    with path.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1800
    assert rows[0]["robot"] == "g1" and rows[300]["robot"] == "t1"
    assert rows[600]["time_s"] == "0.02"
    assert float(rows[-1]["target_x_m"]) == pytest.approx(4.8)
    assert not any(int(row["fell_by_now"]) for row in rows)
    with pytest.raises(FileExistsError):
        matchup.save_csv(path, runs)


def test_bad_pairs_are_rejected_before_simulation():
    for speed in (-0.6, float("nan"), 1.1):
        with pytest.raises(ValueError, match="共同速度"):
            matchup.collect([speed])
    with pytest.raises(ValueError, match="两个不同"):
        matchup.collect(pair=("t1", "t1"))


def test_t1_report_never_identifies_as_g1(tmp_path):
    path = tmp_path / "t1.html"
    write_report(path, [[0.02, 0, 0, 0.68, 0, 0, 0.68]], 0.5, "newton", robot="t1")
    html = path.read_text()
    assert "加速进化 T1" in html and "23 轴" in html
    assert not any(text in html for text in ("G1", "29 轴", "ONNX", "__MODEL__"))


@pytest.mark.parametrize("pair", [("g1", "n1"), ("t1", "n1"), ("n1", "t1")])
def test_pairs_of_three_machines(pair):
    runs = matchup.collect([0.5], pair)
    records = runs[0]["records"]
    assert [r["robot"] for r in records] == list(pair)
    for r in records:
        assert r["fall"] is None and r["frames"][-1]["t"] == 6
        assert r["frames"][-1]["x"] == pytest.approx(
            {"g1": 2.761, "t1": 2.316, "n1": 2.933}[r["robot"]], abs=0.01
        )
    assert matchup.choose_pair(["g1", "t1", "n1"], "t1", *pair) == pair


def test_pair_choice_respects_which_assets_are_installed():
    assert matchup.choose_pair(["t1", "n1"], "n1") == ("t1", "n1")
    assert matchup.choose_pair(["g1", "t1", "n1"], "n1") == ("g1", "n1")
    with pytest.raises(ValueError):
        matchup.choose_pair(["n1"], "n1")
    for pair in [("g1", "n1"), ("t1", None), ("t1", "t1")]:
        with pytest.raises(ValueError):
            matchup.choose_pair(["t1", "n1"], "n1", *pair)
