"""使用真实 MuJoCo 脚底接触、延迟队列和跨种子的轨迹摘要检查扰动实验。"""

import csv
import io
import json

import numpy as np
import pytest

from lab import archive, geometry, replay, stress, stresspage, trace
from lab.disturbance import CONDITIONS, POLICIES, SEEDS, episode, prepare


def test_one_intervention_and_matched_initial_state():
    baseline = prepare("base")
    mass = prepare("mass20")
    changed = mass.model.body("pelvis").id
    delta = mass.model.body_mass - baseline.model.body_mass
    assert np.flatnonzero(delta).tolist() == [changed]
    assert delta[changed] == pytest.approx(3.813)
    np.testing.assert_allclose(
        mass.model.body_inertia[changed], 2 * baseline.model.body_inertia[changed]
    )
    for c in CONDITIONS.values():
        assert (
            sum(
                [
                    c.base_ratio != 1,
                    c.friction != 1,
                    c.command_ticks != 0,
                    c.action_ticks != 0,
                    c.observation_ticks != 0,
                ]
            )
            <= 1
        )
    raw, a = episode(baseline, "base", 11)
    slick, _ = episode(prepare("grip05"), "grip05", 11)
    assert raw["friction"] == 1 and slick["friction"] == 0.05
    assert raw["initial"] == slick["initial"]
    assert raw["passed"] and slick["fall_s"] is not None
    assert episode(baseline, "base", 11)[1] == a


def test_command_delay_and_position_delay_are_different():
    def rows(code):
        _, trace = episode(prepare(code), code, 37)
        return list(csv.DictReader(io.StringIO(trace.decode())))

    early = rows("cmd100")
    assert [float(r["cmd_vx"]) for r in early[:6]] == [0, 0, 0, 0, 0, 0.5]
    late = rows("act40")
    assert float(late[0]["cmd_vx"]) == 0.5
    target = [float(r["target_left_knee_joint"]) for r in late[:3]]
    assert target[:2] == [0.3, 0.3] and target[2] != 0.3


def test_replay_seeks_first_fall_using_same_rule_as_experiment(monkeypatch):
    result, raw = episode(prepare("act40"), "act40", 37)
    data = trace.parse(io.StringIO(raw.decode()), geometry.joint_names())
    monkeypatch.setattr(replay, "from_stress", lambda key, robot: (data, "复测"))
    record = replay.for_web("stress-act40-expert")
    assert record["index"] == record["fall"] and record["fall"] is not None
    assert record["frames"][record["fall"]]["t"] == result["fall_s"] == 2.86
    assert replay.for_web("walk")["fall"] is None


def test_paired_selection_and_local_trace_integrity(tmp_path, monkeypatch):
    monkeypatch.setattr(stress, "STORE", tmp_path)
    assert 'type="application/json">null</script>' in stresspage.latest_page()
    with pytest.raises(ValueError):
        stress.sample("../", "student")
    trial = {
        p: [
            {"seed": seed, "fall_s": None, "passed": True, "y": 0.1, "speed_error": 0.05}
            for seed in SEEDS
        ]
        for p in POLICIES
    }
    assert stress.select_seed(trial) == SEEDS[0]
    trial["student"][2].update(passed=False, fall_s=1.2)
    trial["expert"][1].update(passed=False, fall_s=2.1)
    assert stress.select_seed(trial) == SEEDS[2]
    assert stress.summarize(trial["student"])["passes"] == 7
    key = "20261213-171717-aaaaaa"
    folder = tmp_path / key
    folder.mkdir()
    path = folder / "act40-student.csv"
    path.write_text("fixed")
    trial["student"][2]["sha256"] = archive.digest(path)
    (folder / "manifest.json").write_text(json.dumps({"id": key}))
    monkeypatch.setattr(
        stress,
        "load",
        lambda run, robot: {
            "id": key,
            "config": {"act40": {}},
            "cases": [stress.describe("act40", trial)],
        },
    )
    assert stress.sample("act40", "student") == (path, SEEDS[2])
    path.write_text("changed")
    with pytest.raises(ValueError, match="不符"):
        stress.sample("act40", "student")


@pytest.mark.parametrize(("robot", "kg", "feet"), [("t1", 11.7016, 2), ("n1", 3.18, 4)])
def test_multi_robot_contact_mass_delays_and_frame_diagnostics(robot, kg, feet):
    from lab.disturbance import feet_ids, trace_score

    base = prepare("base", robot=robot)
    mass = prepare("mass20", robot=robot)
    model, spec = base.model, base.spec
    assert len(feet_ids(model, spec)) == feet
    idx = model.body(spec.base).id
    assert model.body_mass[idx] == pytest.approx(kg)
    assert np.flatnonzero(model.body_mass != mass.model.body_mass).tolist() == [idx]
    np.testing.assert_allclose(mass.model.body_inertia[idx], 2 * model.body_inertia[idx])
    results, frames = {}, {}
    for code in ("base", "grip05", "act40", "obs40", "cmd800"):
        r = base if code == "base" else prepare(code, robot=robot)
        result, raw = episode(r, code, 37)
        data = trace.parse(io.StringIO(raw.decode()), robot=robot)
        results[code], frames[code] = result, data.frames
        assert all(result[k] == v for k, v in trace_score(data).items())
        assert result["base_kg"] == pytest.approx(kg)
        assert len(data.frames) == 300 and data.robot == robot
        assert result["initial"] == results["base"]["initial"]
    assert results["grip05"]["friction"] == 0.05
    assert "基座高度" in results["grip05"]["failure_reason"]
    assert results["grip05"]["failure_s"] < results["grip05"]["fall_s"] < 6
    assert results["base"]["passed"] and results["base"]["failure_s"] is None
    if robot == "t1":
        assert results["cmd800"]["failure_s"] == 6 and results["cmd800"]["fall_s"] is None
        assert "终点" in results["cmd800"]["failure_reason"]
    # 目标延迟保持两帧默认姿态。观测延迟用第一帧输入预测三次动作。
    for tick in (0, 1):
        np.testing.assert_array_equal(frames["act40"][tick]["target"], base.policy.rest)
    first = frames["base"][0]["target"]
    np.testing.assert_array_equal(frames["act40"][2]["target"], first)
    for tick in (0, 1, 2):
        np.testing.assert_array_equal(frames["obs40"][tick]["target"], first)
    assert frames["obs40"][3]["target"] != first
    assert results["obs40"]["sha256"] != results["act40"]["sha256"]


def test_stress_robot_archive_and_verification(tmp_path, monkeypatch):
    monkeypatch.setattr(stress, "STORE", tmp_path)
    assert len(stress.configuration(1)) == 13 and "obs40" not in stress.configuration(1)
    assert stress.configuration(1)["mass15"]["label"] == "骨盆质量 ×1.5"
    assert len(stress.configuration(2)) == 16
    case = "grip05"
    row, csv_bytes = episode(prepare(case, robot="t1"), case, 11)
    key = "20261213-211200-abcdef"
    folder = tmp_path / "t1" / key
    folder.mkdir(parents=True)
    monkeypatch.setattr(stress, "SEEDS", (11,))
    monkeypatch.setattr(stress, "CONDITIONS", {case: CONDITIONS[case]})
    item = stress.describe(case, {p: [row] for p in POLICIES})
    table = folder / "trials.csv"
    table.write_bytes(stress.trial_csv([item]))
    manifest = {
        "id": key,
        "student": key,
        "version": 2,
        "robot": "t1",
        "cases": [item],
        "config": stress.configuration(2),
        "seeds": [11],
        "jitter_rad": stress.JITTER,
        "csv_sha256": archive.digest(table),
    }
    path = folder / "manifest.json"
    path.write_text(json.dumps(manifest))
    for actor in POLICIES:
        (folder / f"{case}-{actor}.csv").write_bytes(csv_bytes)
    assert stress.available("g1") == stress.available("n1") == []
    assert stress.available("t1") == [key]
    stress.verify("latest", "t1")
    record = replay.for_web("stress-grip05-student-" + key, "t1")
    assert record["failureReason"] == row["failure_reason"]
    assert record["robot"] == "t1" and record["failure"] < record["fall"] == record["index"]
    with pytest.raises(ValueError):
        replay.for_web("stress-grip05-student-" + key, "n1")
    with pytest.raises(ValueError):
        stress.sample(case, "student", "../" + key, "t1")
    html = stresspage.latest_page("t1")
    assert "加速进化 T1" in html and "1.90 至 2.80" in html and 'href="/training?robot=t1"' in html
    assert 'href="/' not in stresspage.page(manifest, offline=True)
    assert 'href="/training?robot=n1"' in stresspage.latest_page("n1")
    path.write_text(json.dumps(manifest | {"robot": "n1"}))
    with pytest.raises(ValueError, match="机型"):
        stress.load(key, "t1")
    path.write_text(json.dumps(manifest))
    (folder / f"{case}-student.csv").write_bytes(csv_bytes[:-10])
    with pytest.raises(ValueError, match="回放文件"):
        stress.verify("latest", "t1")
    row["failure_s"] = 3.0
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="CSV"):
        stress.load(key, "t1")
