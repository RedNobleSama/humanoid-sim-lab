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
            sum([c.pelvis_ratio != 1, c.friction != 1, c.command_ticks != 0, c.action_ticks != 0])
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
    monkeypatch.setattr(replay, "from_stress", lambda key: (data, "复测"))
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
        stress, "load", lambda run: {"id": key, "cases": [stress.describe("act40", trial)]}
    )
    assert stress.sample("act40", "student") == (path, SEEDS[2])
    path.write_text("changed")
    with pytest.raises(ValueError, match="不符"):
        stress.sample("act40", "student")
