"""独立后端的记录与回放，基础测试不需加载 Isaac Lab 或 Docker。"""

import csv
import io
import json
import sys
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from lab import backends, geometry, replay, trace


@pytest.mark.parametrize("backend", ["physx", "newton"])
def test_backend_compiles_first_step_before_caller_starts_timing(monkeypatch, backend):
    # 使用实际 G1 步态循环作为替身，验证在把驱动交给 ROS 或网页前已经读过一帧并复位。
    calls = []

    @contextmanager
    def open_drive(robot, name):
        assert name == backend
        sample = robot.state

        def read():
            calls.append(robot.ticks)
            return sample()

        monkeypatch.setattr(robot, "state", read)
        yield robot

    monkeypatch.setitem(sys.modules, "isaac.drive", SimpleNamespace(open_drive=open_drive))
    with backends.simulation(backend) as drive:
        assert calls == [1]
        assert drive.ticks == 0 and drive.state()["time"] == 0
        assert drive.policy.observation is None and not any(drive.policy.action)
        drive.step((0.5, 0, 0))
        assert drive.state()["time"] == 0.02


def samples(backend="physx"):
    names = geometry.joint_names()
    header = trace.columns(names, version=trace.LAB_VERSION)
    rows = [header]
    with backends.simulation("mujoco") as robot:
        for _ in range(2):
            robot.step((0.5, 0, 0))
            rows.append(trace.lab_sample(robot.state(), backend, robot.policy.target))
    return rows


def parsed(rows):
    stream = io.StringIO()
    csv.writer(stream).writerows(rows)
    stream.seek(0)
    return trace.parse(stream, geometry.joint_names())


@pytest.mark.parametrize("backend", ["physx", "newton"])
def test_independent_trace_records_control_without_imaginary_foot_sensors(backend):
    rows = samples(backend)
    assert len(rows[0]) == 104 and not any("foot_n" in k for k in rows[0])
    data = parsed(rows)
    assert data.version == 3
    frame = data.frames[-1]
    assert frame["feet"] is None and frame["backend"] == backend
    for name in ("q", "target", "effort"):
        assert len(frame[name]) == 29
    assert any(abs(v) > 0.1 for v in frame["effort"])
    assert frame["target"][3] == rows[-1][rows[0].index("target_left_knee_joint")]
    assert frame["effort"][3] == rows[-1][rows[0].index("effort_left_knee_joint")]
    payload = replay.payload(data, "ROS 2", at=0.02)
    assert payload["poses"] and payload["index"] == 0
    html = replay.page(payload)
    assert json.loads(html.split('id="record">')[1].split("</script>")[0]) == payload


@pytest.mark.parametrize(
    "field, value, reason",
    [
        ("backend", "newton", "混用"),
        ("backend", "mujoco", "后端"),
        ("active", 0, "电机"),
        ("trace_version", 2, "版本"),
        ("effort_left_knee_joint", "nan", "有限"),
    ],
)
def test_independent_trace_reports_invalid_frame(field, value, reason):
    rows = samples()
    rows[-1][rows[0].index(field)] = value
    with pytest.raises(ValueError, match="第 3 行.*" + reason):
        parsed(rows)


def test_missing_joint_is_not_accepted_as_a_different_format():
    rows = samples()
    rows[-1].pop()
    with pytest.raises(ValueError, match="列数"):
        parsed(rows)
