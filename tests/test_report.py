"""The comparison report can be generated and inspected without loading Isaac Lab."""

import json
from pathlib import Path

import pytest

from isaac.report import write_report


def test_report_retains_all_measurements(tmp_path: Path):
    path = tmp_path / "result" / "comparison.html"
    rows = [[0.02, 0, 0, 0.791, 0, 0, 0.791], [0.04, 0.002, -0.001, 0.79, 0.001, 0.001, 0.79]]
    write_report(path, rows, 0.5, "physx")
    html = path.read_text()
    assert "__LAB_RECORDING__" not in html
    assert "<script src=" not in html
    body = html.split('type="application/json">', 1)[1].split("</script>", 1)[0]
    assert json.loads(body) == {"backend": "PhysX", "speed": 0.5, "rows": rows}
    with pytest.raises(FileExistsError):
        write_report(path, rows, 0.5, "newton")


def test_invalid_measurements_never_create_a_broken_report(tmp_path: Path):
    path = tmp_path / "bad.html"
    with pytest.raises(ValueError):
        write_report(path, [[0.02, float("nan"), 0, 0, 0, 0, 0]], 0.5, "newton")
    assert not path.exists()
