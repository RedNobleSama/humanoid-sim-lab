"""用真实的 50 Hz 位置记录生成一份本机可独立打开的交互报告。"""

import json
from pathlib import Path

from robots import DEFAULT, get_robot


def write_report(path, rows, speed, backend, *, robot=DEFAULT):
    spec = get_robot(robot)
    spec.validate(backend)
    label = {"physx": "PhysX", "newton": "Newton / MJWarp"}[backend]
    data = json.dumps(
        {
            "backend": label,
            "speed": speed,
            "rows": rows,
        },
        allow_nan=False,
        separators=(",", ":"),
    )
    template = Path(__file__).with_name("report.html").read_text(encoding="utf-8")
    template = template.replace("__MODEL__", spec.label).replace("__AXES__", str(spec.axes))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        f.write(template.replace("__LAB_RECORDING__", data))
