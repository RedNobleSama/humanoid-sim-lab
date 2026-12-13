"""用真实的 50 Hz 位置记录生成一份本机可独立打开的交互报告。"""

import json
from pathlib import Path


def write_report(path, rows, speed, backend):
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
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        f.write(template.replace("__LAB_RECORDING__", data))
