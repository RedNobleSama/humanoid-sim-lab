"""把成对的扰动数据填入本地或离线页面。"""

import json

from isaac.measure import protocol
from robots import DEFAULT, get_robot

from . import archive


def latest_page(robot=DEFAULT):
    from . import stress

    return page(stress.load(robot=robot) if stress.available(robot) else None, robot=robot)


def page(data, offline=False, *, robot=DEFAULT):
    spec = get_robot(data.get("robot", DEFAULT) if data else robot)
    walk_cases, band = protocol(spec.key)
    walk = walk_cases["walk"]
    criterion = (
        f"6 秒时世界 X 在 {walk.x[0]:.2f} 至 {walk.x[1]:.2f} m，"
        f"Y 在 ±{walk.y[1]:.2f} m，航向在 ±{walk.yaw[1]:g}°。"
        f"全程基座高度在 {band[0]:.2f} 至 {band[1]:.2f} m 且无跌倒。"
        f"基座低于 {spec.fall_height:.2f} m 或向上轴倾斜超过 60° 即记为跌倒。"
    )
    web = archive.ROOT / "web"
    html = (
        (web / "stress.html")
        .read_text()
        .replace("__BRAND__", spec.label)
        .replace("__KEY__", spec.key)
        .replace("__CRITERION__", criterion)
    )
    if offline:
        for name in ("study", "stress"):
            style = (web / f"{name}.css").read_text()
            html = html.replace(
                f'<link rel="stylesheet" href="/{name}.css" />', f"<style>{style}</style>"
            )
        script = (web / "stress.js").read_text()
        html = html.replace('<script src="/stress.js"></script>', f"<script>{script}</script>")
        html = html.replace('<a href="/training">步态训练</a>', "<span>离线报告</span>")
        html = html.replace('<div id="links">', '<div id="links" hidden>')
    else:
        html = html.replace('href="/training"', f'href="/training?robot={spec.key}"')
    value = None
    if data:
        value = {k: data[k] for k in ("cases", "id", "student", "seeds")}
        value.update(robot=spec.key, label=spec.label, base=spec.base)
    return html.replace(
        "__STRESS__",
        json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace(
            "<", "\\u003c"
        ),
    )
