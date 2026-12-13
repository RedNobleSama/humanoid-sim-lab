"""把成对的扰动数据填入本地或离线页面。"""

import json

from . import archive


def latest_page():
    from . import stress

    return page(stress.load() if stress.available() else None)


def page(data, offline=False):
    web = archive.ROOT / "web"
    html = (web / "stress.html").read_text()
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
    value = {k: data[k] for k in ("cases", "id", "student", "seeds")} if data else None
    return html.replace(
        "__STRESS__",
        json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace(
            "<", "\\u003c"
        ),
    )
