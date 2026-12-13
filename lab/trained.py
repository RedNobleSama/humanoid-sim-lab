"""本地训练结果的索引。网页只读取固定文件名的数值记录，永远不执行本地生成的 HTML。"""

import json
import re

from robots import get_robot

from . import archive

STORE = archive.ROOT / "runs/gaits"
ID = re.compile(r"\d{8}-\d{6}-[a-f0-9]{6}")
FILES = ("first.onnx", "student.onnx", "first.csv", "student.csv", "training.json", "walk.json")


def index():
    if STORE.is_symlink() or not STORE.is_dir():
        return []
    return sorted(
        (
            p.name
            for p in STORE.iterdir()
            if ID.fullmatch(p.name)
            and not p.is_symlink()
            and p.is_dir()
            and (p / "manifest.json").is_file()
        ),
        reverse=True,
    )


def folder(run_id):
    if run_id == "latest":
        recent = index()
        if not recent:
            raise ValueError("没有本地 29 轴训练记录，请执行 ./sim imitate")
        run_id = recent[0]
    if not ID.fullmatch(run_id) or run_id not in index():
        raise ValueError("找不到对应的 G1 训练编号")
    return STORE / run_id


def checked(directory, file):
    if file not in FILES:
        raise ValueError("不支持的训练文件")
    path = directory / file
    meta = directory / "manifest.json"
    if meta.is_symlink() or path.is_symlink():
        raise ValueError("训练记录含链接")
    info = json.loads(meta.read_text())
    if (
        not isinstance(info, dict)
        or not isinstance(info.get("sha256"), dict)
        or info.get("version") != 1
        or info["sha256"].get(file) != archive.digest(path)
    ):
        raise ValueError("训练记录校验失败，请核对本地原件")
    return path


def model(name="expert"):
    if name == "expert":
        return None
    directory = folder("latest" if name == "student" else name)
    return checked(directory, "student.onnx")


def attach(parser):
    parser.add_argument(
        "--policy",
        default="expert",
        help="expert 使用机型官方策略，student 使用最新本地学生策略，也可指定训练编号",
    )


def select(parser, args):
    try:
        if hasattr(args, "robot"):
            spec = get_robot(args.robot)
            spec.validate(getattr(args, "backend", "mujoco"), student=args.policy != "expert")
            spec.check_assets()
        path = model(args.policy)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if path:
        print(f"使用本地学生策略 {path.parent.name}，SHA-256 {archive.digest(path)[:12]}")
    return path


def document(training, walks, results):
    from isaac.measure import CASES, summarize

    # 核对每条曲线的长度与时间轴，包括预期会跌倒的第一轮。
    summaries = {
        key: summarize(CASES["walk"], walks[key]) for key in ("expert", "first", "student")
    }
    return {"training": training, "walks": walks, "scores": summaries, "results": results}


def page(data, offline=False):
    web = archive.ROOT / "web"
    html = (web / "training.html").read_text()
    if offline:
        for name in ("study", "training"):
            css = (web / (name + ".css")).read_text()
            html = html.replace(
                f'<link rel="stylesheet" href="/{name}.css" />', f"<style>{css}</style>"
            )
        body = (web / "training.js").read_text()
        html = html.replace('<script src="/training.js"></script>', f"<script>{body}</script>")
        html = html.replace('<a href="/">返回实验台</a>', "<span>离线报告</span>")
        html = html.replace('<div id="links">', '<div id="links" hidden>')
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace(
        "<", "\\u003c"
    )
    return html.replace("__TRAINING__", payload)


def latest_page():
    from isaac.regression import check

    if not index():
        return page(None)
    root = folder("latest")
    training = json.loads(checked(root, "training.json").read_text())
    walks = json.loads(checked(root, "walk.json").read_text())
    validation = root / "validation"
    if any(
        p.is_symlink()
        for p in (
            validation,
            *(validation / f for f in ("manifest.json", "trace.csv", "report.html")),
        )
    ):
        raise ValueError("训练记录含链接")
    return page(document(training, walks, check(validation)))
