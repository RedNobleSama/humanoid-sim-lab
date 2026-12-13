"""本地训练结果的索引。网页只读取固定文件名的数值记录，永远不执行本地生成的 HTML。"""

import json
import re

from robots import DEFAULT, get_robot

from . import archive

STORE = archive.ROOT / "runs/gaits"
ID = re.compile(r"\d{8}-\d{6}-[a-f0-9]{6}")
FILES = ("first.onnx", "student.onnx", "first.csv", "student.csv", "training.json", "walk.json")


def store_for(robot=DEFAULT):
    spec = get_robot(robot)
    spec.validate(student=True)
    return STORE if robot == DEFAULT else STORE / robot


def index(robot=DEFAULT):
    root = store_for(robot)
    if STORE.is_symlink() or root.is_symlink() or not root.is_dir():
        return []
    return sorted(
        (
            p.name
            for p in root.iterdir()
            if ID.fullmatch(p.name)
            and not p.is_symlink()
            and p.is_dir()
            and (p / "manifest.json").is_file()
        ),
        reverse=True,
    )


def folder(run_id, robot=DEFAULT):
    spec = get_robot(robot)
    if run_id == "latest":
        recent = index(robot)
        if not recent:
            raise ValueError(
                f"没有本地 {spec.label} 训练记录，请执行 ./sim imitate --robot {robot}"
            )
        run_id = recent[0]
    if not ID.fullmatch(run_id) or run_id not in index(robot):
        raise ValueError(f"找不到对应的 {spec.label} 训练编号")
    return store_for(robot) / run_id


def checked(directory, file, robot=DEFAULT):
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
        or not (
            (info.get("version") == 1 and robot == DEFAULT)
            or (
                info.get("version") == 2
                and info.get("robot") == robot
                and info.get("id") == directory.name
            )
        )
        or not path.is_file()
        or info["sha256"].get(file) != archive.digest(path)
    ):
        raise ValueError("训练记录校验失败，请核对本地原件")
    return path


def model(name="expert", robot=DEFAULT):
    if name == "expert":
        return None
    directory = folder("latest" if name == "student" else name, robot)
    return checked(directory, "student.onnx", robot)


def attach(parser):
    parser.add_argument(
        "--policy",
        default="expert",
        help="expert 使用机型官方策略，student 使用最新本地学生策略，也可指定训练编号",
    )


def select(parser, args, *, backends=None):
    try:
        if hasattr(args, "robot"):
            spec = get_robot(args.robot)
            for backend in backends or (getattr(args, "backend", "mujoco"),):
                spec.validate(backend, student=args.policy != "expert")
            spec.check_assets()
        path = model(args.policy, getattr(args, "robot", DEFAULT))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if path:
        print(f"使用本地学生策略 {path.parent.name}，SHA-256 {archive.digest(path)[:12]}")
    return path


def document(training, walks, results):
    from isaac.measure import protocol, summarize

    robot = training.get("robot", DEFAULT)
    spec = get_robot(robot)
    cases, _ = protocol(robot)

    # 核对每条曲线的长度与时间轴，包括预期会跌倒的第一轮。
    summaries = {
        key: summarize(cases["walk"], walks[key], robot=robot)
        for key in ("expert", "first", "student")
    }
    return {
        "robot": robot,
        "label": spec.label,
        "axes": spec.axes,
        "training": training,
        "walks": walks,
        "scores": summaries,
        "results": results,
    }


def page(data, offline=False, *, robot=DEFAULT):
    web = archive.ROOT / "web"
    spec = get_robot(data.get("robot", robot) if data else robot)
    html = (
        (web / "training.html")
        .read_text()
        .replace("__BRAND__", spec.label)
        .replace("__KEY__", spec.key)
        .replace("__INPUTS__", str(spec.observations))
        .replace("__ACTIONS__", str(spec.actions))
    )
    if offline:
        html = html.replace('<a href="/stress">扰动实验</a>', "")
        for name in ("study", "training"):
            css = (web / (name + ".css")).read_text()
            html = html.replace(
                f'<link rel="stylesheet" href="/{name}.css" />', f"<style>{css}</style>"
            )
        body = (web / "training.js").read_text()
        html = html.replace('<script src="/training.js"></script>', f"<script>{body}</script>")
        html = html.replace('<a href="/">返回实验台</a>', "<span>离线报告</span>")
        html = html.replace('<div id="links">', '<div id="links" hidden>')
    else:
        html = html.replace('href="/"', f'href="/?robot={spec.key}"')
        html = html.replace('href="/stress"', f'href="/stress?robot={spec.key}"')
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace(
        "<", "\\u003c"
    )
    return html.replace("__TRAINING__", payload)


def latest_page(robot=DEFAULT):
    from isaac.regression import check

    if not index(robot):
        return page(None, robot=robot)
    root = folder("latest", robot)
    training = json.loads(checked(root, "training.json", robot).read_text())
    walks = json.loads(checked(root, "walk.json", robot).read_text())
    validation = root / "validation"
    if any(
        p.is_symlink()
        for p in (
            validation,
            *(validation / f for f in ("manifest.json", "trace.csv", "report.html")),
        )
    ):
        raise ValueError("训练记录含链接")
    if training.get("robot", DEFAULT) != robot or training.get("id") != root.name:
        raise ValueError("训练记录与指定机型或编号不匹配")
    return page(document(training, walks, check(validation, robot)))
