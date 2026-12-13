"""运行固定的跨仿真回归协议，保留逐帧测量、判定理由和可离线阅读的报告。"""

import argparse
import csv
import json
import re
import secrets
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from lab import archive, trained
from robots import DEFAULT, add_robot, get_robot

from .measure import PROTOCOLS, SECONDS, TICKS, protocol, summarize

BACKENDS = ("physx", "newton")
HEADER = ["backend", "case", "time_s"] + [
    f"{engine}_{field}"
    for engine in ("mj", "lab")
    for field in ("x_m", "y_m", "z_m", "yaw_deg", "up")
]
TEMPLATE = Path(__file__).with_name("regression.html")
WEB = archive.ROOT / "web"
STORE = archive.ROOT / "runs/regressions"
ID = re.compile(r"\d{8}-\d{6}-(?:physx|newton|both)-[a-f0-9]{6}")


def scores(trials, robot=DEFAULT):
    expected, _ = protocol(robot)
    if not trials or not set(trials) <= set(BACKENDS):
        raise ValueError("需要至少一个有效的 Isaac Lab 后端")
    results = []
    for engine, cases in trials.items():
        if set(cases) != set(expected):
            raise ValueError(f"{engine} 缺少或多出测试用例")
        for key, case in expected.items():
            rows = cases[key]
            results.append({"backend": engine, "key": key, **summarize(case, rows, robot=robot)})
    return results


def load_trace(path, robot=None, *, schema=None):
    trials = {}
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.reader(stream, strict=True)
        fields = next(reader, None)
        if fields not in (HEADER, ["robot", *HEADER]):
            raise ValueError("无效的回归 CSV 表头")
        legacy = fields == HEADER
        if schema is not None and schema != (1 if legacy else 2):
            raise ValueError("CSV 版本与清单不一致")
        if legacy and robot not in (None, DEFAULT):
            raise ValueError("旧版回归只支持 G1")
        for row in reader:
            if len(row) != len(fields):
                raise ValueError(f"第 {reader.line_num} 行列数不匹配")
            if not legacy:
                machine, *row = row
                if robot is None:
                    robot = get_robot(machine).key
                if robot != machine:
                    raise ValueError(f"第 {reader.line_num} 行机型不匹配")
            engine, key, *values = row
            group = trials.setdefault(engine, {}).setdefault(key, [])
            if len(group) != (reader.line_num - 2) % TICKS:
                raise ValueError("回归记录必须按后端、用例和连续采样顺序保存")
            group.append(list(map(float, values)))
    if trials:
        cases, _ = protocol(robot or DEFAULT)
        if any(tuple(group) != tuple(cases) for group in trials.values()):
            raise ValueError("测试用例的顺序不符合该机型的协议")
    return trials


def dump(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace(
        "<", "\\u003c"
    )


def page(view, offline=False, *, robot=DEFAULT):
    spec = get_robot(view["robot"] if view else robot)
    html = (
        TEMPLATE.read_text()
        .replace("__BRAND__", spec.label)
        .replace("__KEY__", spec.key)
        .replace("__AXES__", str(spec.axes))
        .replace("__THRESHOLD__", f"{spec.fall_height:g}")
    )
    if offline:
        for name in ("study", "regression"):
            css = (WEB / f"{name}.css").read_text()
            html = html.replace(
                f'<link rel="stylesheet" href="/{name}.css" />', f"<style>{css}</style>"
            )
        script = (WEB / "regression.js").read_text()
        html = html.replace('<script src="/regression.js"></script>', f"<script>{script}</script>")
        html = html.replace('<a href="/">返回实验台</a>', "<span>离线报告</span>")
    else:
        html = html.replace('href="/"', f'href="/?robot={spec.key}"')
    return html.replace("__SUITE__", dump(view))


def diagnostic(result, rows):
    """区分整段高度异常、首次跌倒和只在终点判定的误差。下标从 0 开始。"""
    lo, hi = result["height"]
    first = next(
        (
            i
            for i, r in enumerate(rows)
            if any(not lo <= r[z] <= hi or r[z + 2] < 0.5 for z in (3, 8))
        ),
        None,
    )
    if first is None and not result["passed"]:
        first = len(rows) - 1
    times = [metric["fall_s"] for metric in result["metrics"] if metric["fall_s"] is not None]
    return {"failure": first, "fall": round(min(times) * 50) - 1 if times else None}


def document(results, trials, created, env, robot=DEFAULT):
    spec = get_robot(robot)
    revision = (env.get("commit") or "unknown")[:7] + ("*" if env.get("dirty") else "")
    return {
        "results": [
            {
                **result,
                "csv_start": 2 + i * TICKS,
                **diagnostic(result, trials[result["backend"]][result["key"]]),
            }
            for i, result in enumerate(results)
        ],
        "trials": trials,
        "seconds": SECONDS,
        "created": created,
        "revision": revision,
        "policy": env.get("policy", spec.label + " 官方策略"),
        "robot": spec.key,
        "label": spec.label,
        "axes": spec.axes,
        "threshold": spec.fall_height,
    }


def store_for(robot):
    if robot not in PROTOCOLS:
        raise ValueError(f"{get_robot(robot).label} 暂无跨仿真回归协议")
    # G1 保留原目录，避免旧归档在升级后消失。
    return STORE if robot == DEFAULT else STORE / robot


def latest_page(robot=DEFAULT):
    root = store_for(robot)
    # 使用程序自带的模板和复核后的数字，绝不托管 runs 下的任意 HTML。
    if STORE.is_symlink() or root.is_symlink() or not root.is_dir():
        return page(None, robot=robot)
    options = [
        p for p in root.iterdir() if ID.fullmatch(p.name) and not p.is_symlink() and p.is_dir()
    ]
    if not options:
        return page(None, robot=robot)
    latest = max(options, key=lambda p: p.stat().st_mtime_ns)
    if any((latest / f).is_symlink() for f in ("manifest.json", "trace.csv", "report.html")):
        raise ValueError("归档链接无效")
    return page(validated(latest, robot))


def save(folder, trials, env, robot=DEFAULT):
    results = scores(trials, robot)
    trace = folder / "trace.csv"
    with trace.open("x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["robot", *HEADER])
        for item in results:
            engine, key = item["backend"], item["key"]
            writer.writerows([robot, engine, key, *r] for r in trials[engine][key])
    created = datetime.now().astimezone().isoformat(timespec="seconds")
    view = document(results, trials, created, env, robot)
    html = page(view, offline=True)
    with (folder / "report.html").open("x", encoding="utf8") as f:
        f.write(html)
    manifest = {
        "schema": 2,
        "robot": robot,
        "fall_height": get_robot(robot).fall_height,
        "created": created,
        "environment": env,
        "seconds": SECONDS,
        "results": results,
        "csv_sha256": archive.digest(trace),
        "html_sha256": archive.digest(folder / "report.html"),
    }
    with (folder / "manifest.json").open("x", encoding="utf8") as f:
        json.dump(manifest, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write("\n")
    return view["results"]


def validated(folder, robot=None):
    meta = json.loads((folder / "manifest.json").read_text())
    trace = folder / "trace.csv"
    if (
        meta.get("schema") not in (1, 2)
        or meta.get("csv_sha256") != archive.digest(trace)
        or meta.get("html_sha256") != archive.digest(folder / "report.html")
    ):
        raise ValueError("报告、CSV 或归档版本不匹配")
    machine = DEFAULT if meta["schema"] == 1 else get_robot(meta["robot"]).key
    if robot is not None and robot != machine:
        raise ValueError("回归记录与指定机型不符")
    if meta["schema"] == 2 and meta["fall_height"] != get_robot(machine).fall_height:
        raise ValueError("回归记录与当前机型跌倒判据不匹配")
    trials = load_trace(trace, machine, schema=meta["schema"])
    results = scores(trials, machine)
    if json.loads(dump(results)) != meta.get("results") or meta.get("seconds") != SECONDS:
        raise ValueError("以当前协议重算的结果和归档不一致，请核对判据与版本")
    return document(results, trials, meta["created"], meta["environment"], machine)


def check(folder, robot=None):
    return validated(folder, robot)["results"]


def run(backend, folder, model_file=None, *, robot=DEFAULT):
    if folder.exists():
        raise FileExistsError("结果目录已存在，请换一个新目录，或使用 --verify 核对原件")
    protocol(robot)
    env = archive.versions("compare", robot)
    model_args = []
    if model_file:
        env["policy"] = f"本地学生 · {model_file.parent.name}"
        env["deployed_sha256"] = archive.digest(model_file)
        model_args = ["--model", str(model_file)]
    for name in [
        "isaac/measure.py",
        "isaac/cases.py",
        "isaac/regression.py",
        "isaac/regression.html",
        "web/regression.js",
        "web/regression.css",
        "web/study.css",
    ]:
        env["source_sha256"][name] = archive.digest(archive.ROOT / name)
    folder.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=folder.parent, prefix=".progress-") as temp:
        scratch = Path(temp)
        trials = {}
        for engine in BACKENDS if backend == "both" else [backend]:
            target = scratch / (engine + ".json")
            subprocess.run(
                [
                    sys.executable,
                    "-u",
                    "-m",
                    "isaac.cases",
                    engine,
                    str(target),
                    "--robot",
                    robot,
                    *model_args,
                ],
                check=True,
            )
            trials[engine] = json.loads(target.read_text())
            target.unlink()
        save(scratch, trials, env, robot)
        results = check(scratch, robot)
        if folder.exists():
            raise FileExistsError("目标已存在，请换一个新目录")
        scratch.rename(folder)
    return results


def summary(results):
    print("\n后端       测试      平面差       航向差      最低高度 (MuJoCo / Lab)")
    for d in results:
        a, b = d["metrics"]
        print(
            f"{d['backend']:<9} {d['case']['name']}    {d['gap_m']:.3f} m     {d['gap_deg']:5.2f}°      "
            f"{a['min_z']:.3f} / {b['min_z']:.3f} m     " + ("通过" if d["passed"] else "待检查")
        )
        for error in d["errors"]:
            print("  · " + error)
    count = sum(item["passed"] for item in results)
    print(f"通过 {count} / {len(results)} 组")
    return count == len(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__, prog="./sim regress")
    parser.add_argument("--backend", choices=(*BACKENDS, "both"))
    out = parser.add_mutually_exclusive_group()
    out.add_argument("--out", type=Path, help="新建结果目录，默认保存在 runs/regressions/")
    out.add_argument("--verify", type=Path, help="只核对本地结果与当前判据，不运行仿真")
    add_robot(parser, default=None)
    trained.attach(parser)
    args = parser.parse_args()
    if args.verify and (args.backend or args.policy != "expert"):
        parser.error("--verify 无需选择后端或策略")
    try:
        if args.verify:
            view = validated(args.verify, args.robot)
            print(view["label"])
            results = view["results"]
            print("原始 CSV、报告摘要与重新计算的指标一致。")
        else:
            backend = args.backend or "physx"
            args.robot = args.robot or DEFAULT
            root = store_for(args.robot)
            print(get_robot(args.robot).label)
            folder = (
                args.out
                or root.relative_to(archive.ROOT)
                / f"{datetime.now():%Y%m%d-%H%M%S}-{backend}-{secrets.token_hex(3)}"
            )
            results = run(
                backend,
                folder,
                trained.select(
                    parser, args, backends=BACKENDS if backend == "both" else (backend,)
                ),
                robot=args.robot,
            )
            print(f"\n本机报告 {folder}/report.html   数据 trace.csv   版本与指标 manifest.json")
            print(f"核对结果  ./sim regress --verify {folder}")
        if not summary(results):
            parser.exit(1, "存在超出预定范围的结果，详情见报告。\n")
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        csv.Error,
        subprocess.CalledProcessError,
    ) as exc:
        parser.exit(2, f"回归实验未完成。{exc}\n")


if __name__ == "__main__":
    main()
