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

from .measure import CASES, SECONDS, summarize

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


def scores(trials):
    if not trials or not set(trials) <= set(BACKENDS):
        raise ValueError("需要至少一个有效的 Isaac Lab 后端")
    results = []
    for engine, cases in trials.items():
        if set(cases) != set(CASES):
            raise ValueError(f"{engine} 缺少或多出测试用例")
        for key, case in CASES.items():
            rows = cases[key]
            results.append({"backend": engine, "key": key, **summarize(case, rows)})
    return results


def load_trace(path):
    trials = {}
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.reader(stream, strict=True)
        if next(reader, None) != HEADER:
            raise ValueError("无效的回归 CSV 表头")
        for row in reader:
            if len(row) != len(HEADER):
                raise ValueError(f"第 {reader.line_num} 行列数不匹配")
            engine, key, *values = row
            trials.setdefault(engine, {}).setdefault(key, []).append(list(map(float, values)))
    return trials


def dump(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace(
        "<", "\\u003c"
    )


def page(view, offline=False):
    html = TEMPLATE.read_text()
    if offline:
        for name in ("study", "regression"):
            css = (WEB / f"{name}.css").read_text()
            html = html.replace(
                f'<link rel="stylesheet" href="/{name}.css" />', f"<style>{css}</style>"
            )
        script = (WEB / "regression.js").read_text()
        html = html.replace('<script src="/regression.js"></script>', f"<script>{script}</script>")
        html = html.replace('<a href="/">返回实验台</a>', "<span>离线报告</span>")
    return html.replace("__SUITE__", dump(view))


def document(results, trials, created, env):
    revision = (env.get("commit") or "unknown")[:7] + ("*" if env.get("dirty") else "")
    return {
        "results": results,
        "trials": trials,
        "seconds": SECONDS,
        "created": created,
        "revision": revision,
        "policy": env.get("policy", "宇树专家"),
    }


def latest_page():
    # 使用程序自带的模板和复核后的数字，绝不托管 runs 下的任意 HTML。
    if STORE.is_symlink() or not STORE.is_dir():
        return page(None)
    options = [
        p for p in STORE.iterdir() if ID.fullmatch(p.name) and not p.is_symlink() and p.is_dir()
    ]
    if not options:
        return page(None)
    latest = max(options, key=lambda p: p.stat().st_mtime_ns)
    if any((latest / f).is_symlink() for f in ("manifest.json", "trace.csv", "report.html")):
        raise ValueError("归档链接无效")
    return page(validated(latest))


def save(folder, trials, env):
    results = scores(trials)
    trace = folder / "trace.csv"
    with trace.open("x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(HEADER)
        for item in results:
            engine, key = item["backend"], item["key"]
            writer.writerows([engine, key, *r] for r in trials[engine][key])
    created = datetime.now().astimezone().isoformat(timespec="seconds")
    html = page(document(results, trials, created, env), offline=True)
    with (folder / "report.html").open("x", encoding="utf8") as f:
        f.write(html)
    manifest = {
        "schema": 1,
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
    return results


def validated(folder):
    meta = json.loads((folder / "manifest.json").read_text())
    trace = folder / "trace.csv"
    if (
        meta.get("schema") != 1
        or meta.get("csv_sha256") != archive.digest(trace)
        or meta.get("html_sha256") != archive.digest(folder / "report.html")
    ):
        raise ValueError("报告、CSV 或归档版本不匹配")
    trials = load_trace(trace)
    results = scores(trials)
    if json.loads(dump(results)) != meta.get("results") or meta.get("seconds") != SECONDS:
        raise ValueError("以当前协议重算的结果和归档不一致，请核对判据与版本")
    return document(results, trials, meta["created"], meta["environment"])


def check(folder):
    return validated(folder)["results"]


def run(backend, folder, model_file=None):
    if folder.exists():
        raise FileExistsError("结果目录已存在，请换一个新目录，或使用 --verify 核对原件")
    env = archive.versions("compare")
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
                [sys.executable, "-u", "-m", "isaac.cases", engine, str(target), *model_args],
                check=True,
            )
            trials[engine] = json.loads(target.read_text())
            target.unlink()
        save(scratch, trials, env)
        results = check(scratch)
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
    trained.attach(parser)
    args = parser.parse_args()
    if args.verify and (args.backend or args.policy != "expert"):
        parser.error("--verify 无需选择后端或策略")
    try:
        if args.verify:
            results = check(args.verify)
            print("原始 CSV、报告摘要与重新计算的指标一致。")
        else:
            backend = args.backend or "physx"
            folder = (
                args.out
                or Path("runs/regressions")
                / f"{datetime.now():%Y%m%d-%H%M%S}-{backend}-{secrets.token_hex(3)}"
            )
            results = run(backend, folder, trained.select(parser, args))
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
