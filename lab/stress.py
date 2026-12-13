"""以相同的初态检验两份 G1 策略，保留可重跑的工况、指标和代表性轨迹。"""

import argparse
import csv
import json
import secrets
from dataclasses import asdict
from datetime import datetime
from statistics import fmean

from . import archive, trained
from .disturbance import CONDITIONS, JITTER, POLICIES, SEEDS, episode, prepare

STORE = archive.ROOT / "runs/stress"


def summarize(rows):
    return {
        "passes": sum(r["passed"] for r in rows),
        "falls": sum(r["fall_s"] is not None for r in rows),
        "drift": fmean(abs(r["y"]) for r in rows),
        "speed_error": fmean(r["speed_error"] for r in rows),
    }


def select_seed(group):
    # 让两份策略的回放来自同一个起点。优先看最早跌倒，其次为未通过的样本。
    return min(
        (r["fall_s"] if r["fall_s"] is not None else 7, r["passed"], r["seed"])
        for actor in POLICIES
        for r in group[actor]
    )[2]


def describe(code, group):
    seed = select_seed(group)
    result = {"case": code, "label": CONDITIONS[code].label, "seed": seed, "trials": group}
    for actor in POLICIES:
        result[actor] = summarize(group[actor])
    return result


def display(item):
    print(
        f"{item['case']:<8} {item['label']:<15}  "
        + "    ".join(
            f"{item[p]['passes']}/{len(SEEDS)}   {item[p]['falls']}   {item[p]['drift']:.3f}   {item[p]['speed_error']:.3f}"
            for p in POLICIES
        ),
        flush=True,
    )


def collect(directory, model_file):
    initial = {}
    cases = []
    for code in CONDITIONS:
        trials = {}
        saved = {}
        for actor in POLICIES:
            robot = prepare(code, model_file if actor == "student" else None)
            records = []
            for seed in SEEDS:
                result, content = episode(robot, code, seed)
                if initial.setdefault(seed, result["initial"]) != result["initial"]:
                    raise ValueError("同种子的初始状态发生变化")
                records.append(result)
                saved[actor, seed] = content
            trials[actor] = records
        row = describe(code, trials)
        display(row)
        cases.append(row)
        for actor in POLICIES:
            (directory / f"{code}-{actor}.csv").write_bytes(saved[actor, row["seed"]])
    return cases


def write_csv(path, cases):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        fields = [
            "seed",
            "passed",
            "fall_s",
            "x",
            "y",
            "z",
            "yaw",
            "min_z",
            "max_z",
            "speed_error",
            "friction",
            "initial",
            "sha256",
        ]
        writer.writerow(["case", "policy", *fields, "reason"])
        for case in cases:
            for name, trials in case["trials"].items():
                for r in trials:
                    writer.writerow(
                        [case["case"], name, *(r[k] for k in fields), "。".join(r["errors"])]
                    )


def run():
    path = trained.model("student")
    folder = STORE / (datetime.now().strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(3))
    folder.mkdir(parents=True)
    print(f"MuJoCo · {len(CONDITIONS)} 种条件 × 2 份策略 × {len(SEEDS)} 组初态　{folder.name}")
    print(" " * 27 + "专家　通过 跌倒 侧漂 速度差　　　学生　通过 跌倒 侧漂 速度差")
    env = archive.versions("walk")
    for file in ("lab/stress.py", "lab/disturbance.py", "isaac/measure.py", "lab/trained.py"):
        env["source_sha256"][file] = archive.digest(archive.ROOT / file)
    env["student_sha256"] = archive.digest(path)
    items = collect(folder, path)
    write_csv(folder / "trials.csv", items)
    data = {
        "version": 1,
        "id": folder.name,
        "student": path.parent.name,
        "environment": env,
        "jitter_rad": JITTER,
        "seeds": list(SEEDS),
        "config": {name: asdict(c) for name, c in CONDITIONS.items()},
        "cases": items,
        "csv_sha256": archive.digest(folder / "trials.csv"),
    }
    from .stresspage import page

    (folder / "report.html").write_text(page(data, offline=True))
    with (folder / "manifest.json").open("x") as f:
        json.dump(data, f, allow_nan=False, ensure_ascii=False, indent=2)
    print(
        f"成功标准沿用正常前进回归。侧漂为终点 |Y| 的均值 (m)，速度差为 |X/6 − 0.5| 的均值 (m/s)。\n报告 {folder}/report.html"
    )
    print(f"复测一组　./sim stress --repeat {folder.name} --case act40")
    return folder


def available():
    if not STORE.is_dir() or STORE.is_symlink():
        return []
    return sorted(
        (
            f.name
            for f in STORE.iterdir()
            if trained.ID.fullmatch(f.name)
            and not f.is_symlink()
            and (f / "manifest.json").is_file()
        ),
        reverse=True,
    )


def load(key="latest"):
    keys = available()
    if key == "latest" and keys:
        key = keys[0]
    if key not in keys:
        raise ValueError("找不到扰动记录，请先执行 ./sim stress")
    folder = STORE / key
    if any((folder / f).is_symlink() for f in ("manifest.json", "trials.csv")):
        raise ValueError("无效的扰动记录链接")
    data = json.loads((folder / "manifest.json").read_text())
    if (
        data["id"] != key
        or data["version"] != 1
        or data["csv_sha256"] != archive.digest(folder / "trials.csv")
    ):
        raise ValueError("无法核对扰动记录")
    if (
        data["config"] != {name: asdict(c) for name, c in CONDITIONS.items()}
        or data["seeds"] != list(SEEDS)
        or data["jitter_rad"] != JITTER
    ):
        raise ValueError("扰动协议发生变化，请保留旧记录并重新实验")
    if [d["case"] for d in data["cases"]] != list(CONDITIONS):
        raise ValueError("扰动记录缺少测试组")
    for case in data["cases"]:
        if any(
            [r["seed"] for r in case["trials"][p]] != list(SEEDS) for p in POLICIES
        ) or case != describe(case["case"], case["trials"]):
            raise ValueError("汇总指标与种子记录不符")
    return data


def sample(code, actor, key="latest"):
    if code not in CONDITIONS or actor not in POLICIES:
        raise ValueError("未知扰动样例")
    data = load(key)
    row = next(c for c in data["cases"] if c["case"] == code)
    seed = row["seed"]
    record = next(r for r in row["trials"][actor] if r["seed"] == seed)
    path = STORE / data["id"] / f"{code}-{actor}.csv"
    if path.is_symlink() or archive.digest(path) != record["sha256"]:
        raise ValueError("回放文件与实验记录不符")
    return path, seed


def repeat(key, code, seed=None):
    info = load(key)
    env = info["environment"]
    student = trained.model(info["student"])
    if (
        archive.digest(student) != env["student_sha256"]
        or archive.versions("walk")["assets_sha256"] != env["assets_sha256"]
    ):
        raise ValueError("策略或仿真模型已变化，无法复现实验")
    row = next(r for r in info["cases"] if r["case"] == code)
    seed = row["seed"] if seed is None else seed
    print(f"{info['id']}　{row['label']}　种子 {seed}")
    for actor in POLICIES:
        expected = next(r for r in row["trials"][actor] if r["seed"] == seed)
        actual, _ = episode(prepare(code, student if actor == "student" else None), code, seed)
        if actual != expected:
            raise ValueError(f"{actor} 与原记录不同，请检查代码、依赖或设备变化。已保留原件。")
        fall = "未跌倒" if actual["fall_s"] is None else f"{actual['fall_s']:.2f} s 跌倒"
        print(
            f"{actor:8} X={actual['x']:.3f} m，Y={actual['y']:.3f} m，{fall}，300 帧与首次运行的 SHA-256 一致。"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__, prog="./sim stress")
    parser.add_argument("--repeat", metavar="编号", help="复测一对工况，latest 为最新记录")
    parser.add_argument("--case", choices=CONDITIONS, help="选择复测条件，默认 act40")
    parser.add_argument(
        "--seed", type=int, choices=SEEDS, help="复测种子，默认选择报告中的代表性样本"
    )
    args = parser.parse_args()
    if not args.repeat and (args.case or args.seed is not None):
        parser.error("--case 与 --seed 用于 --repeat 复测")
    try:
        if args.repeat:
            repeat(args.repeat, args.case or "act40", args.seed)
        else:
            run()
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        parser.exit(2, f"未完成。{exc}\n")


if __name__ == "__main__":
    main()
