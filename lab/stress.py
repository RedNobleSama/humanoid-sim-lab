"""以相同的初态检验同一台机器人上的官方策略与学生策略，保留可重跑的工况、指标和代表性轨迹。"""

import argparse
import csv
import io
import json
import secrets
from dataclasses import asdict
from datetime import datetime
from statistics import fmean

from robots import DEFAULT, add_robot, get_robot

from . import archive, trace, trained
from .disturbance import CONDITIONS, JITTER, POLICIES, SEEDS, episode, prepare, trace_score

STORE = archive.ROOT / "runs/stress"
VERSION = 2


def store_for(robot):
    spec = get_robot(robot)
    spec.validate(student=True)
    return STORE if robot == DEFAULT else STORE / spec.key


def configuration(version):
    config = {name: asdict(c) for name, c in CONDITIONS.items()}
    if version == 1:
        # 第一版只有 G1 的 13 组实验，沿用当时的字段与名称，便于复测。
        config = {key: c for key, c in config.items() if not c["observation_ticks"]}
        for c in config.values():
            c.pop("observation_ticks")
            c["pelvis_ratio"] = c.pop("base_ratio")
            c["label"] = c["label"].replace("基座", "骨盆")
    return config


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


def describe(code, group, version=VERSION):
    seed = select_seed(group)
    result = {
        "case": code,
        "label": (configuration(1)[code]["label"] if version == 1 else CONDITIONS[code].label),
        "seed": seed,
        "trials": group,
    }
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


def collect(directory, model_file, robot_key=DEFAULT):
    initial = {}
    cases = []
    for code in CONDITIONS:
        trials = {}
        saved = {}
        for actor in POLICIES:
            robot = prepare(code, model_file if actor == "student" else None, robot=robot_key)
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


def trial_csv(cases, version=VERSION):
    stream = io.StringIO(newline="")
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
    if version == VERSION:
        fields.extend(("base_kg", "failure_s", "failure_reason"))
    writer.writerow(["case", "policy", *fields, "reason"])
    for case in cases:
        for name in POLICIES:
            for r in case["trials"][name]:
                writer.writerow(
                    [case["case"], name, *(r[k] for k in fields), "。".join(r["errors"])]
                )
    return stream.getvalue().encode("utf-8")


def run(robot=DEFAULT, student="student"):
    spec = get_robot(robot)
    if student == "expert":
        raise ValueError("请选择已训练的学生策略")
    path = trained.model(student, robot)
    root = store_for(robot)
    if STORE.is_symlink() or root.is_symlink():
        raise ValueError("无效的扰动目录链接")
    folder = root / (datetime.now().strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(3))
    folder.mkdir(parents=True)
    print(
        f"{spec.label} · MuJoCo · {len(CONDITIONS)} 种条件 × 2 份策略 × {len(SEEDS)} 组初态　{folder.name}"
    )
    print(" " * 27 + "专家　通过 跌倒 侧漂 速度差　　　学生　通过 跌倒 侧漂 速度差")
    env = archive.versions("walk", robot)
    for file in ("lab/stress.py", "lab/disturbance.py", "isaac/measure.py", "lab/trained.py"):
        env["source_sha256"][file] = archive.digest(archive.ROOT / file)
    env["student_sha256"] = archive.digest(path)
    items = collect(folder, path, robot)
    (folder / "trials.csv").write_bytes(trial_csv(items))
    data = {
        "version": VERSION,
        "robot": robot,
        "id": folder.name,
        "student": path.parent.name,
        "environment": env,
        "jitter_rad": JITTER,
        "seeds": list(SEEDS),
        "config": configuration(VERSION),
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
    print(f"复测一组　./sim stress --robot {robot} --repeat {folder.name} --case act40")
    return folder


def available(robot=DEFAULT):
    root = store_for(robot)
    if not root.is_dir() or root.is_symlink() or STORE.is_symlink():
        return []
    return sorted(
        (
            f.name
            for f in root.iterdir()
            if trained.ID.fullmatch(f.name)
            and not f.is_symlink()
            and (f / "manifest.json").is_file()
        ),
        reverse=True,
    )


def load(key="latest", robot=DEFAULT):
    keys = available(robot)
    if key == "latest" and keys:
        key = keys[0]
    if key not in keys:
        raise ValueError(f"找不到扰动记录，请先执行 ./sim stress --robot {robot}")
    folder = store_for(robot) / key
    if any((folder / f).is_symlink() for f in ("manifest.json", "trials.csv")):
        raise ValueError("无效的扰动记录链接")
    data = json.loads((folder / "manifest.json").read_text())
    version = data["version"]
    if (
        data["id"] != key
        or not trained.ID.fullmatch(data["student"])
        or data.get("robot", DEFAULT) != robot
        or version not in (1, VERSION)
        or (version == 1 and robot != DEFAULT)
        or (version == VERSION and data.get("robot") != robot)
        or data["csv_sha256"] != archive.digest(folder / "trials.csv")
    ):
        raise ValueError("无法核对扰动记录或机型")
    config = configuration(version)
    if data["config"] != config or data["seeds"] != list(SEEDS) or data["jitter_rad"] != JITTER:
        raise ValueError("扰动协议发生变化，请保留旧记录并重新实验")
    if [d["case"] for d in data["cases"]] != list(config):
        raise ValueError("扰动记录缺少测试组")
    initial = {}
    for case in data["cases"]:
        group = case["trials"]
        if (
            set(group) != set(POLICIES)
            or any([r["seed"] for r in group[p]] != list(SEEDS) for p in POLICIES)
            or case != describe(case["case"], group, version)
        ):
            raise ValueError("汇总指标与种子记录不符")
        for records in group.values():
            for row in records:
                if initial.setdefault(row["seed"], row["initial"]) != row["initial"]:
                    raise ValueError("同种子初始状态不一致")
    if trial_csv(data["cases"], version) != (folder / "trials.csv").read_bytes():
        raise ValueError("CSV 与种子记录不符")
    return data


def sample(code, actor, key="latest", robot=DEFAULT):
    if code not in CONDITIONS or actor not in POLICIES:
        raise ValueError("未知扰动样例")
    data = load(key, robot)
    if code not in data["config"]:
        raise ValueError("此版本没有该扰动工况")
    row = next(c for c in data["cases"] if c["case"] == code)
    path, _ = checked_trace(data, row, actor, robot)
    return path, row["seed"]


def checked_trace(data, row, actor, robot):
    code = row["case"]
    record = next(r for r in row["trials"][actor] if r["seed"] == row["seed"])
    path = store_for(robot) / data["id"] / f"{code}-{actor}.csv"
    if path.is_symlink() or archive.digest(path) != record["sha256"]:
        raise ValueError(f"{code} {actor} 回放文件与实验记录不符")
    return path, record


def verify(key, robot=DEFAULT):
    """只读核对汇总表与每个工况留存的两条代表性轨迹，无需加载训练网络。"""
    data = load(key, robot)
    for row in data["cases"]:
        for actor in POLICIES:
            path, record = checked_trace(data, row, actor, robot)
            with path.open(newline="", encoding="utf-8") as f:
                actual = trace_score(trace.parse(f, robot=robot))
            if data["version"] == 1:
                actual.pop("failure_s")
                actual.pop("failure_reason")
            if any(record[name] != value for name, value in actual.items()):
                raise ValueError(f"{row['case']} {actor} 回放重算与记录不符")
    n = len(data["cases"]) * len(POLICIES)
    print(
        f"{get_robot(robot).label} · {data['id']}　{n * len(SEEDS)} 条汇总记录一致，"
        f"{n} 条代表轨迹均通过 SHA-256 与逐帧重算。"
    )


def repeat(key, code, seed=None, robot=DEFAULT):
    info = load(key, robot)
    if code not in info["config"]:
        raise ValueError("此版本没有该扰动工况")
    env = info["environment"]
    student = trained.model(info["student"], robot)
    if (
        archive.digest(student) != env["student_sha256"]
        or archive.versions("walk", robot)["assets_sha256"] != env["assets_sha256"]
    ):
        raise ValueError("策略或仿真模型已变化，无法复现实验")
    row = next(r for r in info["cases"] if r["case"] == code)
    seed = row["seed"] if seed is None else seed
    print(f"{info['id']}　{row['label']}　种子 {seed}")
    for actor in POLICIES:
        expected = next(r for r in row["trials"][actor] if r["seed"] == seed)
        instance = prepare(code, student if actor == "student" else None, robot=robot)
        actual, _ = episode(instance, code, seed)
        if info["version"] == 1:
            actual.pop("failure_s")
            actual.pop("base_kg")
            actual.pop("failure_reason")
        if actual != expected:
            raise ValueError(f"{actor} 与原记录不同，请检查代码、依赖或设备变化。已保留原件。")
        fall = "未跌倒" if actual["fall_s"] is None else f"{actual['fall_s']:.2f} s 跌倒"
        print(
            f"{actor:8} X={actual['x']:.3f} m，Y={actual['y']:.3f} m，{fall}，300 帧与首次运行的 SHA-256 一致。"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__, prog="./sim stress")
    add_robot(parser)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--student", metavar="训练编号", help="新实验可指定同机型训练编号，默认最新")
    mode.add_argument(
        "--verify", metavar="编号", help="核对汇总表并重算代表轨迹，latest 为最新记录"
    )
    mode.add_argument("--repeat", metavar="编号", help="复测一对工况，latest 为最新记录")
    parser.add_argument("--case", choices=CONDITIONS, help="选择复测条件，默认 act40")
    parser.add_argument(
        "--seed", type=int, choices=SEEDS, help="复测种子，默认选择报告中的代表性样本"
    )
    args = parser.parse_args()
    if not args.repeat and (args.case or args.seed is not None):
        parser.error("--case 与 --seed 用于 --repeat 复测")
    try:
        if args.verify:
            verify(args.verify, args.robot)
        elif args.repeat:
            repeat(args.repeat, args.case or "act40", args.seed, args.robot)
        else:
            run(args.robot, args.student or "student")
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, FloatingPointError) as exc:
        parser.exit(2, f"未完成。{exc}\n")


if __name__ == "__main__":
    main()
