"""为离线实验保留参数、版本、数据和指标。复测只读取已知参数，不执行归档内的命令。"""

import argparse
import csv
import hashlib
import json
import math
import platform
import re
import secrets
import subprocess
from datetime import datetime
from importlib import metadata
from pathlib import Path
from tempfile import TemporaryDirectory

from robots import DEFAULT, add_robot, get_robot

ROOT = Path(__file__).resolve().parents[1]
STORE = ROOT / "runs/experiments"
RUN_ID = re.compile(r"\d{8}-\d{6}-(walk|study|compare)-[a-f0-9]{6}")
TASK_PARAMS = {
    "walk": {"speed", "seconds", "lateral", "yaw", "passive"},
    "compare": {"speed", "seconds", "backend"},
    "study": set(),
}
COMMANDS = ("speed", "lateral", "yaw")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def git(*args):
    try:
        return subprocess.check_output(
            ["git", *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def versions(task, robot=DEFAULT):
    """只记录复测所需的信息，避开绝对路径、账户和环境变量。"""
    compare = task == "compare"
    spec = get_robot(robot)
    assets = spec.assets
    manifest = json.loads(spec.manifest.read_text())
    files = [name for name in manifest["files"] if name.endswith((".pt", ".onnx", ".xml", ".yaml"))]
    locks = [spec.lock, "uv.lock"]
    sources = [
        "sim",
        "lab/archive.py",
        "lab/robot.py",
        "robots/__init__.py",
        "robots/spec.py",
        "robots/control.py",
        *spec.sources,
    ]
    env = ROOT / ".venv"
    names = {"mujoco", "numpy", "onnxruntime", "pyyaml"}
    if compare:
        locks += ["isaac/assets.lock.json", "isaac/uv.lock"]
        sources += ["isaac/compare.py", "isaac/cpu_physx.py", "isaac/measure.py", "isaac/drive.py"]
        if spec.key in ("t1", "n1"):
            sources.append("isaac/mjcf_usd.py")
        names |= {"isaaclab", "torch", "newton", "ovphysx", "warp-lang", "mujoco-warp"}
        env = ROOT / ".local/isaac-venv"
    else:
        sources += [f"lab/{task}.py"]
        if task == "walk":
            sources += ["lab/trace.py"]
    python = env / "bin/python"
    if not python.is_file():
        raise ValueError("请先执行 ./sim setup-lab" if compare else "请先执行 ./sim setup")
    installed = metadata.distributions(path=[str(env / "lib/python3.12/site-packages")])
    packages = {p.name.lower(): p.version for p in installed if p.name and p.name.lower() in names}
    status = git("status", "--porcelain")
    return {
        "commit": git("rev-parse", "HEAD"),
        "dirty": None if status is None else bool(status),
        "platform": [platform.system(), platform.machine()],
        "python": subprocess.check_output([python, "--version"], text=True).strip(),
        "packages": packages,
        "source_sha256": {name: digest(ROOT / name) for name in sources},
        "assets_sha256": {name: digest(assets / name) for name in files},
        "locks_sha256": {name: digest(ROOT / name) for name in locks},
    }


def validate(task, params):
    if (
        task not in TASK_PARAMS
        or not isinstance(params, dict)
        or (params.keys() - {"robot"}) != TASK_PARAMS[task]
    ):
        raise ValueError("未知实验或参数不完整")
    spec = get_robot(params.get("robot", DEFAULT))
    limits = dict(zip(COMMANDS, spec.limits, strict=True))
    for key, value in params.items():
        if key == "robot":
            continue
        if key == "backend":
            if value not in ("physx", "newton"):
                raise ValueError("物理后端仅支持 physx 或 newton")
            spec.validate(value)
        elif key == "passive":
            if not isinstance(value, bool):
                raise ValueError("撤力开关无效")
        elif type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"{key} 必须为有限数值")
        elif key == "seconds" and value < 0.02:
            raise ValueError("时长不能小于 0.02 秒")
        elif key in limits and not limits[key][0] <= value <= limits[key][1]:
            raise ValueError(f"{key} 超出策略范围 {limits[key]}")
    if params.get("passive") and any(params[k] for k in COMMANDS):
        raise ValueError("撤力实验不接收速度指令")


def measure(task, params, trace):
    """从写入磁盘的原始 CSV 算指标，避免依赖终端摘要的舍入值。"""
    with trace.open(newline="") as f:
        rows = csv.DictReader(f)
        metrics = {}
        last = None
        z_min = math.inf
        for row in rows:
            last = row
            if task == "study":
                if row["case"] == "walks":
                    speed = float(row["cmd_vx_m_s"])
                    key = f"walk_{speed:.2f}"
                    metrics[key + "_x_m"] = float(row["world_x_m"])
                    if float(row["time_s"]) == 1:
                        metrics[key + "_gap_1s_m"] = speed - float(row["world_x_m"])
                else:
                    key = "kp_" + row["kp_ratio"] if row["active"] == "1" else "passive"
                    metrics[key + "_z_m"] = float(row["height_m"])
            elif task == "walk":
                z_min = min(z_min, float(row["height_m"]))
        if not last:
            raise ValueError("未生成有效采样")
        if task == "walk":
            metrics = {
                "time_s": float(last["time_s"]),
                "x_m": float(last["world_x"]),
                "y_m": float(last["world_y"]),
                "min_z_m": z_min,
                "end_z_m": float(last["height_m"]),
            }
        elif task == "compare":
            backend = params["backend"]
            x, y = float(last["mj_x"]), float(last["mj_y"])
            bx, by = float(last[backend + "_x"]), float(last[backend + "_y"])
            metrics = {
                "time_s": float(last["time_s"]),
                "mj_x_m": x,
                "mj_y_m": y,
                "lab_x_m": bx,
                "lab_y_m": by,
                "xy_gap_m": math.hypot(x - bx, y - by),
            }
    if not metrics or not all(math.isfinite(v) for v in metrics.values()):
        raise ValueError("指标中出现无效数值")
    return metrics


def invoke(task, params, target):
    validate(task, params)
    # 固定程序与参数白名单。文件路径由本次运行生成，绝不读取旧记录里的 shell 字符串。
    command = [str(ROOT / "sim"), task, "--csv", str(target / "trace.csv")]
    if task != "walk":
        command += ["--html", str(target / "report.html")]
    for name in sorted(params):
        if name == "passive":
            if params[name]:
                command.append("--passive")
        else:
            command += ["--" + name, str(params[name])]
    if task != "compare":  # compare 内部已核对两份资源清单
        get_robot(params.get("robot", DEFAULT)).check_assets()
    result = subprocess.run(command, cwd=ROOT, text=True, capture_output=True, check=False)
    if result.returncode:
        raise ValueError((result.stderr or result.stdout or "仿真失败").strip())


def directory_ids():
    if not STORE.is_dir():
        return []
    return sorted(
        (
            p.name
            for p in STORE.iterdir()
            if RUN_ID.fullmatch(p.name) and p.is_dir() and not p.is_symlink()
        ),
        key=lambda i: (STORE / i).stat().st_mtime_ns,
        reverse=True,
    )


def manifest(run_id):
    if run_id == "latest":
        candidates = directory_ids()
        if not candidates:
            raise ValueError("尚无实验归档，先执行 ./sim record walk")
        run_id = candidates[0]
    match = RUN_ID.fullmatch(run_id)
    folder = STORE / run_id
    if not match or folder.is_symlink() or not folder.is_dir():
        raise ValueError("找不到这条本地记录，请用 ./sim records 查看完整编号")
    meta, trace = folder / "manifest.json", folder / "trace.csv"
    if meta.is_symlink() or trace.is_symlink():
        raise ValueError("无法使用指向其他位置的归档")
    record = json.loads(meta.read_text())
    if (
        not isinstance(record, dict)
        or record.get("schema") != 1
        or record.get("id") != run_id
        or record.get("task") != match[1]
    ):
        raise ValueError("归档版本、编号或实验类型不匹配")
    task, params = record["task"], record["parameters"]
    validate(task, params)
    return record


def read(run_id):
    record = manifest(run_id)
    trace = STORE / record["id"] / "trace.csv"
    task, params = record["task"], record["parameters"]
    if digest(trace) != record["csv_sha256"] or measure(task, params, trace) != record["metrics"]:
        raise ValueError("原始数据或指标已改变，请保留原件并另建一次实验")
    return record


def run(task, params, previous=None):
    validate(task, params)
    now = datetime.now().astimezone()
    run_id = f"{now:%Y%m%d-%H%M%S}-{task}-{secrets.token_hex(3)}"
    env = versions(task, params.get("robot", DEFAULT))
    changed = []
    if previous:
        changed = [k for k, v in env.items() if previous["environment"].get(k) != v]
        if changed:
            print("注意，当前环境与原记录有差异。变更项为 " + "、".join(changed))
    spec = get_robot(params.get("robot", DEFAULT))
    print(f"开始 {run_id}，{spec.label}，使用当前工作区运行。", flush=True)
    STORE.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(prefix=".running-", dir=STORE) as temp:
        folder = Path(temp)
        invoke(task, params, folder)
        trace = folder / "trace.csv"
        metrics = measure(task, params, trace)
        report = {
            "schema": 1,
            "id": run_id,
            "created": now.isoformat(timespec="seconds"),
            "task": task,
            "parameters": params,
            "environment": env,
            "metrics": metrics,
            "csv_sha256": digest(trace),
        }
        if task == "walk":
            from .trace import DT, VERSION

            report["protocol"] = {"trace_version": VERSION, "sample_dt_s": DT}
        if task == "study":
            from .study import GAINS, SPEEDS

            report["protocol"] = {
                "speeds": list(SPEEDS),
                "gain_multipliers": list(GAINS),
                "walk_s": 6,
                "stand_s": 3,
            }
        if previous:
            old = previous["metrics"]
            same = previous["csv_sha256"] == report["csv_sha256"]
            delta = {k: value - old[k] for k, value in metrics.items() if k in old}
            report["comparison"] = {
                "original": previous["id"],
                "environment_changes": changed,
                "identical_csv": same,
                "delta": delta,
                "unmatched": sorted(old.keys() ^ metrics.keys()),
            }
            print("复测 CSV 与原记录" + ("逐字节一致。" if same else "有差异。"))
            for key, diff in delta.items():
                print(f"  {key:<25} {metrics[key]:10.6f}    本次 − 原记录 {diff:+.7g}")
            if report["comparison"]["unmatched"]:
                print("部分指标定义发生变化，请检查 manifest.json。")
        else:
            for key, value in metrics.items():
                print(f"  {key:<25} {value:10.6f}")
        (folder / "manifest.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
        folder.rename(STORE / run_id)
    print(f"已保存 runs/experiments/{run_id}/")
    print(f"复测命令  ./sim repeat {run_id}")
    if task == "walk":
        print(f"逐帧查看  ./sim replay {run_id}")
    return report


def listing():
    ids = directory_ids()
    if not ids:
        print("尚无实验归档，先执行 ./sim record walk")
    for run_id in ids:
        try:
            record = read(run_id)
            env = record["environment"]
            revision = (env["commit"] or "unknown")[:7] + ("*" if env["dirty"] else "")
            parent = record.get("comparison", {}).get("original")
            source = f"    复测自 {parent}" if parent else ""
            params = record["parameters"]
            if record["task"] == "walk" and params["passive"]:
                label = f"全部撤力 {params['seconds']:g} s"
            elif record["task"] == "walk":
                label = (
                    f"前向 {params['speed']:g} m/s，侧向 {params['lateral']:g} m/s，"
                    f"转向 {params['yaw']:g} rad/s，时长 {params['seconds']:g} s"
                )
            elif record["task"] == "compare":
                label = f"{params['backend']} {params['speed']:g} m/s，{params['seconds']:g} s"
            else:
                label = "行走与站立对照"
            robot = get_robot(params.get("robot", DEFAULT))
            print(f"{run_id}  {revision}  {robot.label}  {label}{source}")
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
            print(f"{run_id}  无法核对记录  {error}")
    if ids:
        print("星号表示采集时有未提交的改动，归档保存在 runs/experiments/。")


def main():
    parser = argparse.ArgumentParser(description=__doc__, prog="./sim")
    commands = parser.add_subparsers(dest="action", required=True)
    record = commands.add_parser("record", help="运行一次离线实验并建立归档")
    tasks = record.add_subparsers(dest="task", required=True)
    for name in TASK_PARAMS:
        task = tasks.add_parser(name)
        add_robot(task)
        if name in ("walk", "compare"):
            task.add_argument("--seconds", type=float, default=6.0)
            task.add_argument("--speed", type=float)
        if name == "compare":
            task.add_argument("--backend", choices=["physx", "newton"], default="physx")
        if name == "walk":
            task.add_argument("--yaw", type=float, default=0.0)
            task.add_argument("--lateral", type=float, default=0.0)
            task.add_argument("--passive", action="store_true")
    commands.add_parser("records", help="列出本地归档")
    repeat = commands.add_parser("repeat", help="按原参数重新计算并比较")
    repeat.add_argument("id", help="完整的本地编号或 latest")
    args = vars(parser.parse_args())
    action = args.pop("action")
    try:
        if action == "records":
            listing()
        elif action == "repeat":
            baseline = read(args["id"])
            run(baseline["task"], baseline["parameters"], baseline)
        else:
            task = args.pop("task")
            if "speed" in args and args["speed"] is None:
                args["speed"] = 0.0 if args.get("passive") else 0.5
            run(task, args)
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        OverflowError,
        subprocess.CalledProcessError,
    ) as exc:
        parser.exit(1, f"实验未完成。{exc}\n")


if __name__ == "__main__":
    main()
