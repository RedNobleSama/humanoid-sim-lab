"""用真实 MuJoCo 轨迹做行为克隆，把独立训练的 29 轴学生网络导出到 ONNX。"""

import argparse
import copy
import csv
import json
import secrets
import subprocess
import sys
from datetime import datetime

import numpy as np

from lab import archive, trained
from lab.gait import GaitEnv
from lab.policy import VelocityPolicy
from lab.robot import Robot
from lab.trace import Sampler

from . import regression

TRAIN_TRIALS = 112
VALID_TRIALS = 8
STEPS = 250
BATCH = 512
MAX_EXPORT_ERROR = 1e-5


def instructions(rng, trial):
    """有些轨迹站立，有些同时侧移或转向，三分之一的轨迹中途改变指令。"""

    def sample():
        vx = rng.uniform(-0.35, 0.92)
        vy = rng.uniform(-0.15, 0.15) if rng.random() < 0.35 else 0
        wz = rng.uniform(-0.2, 0.2) if rng.random() < 0.65 else 0
        return np.array([vx, vy, wz])

    commands = np.tile(sample() if trial % 11 != 0 else np.zeros(3), (STEPS, 1))
    if trial % 3 == 2:
        commands[STEPS // 2 :] = sample()
    return {"command": commands, "jitter": rng.uniform(0, 0.035)}, rng.choice(
        [0.0, 0.03, 0.08, 0.16, 0.22]
    )


def collect(seed):
    """按整条轨迹划分。只对实际执行的动作加噪声，监督信号始终使用同状态下的专家输出。"""
    rng = np.random.default_rng(seed)
    env = GaitEnv(horizon=STEPS)
    states, labels = [], []
    lengths = []
    try:
        total = TRAIN_TRIALS + VALID_TRIALS
        for i in range(total):
            options, scale = instructions(rng, i)
            obs, _ = env.reset(seed=seed + i, options=options)
            for step in range(STEPS):
                target = env.expert()
                states.append(obs)
                labels.append(target)
                obs, _, fell, timeout, _ = env.step(target + rng.standard_normal(29) * scale)
                if fell or timeout:
                    lengths.append(step + 1)
                    break
            if (i + 1) % 30 == 0:
                print(f"已采集 {i + 1} / {total} 条轨迹，{len(states)} 个样本")
    finally:
        env.close()
    return np.stack(states), np.stack(labels), lengths


def network():
    from torch import nn

    return nn.Sequential(
        nn.Linear(480, 256), nn.ELU(), nn.Linear(256, 128), nn.ELU(), nn.Linear(128, 29)
    )


def learn(states, actions, split, seed, epochs):
    import torch

    torch.manual_seed(seed)
    x, y = torch.from_numpy(states), torch.from_numpy(actions)
    student = network()
    optimizer = torch.optim.AdamW(student.parameters(), lr=0.002, weight_decay=0.0001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=0.0001)
    curve = []
    first = None
    for epoch in range(1, epochs + 1):
        student.train()
        total = 0.0
        for ids in torch.randperm(split).split(BATCH):
            loss = (student(x[ids]) - y[ids]).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(ids)
        schedule.step()
        student.eval()
        if epoch == 1:
            first = copy.deepcopy(student)
        with torch.inference_mode():
            validation = (student(x[split:]) - y[split:]).square().mean().sqrt().item()
        curve.append([epoch, (total / split) ** 0.5, validation])
        if epoch == 1 or epoch % 20 == 0 or epoch == epochs:
            print(f"第 {epoch:>3} 轮　留出轨迹的动作均方根误差 {validation:.6f}")
    return first, student, curve


def export(net, folder, key, held):
    import onnx
    import torch

    file = folder / (key + ".onnx")
    torch.save(net.state_dict(), folder / (key + ".pt"))
    torch.onnx.export(
        net,
        (torch.zeros(1, 480),),
        str(file),
        input_names=["obs"],
        output_names=["actions"],
        opset_version=18,
        external_data=False,
        dynamo=True,
    )
    onnx.checker.check_model(file, full_check=True)
    engine = VelocityPolicy(file)
    with torch.inference_mode():
        expected = net(torch.from_numpy(held)).numpy()
    actual = np.stack([engine.predict(obs) for obs in held])
    gap = np.abs(expected - actual)
    if not np.isfinite(gap).all() or gap.max() > MAX_EXPORT_ERROR:
        raise ValueError("ONNX 导出后的动作超出允许误差")
    return {"max_abs": float(gap.max()), "mean_abs": float(gap.mean()), "samples": len(held)}


def walk_trace(folder, key, reference):
    """再以部署接口记录完整的姿态、力矩和足底压力，供离线逐帧复查。"""
    robot = Robot(folder / (key + ".onnx"))
    sampler = Sampler(robot)
    with (folder / (key + ".csv")).open("x", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(sampler.header)
        for pair in reference:
            robot.step((0.5, 0.0, 0.0))
            if not np.array_equal(robot.data.qpos[:3], pair[1:4]):
                raise ValueError("三维回放与跨仿真记录的轨迹不符")
            writer.writerow(sampler.sample(active=True))


def save(path, value):
    with path.open("x") as f:
        json.dump(value, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write("\n")


def fit(folder, seed, epochs):
    import torch

    torch.set_num_threads(2)
    info = archive.versions("compare")
    for path in (
        "isaac/imitate.py",
        "isaac/transfer.py",
        "isaac/cases.py",
        "lab/trained.py",
        "lab/gait.py",
        "lab/trace.py",
    ):
        info["source_sha256"][path] = archive.digest(archive.ROOT / path)
    states, labels, lengths = collect(seed)
    split = sum(lengths[:TRAIN_TRIALS])
    held = states[split:]
    np.savez(folder / "held.npz", obs=held, actions=labels[split:])
    first, student, curve = learn(states, labels, split, seed, epochs)
    with (folder / "loss.csv").open("x") as out:
        writer = csv.writer(out)
        writer.writerow(["epoch", "train_rmse", "validation_rmse"])
        writer.writerows(curve)
    parity = {
        k: export(model, folder, k, held) for k, model in [("first", first), ("student", student)]
    }
    print(f"学生网络的 ONNX 最大动作误差 {parity['student']['max_abs']:.3g}。使用独立 PhysX 复测。")
    data = {
        "id": folder.name,
        "seed": seed,
        "epochs": epochs,
        "train": split,
        "validation": len(held),
        "lengths": lengths,
        "curve": curve,
        "export": parity,
        "parameters": sum(p.numel() for p in student.parameters()),
    }
    save(folder / "training.json", data)
    subprocess.run([sys.executable, "-u", "-m", "isaac.transfer", str(folder)], check=True)
    cases = json.loads((folder / "suite.json").read_text())
    walks = json.loads((folder / "walk.json").read_text())
    for key in ("first", "student"):
        walk_trace(folder, key, walks[key])
    validation = folder / "validation"
    validation.mkdir()
    info.update(
        policy=f"本地学生 · {folder.name}", deployed_sha256=archive.digest(folder / "student.onnx")
    )
    regression.save(validation, {"physx": cases}, info)
    scores = regression.check(validation)
    if (
        archive.digest(archive.ROOT / ".local/unitree/policy.onnx")
        != info["assets_sha256"]["policy.onnx"]
    ):
        raise ValueError("训练过程中专家策略文件发生变化")
    view = trained.document(data, walks, scores)
    (folder / "report.html").write_text(trained.page(view, offline=True))
    checks = {p.name: archive.digest(p) for p in folder.iterdir() if p.is_file()}
    save(
        folder / "manifest.json",
        {"version": 1, "id": folder.name, "environment": info, "sha256": checks},
    )
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__, prog="./sim imitate")
    parser.add_argument("--epochs", default=100, type=int, help="拟合轮次，默认 100")
    parser.add_argument("--seed", default=42, type=int, help="采样与网络初始化种子")
    args = parser.parse_args()
    if args.epochs < 1 or args.seed < 0 or args.seed >= 2**32:
        parser.error("轮次至少为 1，种子范围为 0 至 4294967295")
    folder = trained.STORE / (datetime.now().strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(3))
    try:
        folder.mkdir(parents=True)
        print("本次训练", folder.name, "· 官方策略只用于提供动作标签")
        scores = fit(folder, args.seed, args.epochs)
        print("训练报告", folder / "report.html")
        print("跨仿真报告", folder / "validation/report.html")
        print(f"使用本次训练的策略  ./sim walk --policy {folder.name}")
        if not regression.summary(scores):
            parser.exit(1, "训练已完成，存在未通过的步态，请在报告中检查。\n")
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        RuntimeError,
        subprocess.CalledProcessError,
    ) as exc:
        parser.exit(2, f"训练或验证未完成，已有文件保留在 {folder}。{exc}\n")


if __name__ == "__main__":
    main()
