"""用真实 MuJoCo 轨迹做行为克隆，把独立训练的学生网络导出到 ONNX。"""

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
from lab.robot import Robot
from lab.trace import Sampler
from robots import DEFAULT, add_robot, get_robot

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


def t1_instructions(rng, trial):
    """T1 的低速区、纯侧移和转向独立覆盖。站立以外的速度连续随机采样。"""

    def sample(mode):
        if mode == 0:
            return np.zeros(3)
        if mode in (1, 2, 3):
            return np.array([0, rng.choice([-1, 1]) * rng.uniform(0.32, 0.60), 0])
        if mode in (4, 5, 6):
            return np.array([rng.uniform(0.42, 0.77), 0, rng.uniform(-0.45, 0.45)])
        if mode in (7, 8):
            return np.array(
                [rng.uniform(-0.55, 0.85), rng.uniform(-0.35, 0.35), rng.uniform(-0.25, 0.25)]
            )
        if mode == 9:
            return np.array([rng.uniform(-0.65, -0.3), 0, 0])
        return np.array([rng.uniform(0.3, 0.85), 0, 0])

    commands = np.tile(sample(trial % 14), (STEPS, 1))
    if trial % 4 == 3:
        commands[STEPS // 2 :] = sample(rng.integers(0, 14))
    return {"command": commands, "jitter": rng.uniform(0, 0.02)}, rng.choice(
        [0.0, 0.025, 0.05, 0.09, 0.14]
    )


def n1_instructions(rng, trial):
    """N1 的动作直接以弧度叠加到默认姿态，噪声按该尺度采样。"""

    def sample(mode):
        if mode in (0, 7):
            return np.zeros(3)
        if mode in (1, 2, 3):
            return np.array([0, rng.choice([-1, 1]) * rng.uniform(0.20, 0.30), 0])
        if mode in (4, 5, 6):
            turn = rng.choice([-1, 1]) * rng.uniform(0.08, 0.20)
            return np.array([rng.uniform(0.32, 0.72), 0, turn])
        if mode == 8:
            return np.array([rng.uniform(-0.40, -0.12), 0, 0])
        if mode in (9, 10):
            return rng.uniform([-0.32, -0.25, -0.2], [0.70, 0.25, 0.2])
        return np.array([rng.uniform(0.15, 0.82), 0, 0])

    commands = np.tile(sample(trial % 16), (STEPS, 1))
    if trial % 4 == 3:
        commands[STEPS // 2 :] = sample(rng.integers(0, 16))
    return {"command": commands, "jitter": rng.uniform(0, 0.020)}, rng.choice(
        [0.0, 0.006, 0.012, 0.020, 0.032]
    )


def collect(seed, robot=DEFAULT):
    """按整条轨迹划分。只对实际执行的动作加噪声，监督信号始终使用同状态下的专家输出。"""
    rng = np.random.default_rng(seed)
    env = GaitEnv(horizon=STEPS, robot=robot)
    plan = {"g1": instructions, "t1": t1_instructions, "n1": n1_instructions}[robot]
    states, labels = [], []
    lengths = []
    try:
        total = TRAIN_TRIALS + VALID_TRIALS
        for i in range(total):
            options, scale = plan(rng, i)
            obs, _ = env.reset(seed=seed + i, options=options)
            for step in range(STEPS):
                target = env.expert()
                states.append(obs)
                labels.append(target)
                obs, _, fell, timeout, _ = env.step(
                    target + rng.standard_normal(env.robot.spec.actions) * scale
                )
                if fell or timeout:
                    lengths.append(step + 1)
                    break
            if (i + 1) % 30 == 0:
                print(f"已采集 {i + 1} / {total} 条轨迹，{len(states)} 个样本")
    finally:
        env.close()
    return np.stack(states), np.stack(labels), lengths


def network(robot=DEFAULT, training=None):
    from torch import nn

    spec = get_robot(robot)
    if robot in ("t1", "n1"):
        # 仅用训练集估计预处理参数。初始填零的历史具有实际含义，网络需看到这些输入。
        class Standardize(nn.Module):
            def __init__(self, x):
                super().__init__()
                self.register_buffer("mean", x.mean(dim=0))
                self.register_buffer("scale", x.std(dim=0, correction=0).clamp(min=0.05))

            def forward(self, x):
                return ((x - self.mean) / self.scale).clamp(-8.0, 8.0)

        return nn.Sequential(
            Standardize(training),
            nn.Linear(spec.observations, 256),
            nn.ELU(),
            nn.Linear(256, 128),
            nn.ELU(),
            nn.Linear(128, spec.actions),
        )
    return nn.Sequential(
        nn.Linear(480, 256), nn.ELU(), nn.Linear(256, 128), nn.ELU(), nn.Linear(128, 29)
    )


def learn(states, actions, split, seed, epochs, robot=DEFAULT):
    import torch

    torch.manual_seed(seed)
    x, y = torch.from_numpy(states), torch.from_numpy(actions)
    student = network(robot, x[:split])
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


def export(net, folder, key, held, robot=DEFAULT):
    import onnx
    import torch

    file = folder / (key + ".onnx")
    torch.save(net.state_dict(), folder / (key + ".pt"))
    torch.onnx.export(
        net,
        (torch.zeros(1, get_robot(robot).observations),),
        str(file),
        input_names=["obs"],
        output_names=["actions"],
        opset_version=18,
        external_data=False,
        dynamo=True,
    )
    onnx.checker.check_model(file, full_check=True)
    engine = Robot(file, robot=robot).policy
    with torch.inference_mode():
        expected = net(torch.from_numpy(held)).numpy()
    actual = np.stack([engine.predict(obs) for obs in held])
    gap = np.abs(expected - actual)
    if not np.isfinite(gap).all() or gap.max() > MAX_EXPORT_ERROR:
        raise ValueError("ONNX 导出后的动作超出允许误差")
    return {"max_abs": float(gap.max()), "mean_abs": float(gap.mean()), "samples": len(held)}


def walk_trace(folder, key, reference, *, robot_key=DEFAULT):
    """再以部署接口记录完整的姿态、力矩和足底压力，供离线逐帧复查。"""
    robot = Robot(folder / (key + ".onnx"), robot=robot_key)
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


def fit(folder, seed, epochs, robot=DEFAULT):
    import torch

    torch.set_num_threads(2)
    spec = get_robot(robot)
    spec.validate("physx", student=True)
    info = archive.versions("compare", robot)
    for path in (
        "isaac/imitate.py",
        "isaac/transfer.py",
        "isaac/cases.py",
        "lab/trained.py",
        "lab/gait.py",
        "lab/trace.py",
    ):
        info["source_sha256"][path] = archive.digest(archive.ROOT / path)
    states, labels, lengths = collect(seed, robot)
    split = sum(lengths[:TRAIN_TRIALS])
    held = states[split:]
    np.savez(folder / "held.npz", obs=held, actions=labels[split:])
    first, student, curve = learn(states, labels, split, seed, epochs, robot)
    with (folder / "loss.csv").open("x") as out:
        writer = csv.writer(out)
        writer.writerow(["epoch", "train_rmse", "validation_rmse"])
        writer.writerows(curve)
    parity = {
        k: export(model, folder, k, held, robot)
        for k, model in [("first", first), ("student", student)]
    }
    print(f"学生网络的 ONNX 最大动作误差 {parity['student']['max_abs']:.3g}。使用独立 PhysX 复测。")
    data = {
        "id": folder.name,
        "robot": robot,
        "axes": spec.axes,
        "observations": spec.observations,
        "actions": spec.actions,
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
    subprocess.run([sys.executable, "-u", "-m", "isaac.transfer", str(folder), robot], check=True)
    cases = json.loads((folder / "suite.json").read_text())
    walks = json.loads((folder / "walk.json").read_text())
    for key in ("first", "student"):
        walk_trace(folder, key, walks[key], robot_key=robot)
    validation = folder / "validation"
    validation.mkdir()
    info.update(
        policy=f"本地学生 · {folder.name}", deployed_sha256=archive.digest(folder / "student.onnx")
    )
    regression.save(validation, {"physx": cases}, info, robot)
    scores = regression.check(validation, robot)
    if archive.digest(spec.assets / spec.weights) != info["assets_sha256"][spec.weights]:
        raise ValueError("训练过程中专家策略文件发生变化")
    view = trained.document(data, walks, scores)
    (folder / "report.html").write_text(trained.page(view, offline=True))
    checks = {p.name: archive.digest(p) for p in folder.iterdir() if p.is_file()}
    save(
        folder / "manifest.json",
        {"version": 2, "robot": robot, "id": folder.name, "environment": info, "sha256": checks},
    )
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__, prog="./sim imitate")
    parser.add_argument("--epochs", default=100, type=int, help="拟合轮次，默认 100")
    parser.add_argument("--seed", default=42, type=int, help="采样与网络初始化种子")
    add_robot(parser)
    args = parser.parse_args()
    if args.epochs < 1 or args.seed < 0 or args.seed >= 2**32:
        parser.error("轮次至少为 1，种子范围为 0 至 4294967295")
    try:
        spec = get_robot(args.robot)
        spec.validate("physx", student=True)
        spec.check_assets()
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    folder = trained.store_for(args.robot) / (
        datetime.now().strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(3)
    )
    try:
        folder.mkdir(parents=True)
        print("本次训练", folder.name, "· 官方策略只用于提供动作标签")
        scores = fit(folder, args.seed, args.epochs, args.robot)
        print("训练报告", folder / "report.html")
        print("跨仿真报告", folder / "validation/report.html")
        print(f"使用本次训练的策略  ./sim walk --robot {args.robot} --policy {folder.name}")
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
