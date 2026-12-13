"""从本地倒立摆检查点恢复 PPO，用固定初始状态独立评估各个策略。"""

import argparse
import copy
import math
import re
import secrets
import sys
from contextlib import redirect_stdout
from datetime import datetime
from importlib import metadata
from pathlib import Path

from lab import archive

from . import episodes

BASE = archive.ROOT / "logs/rsl_rl/cartpole_direct"
STORE = archive.ROOT / "runs/cartpole"
FILE = re.compile(r"model_(0|[1-9]\d*)\.pt")
SEED = 42


def local_checkpoint(name):
    root = BASE.resolve()
    if name == "latest":
        files = [
            f
            for f in BASE.glob("*/model_*.pt")
            if FILE.fullmatch(f.name)
            and f.is_file()
            and not f.is_symlink()
            and f.resolve().parent.parent == root
        ]
        if not files:
            raise ValueError("没有本地倒立摆检查点，请先执行 ./sim train cartpole 150")
        path = max(files, key=lambda f: (f.stat().st_mtime_ns, int(f.stem.split("_")[1])))
    else:
        path = Path(name)
    if (
        path.is_symlink()
        or path.resolve().parent.parent != root
        or not path.is_file()
        or not FILE.fullmatch(path.name)
    ):
        raise ValueError("请选择 logs/rsl_rl/cartpole_direct 下自己训练所得的 model_数字.pt")
    return path.resolve()


def adam_steps(weights):
    steps = {int(item["step"]) for item in weights["optimizer_state_dict"]["state"].values()}
    if len(steps) != 1 or min(steps) < 1:
        raise ValueError("无法确认 Adam 更新计数")
    return steps.pop()


def read_state(path):
    import torch

    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["iter"] != int(FILE.fullmatch(path.name)[1]):
        raise ValueError("检查点文件名与内部迭代编号不符")
    adam_steps(state)
    return state


def policy_trials(env, policy, iterations):
    import torch

    trials = []
    with torch.inference_mode():
        for seed in episodes.SEEDS:
            env.unwrapped.reset(seed=seed)
            obs = env.get_observations()
            history, ends, failures = [], [], []
            remaining = torch.ones(env.num_envs, dtype=torch.bool)
            for _ in range(episodes.LIMIT):
                before = obs["policy"].clone()
                action = policy(obs)
                force = action * env.unwrapped.cfg.action_scale
                obs, reward, done, _ = env.step(action)
                history.append(torch.cat((before, force, reward.unsqueeze(-1)), dim=1))
                ends.append(done.bool().clone())
                failures.append(env.unwrapped.reset_terminated.clone())
                remaining &= ~ends[-1]
                if not remaining.any():
                    break
            trials.extend(
                episodes.first_episodes(
                    seed, *(torch.stack(x).numpy() for x in (history, ends, failures))
                )
            )
    return iterations, trials


def experiment(checkpoint, extra, folder, name, progress):
    from isaaclab_rl.rsl_rl import (
        RslRlVecEnvWrapper,
        check_rsl_rl_version,
        create_rsl_rl_runner,
        handle_deprecated_rsl_rl_cfg,
    )
    from isaaclab_tasks.core.cartpole.agents.rsl_rl_ppo_cfg import CartpoleDirectPPORunnerCfg
    from isaaclab_tasks.core.cartpole.cartpole_common import CartpolePhysicsCfg
    from isaaclab_tasks.core.cartpole.cartpole_direct_env import CartpoleEnv
    from isaaclab_tasks.core.cartpole.cartpole_direct_env_cfg import CartpoleEnvCfg

    state = read_state(checkpoint)
    start = state["iter"] + 1
    cfg = CartpoleEnvCfg()
    cfg.sim.physics = CartpolePhysicsCfg().newton_mjwarp
    cfg.scene.num_envs = episodes.COUNT
    cfg.sim.device = "cpu"
    cfg.seed = SEED
    ppo = CartpoleDirectPPORunnerCfg()
    ppo.device = "cpu"
    ppo.seed = SEED
    ppo = handle_deprecated_rsl_rl_cfg(ppo, check_rsl_rl_version())
    ppo.obs_groups = {"actor": ["policy"], "critic": ["policy"]}
    train_dir = BASE / name
    info = {
        "backend": "newton_mjwarp",
        "seed": SEED,
        "commit": archive.git("rev-parse", "HEAD"),
        "dirty": bool(archive.git("status", "--porcelain")),
        "extra": extra,
        "versions": {
            k: metadata.version(k)
            for k in ("isaaclab", "rsl-rl-lib", "torch", "newton", "mujoco-warp")
        },
        "source": str(checkpoint.relative_to(archive.ROOT)),
        "sha256": archive.digest(checkpoint),
        "adam_before": adam_steps(state),
    }
    env = RslRlVecEnvWrapper(CartpoleEnv(cfg=cfg))
    try:
        if env.max_episode_length != episodes.LIMIT or not math.isclose(
            env.unwrapped.step_dt * episodes.HZ, 1
        ):
            raise ValueError("任务时长或控制频率已改变，请复核评估协议")
        if extra:
            train_dir.mkdir(exist_ok=False)
        runner = create_rsl_rl_runner(env, ppo, log_dir=str(train_dir) if extra else None)
        policies = [(0, copy.deepcopy(runner.get_inference_policy("cpu")))]
        if not runner.alg.load(state, None, True):
            raise ValueError("无法恢复 PPO")
        # RSL-RL 5 的自适应 KL 调度另存学习率。恢复优化器后也需同步这个值。
        runner.alg.learning_rate = runner.alg.optimizer.param_groups[0]["lr"]
        info["lr_before"] = runner.alg.learning_rate
        runner.current_learning_iteration = start
        policies.append((start, copy.deepcopy(runner.get_inference_policy("cpu"))))
        if extra:
            progress(f"从第 {start} 轮恢复，再训练 {extra} 轮。")
            env.unwrapped.reset(seed=SEED)
            runner.learn(num_learning_iterations=extra, init_at_random_ep_len=True)
            result = train_dir / f"model_{start + extra - 1}.pt"
            saved = read_state(result)
            actual = adam_steps(saved)
            per_update = ppo.algorithm.num_learning_epochs * ppo.algorithm.num_mini_batches
            if actual != info["adam_before"] + extra * per_update:
                raise ValueError("Adam 的累计更新次数不符")
            if not runner.alg.load(saved, None, True):
                raise ValueError("新检查点未能重新加载")
            info.update(
                resumed=str(result.relative_to(archive.ROOT)),
                resumed_sha256=archive.digest(result),
                adam_after=actual,
                lr_after=runner.alg.optimizer.param_groups[0]["lr"],
            )
            progress(f"新检查点  {info['resumed']}，Adam 更新 {info['adam_before']} → {actual}")
            policies.append((start + extra, runner.get_inference_policy("cpu")))
        if archive.digest(checkpoint) != info["sha256"]:
            raise ValueError("原始检查点发生变化，请核对")
        results = []
        for iterations, policy in policies:
            progress(
                f"独立评估 {iterations:>3} 轮策略，{len(episodes.SEEDS)} 组种子 × {episodes.COUNT} 个初始状态"
            )
            results.append(policy_trials(env, policy, iterations))
        return episodes.save_evaluation(folder, results, info)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, prog="./sim cartpole")
    parser.add_argument(
        "--checkpoint", default="latest", help="本地训练检查点，默认按修改时间选择最新文件"
    )
    parser.add_argument("--extra", type=int, default=0, help="继续训练轮数，默认 0 只评估")
    parser.add_argument("--out", type=Path, help="新的报告目录，默认 runs/cartpole 下按时间创建")
    args = parser.parse_args()
    if args.extra < 0:
        parser.error("--extra 必须为非负整数")
    try:
        checkpoint = local_checkpoint(args.checkpoint)
        name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + "_resume_" + secrets.token_hex(3)
        folder = args.out or STORE / name
        if folder.exists():
            raise ValueError("报告目录已存在，请换一个名称")
        folder.mkdir(parents=True)
        print("原始检查点 ", checkpoint.relative_to(archive.ROOT), flush=True)
        out = sys.stdout
        with (folder / "run.log").open("x") as log, redirect_stdout(log):
            stats = experiment(
                checkpoint, args.extra, folder, name, lambda s: print(s, file=out, flush=True)
            )
        print("训练轮数    回报（均值 ± 标准差）      回合步数           未越界    直立占比")
        for s in stats:
            score, n = s["return"], s["steps"]
            print(
                f"{s['iterations']:>6}    {score['mean']:>8.4f} ± {score['std']:.4f}    "
                f"{n['mean']:>6.1f} ± {n['std']:<5.1f}    {s['completed']:>2}/{s['episodes']}    {s['upright']['mean']:.2%}"
            )
        print("离线报告 ", folder / "report.html")
    except (OSError, KeyError, RuntimeError, ValueError) as e:
        parser.exit(2, f"评估未完成。{e}\n")


if __name__ == "__main__":
    main()
