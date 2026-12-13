"""用已校验的原版 TorchScript 验证同一观测下的 NumPy 推理结果。仅用于可选离线复核。"""

import argparse
import io

import numpy as np
import torch

from lab.robot import STOP, Robot
from robots.network import verified_bytes


def verify_network(robot):
    """只允许校验过的上游文件，比较同一批观测下的动作，避免轨迹误差积累。"""
    spec = robot.spec
    data = verified_bytes(spec)
    torch.set_num_threads(1)
    reference = torch.jit.load(io.BytesIO(data), map_location="cpu").eval()
    errors = []
    with torch.inference_mode():
        for cmd in (STOP, (0.5, 0, 0), (-0.6, 0, 0), (0, 0.5, 0), (0, 0, -0.5)):
            robot.reset()
            for _ in range(100):
                robot.step(cmd)
                obs = torch.from_numpy(robot.policy.observation)
                expected = reference(obs[None, :]).numpy().reshape(spec.actions)
                diff = np.abs(robot.policy.predict(robot.policy.observation) - expected)
                if not np.isfinite(diff).all() or diff.max() > 1e-5:
                    raise ValueError(f"第 {len(errors) + 1} 帧与上游推理结果不符")
                errors.append(diff)
    print(
        f"{spec.label} · {len(errors)} 帧 × {spec.actions} 个动作，与 TorchScript 最大绝对差 {np.max(errors):.3g}，平均差 {np.mean(errors):.3g}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", choices=("t1", "n1"), required=True)
    verify_network(Robot(robot=parser.parse_args().robot))
