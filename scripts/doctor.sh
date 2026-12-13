#!/usr/bin/env bash
# 仅读取环境信息，不安装软件，不修改显卡驱动。
set -eu
printf '主机         %s %s\n' "$(uname -s)" "$(uname -m)"
for tool in uv docker; do
    if command -v "$tool" >/dev/null; then
        printf '%-12s %s\n' "$tool" "$("$tool" --version 2>/dev/null | head -1 || true)"
    else
        printf '%-12s 未找到\n' "$tool"
    fi
done
if command -v ffmpeg >/dev/null; then ffmpeg -version | head -1; fi
if [[ -x .venv/bin/python ]]; then
    .venv/bin/python -c 'from importlib.metadata import version; print("MuJoCo",version("mujoco"),"· ONNX Runtime",version("onnxruntime"))'
    .venv/bin/python scripts/assets.py --offline || true
else
    echo '运行 ./sim setup 准备 MuJoCo 和各机型资源。'
fi
if command -v docker >/dev/null && docker image inspect "$(cat ros2/image.lock)" &>/dev/null; then
    echo 'ROS 2 Jazzy 镜像已就绪。用 ./sim ros-check 验证消息往返。'
else
    echo '未能读取 ROS 2 镜像。确认 Docker 正常后运行 ./sim setup-ros。'
fi
if [[ -x .local/isaac-venv/bin/isaaclab ]]; then
    .local/isaac-venv/bin/python scripts/assets.py --isaac --offline || true
    .local/isaac-venv/bin/python -c 'from importlib.metadata import version; print("Isaac Lab",version("isaaclab"),"· PyTorch",version("torch"))'
else
    echo '可选 CPU 训练环境需要 ./sim setup-lab。'
fi
if command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv; then
    echo '对照 docs/isaac-sim.md 核对 RTX 能力、显存、驱动和系统支持。'
else
    echo '没有可用的 NVIDIA 驱动或设备。可用 CPU 学习，完整 Isaac Sim 需要兼容的 RTX 设备。'
fi
