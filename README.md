# G1 人形机器人实验室

用宇树 G1 学习运动控制、物理仿真和强化学习。所有指令只发给模拟器，不连接真机。

在 Linux x86-64 上安装 [uv](https://docs.astral.sh/uv/)，然后在仓库根目录运行

```bash
./sim setup
./sim check
./sim view
```

在窗口内用 W/S 前进或后退，A/D 侧移，Q/E 转弯，X 站定，R 重置。鼠标左键旋转，滚轮缩放。没有显示器时可以直接运行 `./sim walk --speed 0.5`。

## 第一个实验

```bash
./sim walk --speed 0 --seconds 2
./sim walk --passive --seconds 2
./sim walk --speed 0.5 --seconds 6 --csv runs/walk.csv
```

对比前两次的最低骨盆高度，再看第三次结果。第一条命令让策略主动保持平衡，第二条撤去全部电机力矩。最后一次的目标速度乘以时间等于 3 米，实际位移还受起步过程、摆动与跟踪误差影响。

## 可选环境

- `./sim setup-ros` 下载固定摘要的 ROS 2 Jazzy 官方镜像。执行 `./sim ros-check` 验证双向通信，需要 Docker。
- `./sim setup-lab` 单独安装 Isaac Lab 3、Newton 和 CPU 版 PyTorch。执行 `./sim train g1 3` 或 `./sim train cartpole 10`，首次运行需要联网加载 NVIDIA 资产。用 `./sim tensorboard` 查看训练曲线。
- 内置训练任务与行走演示是两组独立实验。Isaac Lab 默认 G1 任务为 37 维动作，演示策略为 29 维动作，不能直接互换权重。少量迭代只验证训练流程。
- [Isaac Sim](https://docs.isaacsim.omniverse.nvidia.com/latest/installation/requirements.html) 有独立的 RTX 硬件要求。CPU 训练通过 [Isaac Lab 3](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/isaaclab/installation.html) 的 Newton 后端运行。

## 资源来源

[宇树 G1 模型](https://github.com/unitreerobotics/unitree_mujoco/tree/1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d/unitree_robots/g1) 来自 unitree_mujoco（BSD-3-Clause）。[速度策略及配置](https://github.com/unitreerobotics/unitree_rl_lab/tree/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/deploy/robots/g1_29dof/config/policy/velocity/v0) 来自 unitree_rl_lab（仓库使用 Apache-2.0）。资源按提交号和 SHA-256 校验，下载到 `.local/unitree/`，许可证一并保存。依赖环境、权重、日志和个人实验输出不入库。
