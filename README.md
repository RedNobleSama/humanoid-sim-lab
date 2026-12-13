# G1 人形机器人实验室

让宇树 G1 在本地走 6 秒，读出关节角度，再用同一份策略比较 MuJoCo 和 PhysX。网页、控制器和仿真都运行在本机，项目不连接真机。

**第一次使用** · [分步教程与练习答案](docs/lessons.md) · [第一段可以修改的 Python](examples/first_walk.py) · [完整 Isaac Sim 的硬件与安装](docs/isaac-sim.md)

**项目进展** · 十课可在 CPU 上完成，21 项已验证。完整 Isaac Sim 与 RTX 相机待在兼容设备上验证。

[开发计划与优先级](docs/roadmap.md) · [开发记录与复测结果](docs/development.md)

## 从这里开始

面向 Linux x86-64。需要 Git、[uv](https://docs.astral.sh/uv/) 和能访问 GitHub 的网络。网页和视频用 EGL，原生窗口用 GLFW，导出 MP4 还需要 FFmpeg 与 libx264。首次安装由 uv 准备 Python 3.12。

```bash
git clone https://github.com/RedNobleSama/humanoid-sim-lab.git
cd humanoid-sim-lab
./sim setup
./sim check
./sim start
```

已经装好时，在项目根目录运行 `./sim start` 即可。打开 [本机实验台](http://127.0.0.1:8929/)，点 **开始实验**。6 秒后它自动暂停。看看实际位移，再点实验卡片的右箭头，观察撤去电机力矩后发生的变化。

- 键盘用 W / S 前后移动，A / D 侧移，Q / E 转弯，X 站定，空格暂停，R 重置。运动指令持续生效，按一次即可。
- 用 Ctrl+C 退出前台服务。支持用户级 systemd 时可用 `./sim serve` 临时后台运行，用 `./sim stop` 停止。后台服务存在时，`./sim start` 会复用它。不会设置开机启动。
- 没有图形会话也能执行 `./sim lesson`。若要自由旋转视角，执行 `./sim view` 打开 MuJoCo 原生窗口。
- `./sim doctor` 检查本机依赖，`./sim help` 列出命令。每个服务只监听回环地址。多个标签页共享一台仿真机器人。

## 同一实验台，切换动力学

完成 `./sim setup-lab` 后，启动时选择物理后端。旧版 CPU 环境更新后再执行一次该安装命令，补齐交互界面依赖。每个独立后端首次运行时需要编译，启动可能超过一分钟。

| 物理后端 | 启动命令 | 默认入口 |
| --- | --- | --- |
| MuJoCo | `./sim start` | [8929](http://127.0.0.1:8929/) |
| 独立 PhysX | `./sim start --backend physx` | [8934](http://127.0.0.1:8934/) |
| Newton / MJWarp | `./sim start --backend newton` | [8935](http://127.0.0.1:8935/) |

三种环境各自计算运动，网页统一使用 MuJoCo 的 29 轴模型显示。点「开始实验」，记下 6 s 时的 X 和 Y。换成 `./sim ros --backend physx` 可在 [8930](http://127.0.0.1:8930/) 观察 ROS 2 接管，具体步骤见[第十课](docs/lessons.md#lesson-10)。使用 ROS 2 需要 Docker 和 `./sim setup-ros`。

## 查看实验分析与开发进度

在实验台顶部打开[实验分析](http://127.0.0.1:8929/study)。切换 0.20 与 0.25 m/s 看低速响应，再选「站立与力矩」比较 Kp 减半和全部撤力。十组实验用新的仿真实例采集，可以拖动时间轴查看每个控制周期的读数。

[开发计划](http://127.0.0.1:8929/plan) 可以按状态筛选，也可以搜索任务和验收标准。[开发记录](http://127.0.0.1:8929/log) 保留已完成的任务编号、相关代码、复测命令与限制。首次克隆或从旧版本更新后，先运行 `./sim setup` 安装依赖。

```bash
./sim plan
./sim plan --all --html runs/handbook.html
./sim study --csv runs/study.csv --html runs/study.html
```

两份 HTML 都可以离线打开。实验数据和导出的手册保存在本机，重复导出时换一个新文件名。

## 保存一次可复测的实验

```bash
./sim record walk --speed 0.5 --seconds 6
./sim records
./sim repeat latest
```

第一条会在 `runs/experiments/` 创建带编号的记录，保存参数、Git 状态、模型摘要、依赖版本和 CSV。复测会创建新记录并显示差值，原记录保持不变。也可以运行 `./sim record study` 或 `./sim record compare --backend physx`。完整说明见[开发记录](docs/development.md)。

## 看清 G1 的每一步

打开[轨迹回放](http://127.0.0.1:8929/replay#walk)。点 **左脚卸载** 和 **左脚再受力**，拖动画面旋转视角。选「全部 29 轴」查看同一帧的关节实测、目标与力矩。站立、前进、撤力三个教学样例独立计算。用右上角的归档菜单打开自己的记录。

```bash
./sim record walk --speed 0.5 --seconds 6
./sim replay latest --at 1
./sim replay latest --last --joint left_knee_joint
./sim replay latest --html runs/replay-01.html
```

`replay` 只读上次采样，`repeat` 重新计算。每次导出请换新文件名。离线回放包含 G1 网格和模型许可，保存在本机。旧版记录没有基座朝向，仍可查看平面轨迹和关节角。详见[第三课](docs/lessons.md#lesson-3)。

## 训练自己的 29 轴策略

已经完成 `./sim setup` 和 `./sim setup-lab` 后，可以在 CPU 上运行下面三条命令。

```bash
./sim imitate
./sim walk --policy student
./sim start --policy student --port 8932
```

第一条用专家示范训练一个独立的学生网络，导出 ONNX 后在 MuJoCo 和独立 PhysX 复测。第二条让学生走 6 秒，第三条在另一个端口打开学生策略实验台。默认实验台继续使用宇树原策略。实际训练数据和权重保留在本机。

[查看本地训练报告](http://127.0.0.1:8929/training) · [第一轮三维回放](http://127.0.0.1:8929/replay#first) · [最终步态](http://127.0.0.1:8929/replay#student) · [第八课](docs/lessons.md#lesson-8)

有本地学生策略后，运行 `./sim stress`。打开[扰动实验](http://127.0.0.1:8929/stress)，选择「关节目标晚 40 ms」，分别回放两条轨迹。用 `./sim stress --repeat latest --case act40` 可以重跑同一组初态。详见[第九课](docs/lessons.md#lesson-9)。

## 一次只学一件事

| 想弄懂的问题 | 首次准备 | 每次运行 |
| --- | --- | --- |
| 速度指令如何变成实际位移 | `./sim setup` | `./sim lesson` |
| 去掉关节力矩会发生什么 | 同上 | `./sim walk --passive --seconds 1` |
| 如何从 ROS 2 发送命令、读回里程计 | Docker 与 `./sim setup-ros` | `./sim ros-check` 或 `./sim ros` |
| 如何用里程计反馈走到 2 米处 | Docker 与 `./sim setup-ros` | `./sim ros-goal --html runs/goal.html`、`./sim ros-goal --check-loss` |
| 怎样让同一 ROS 2 节点切换仿真 | `./sim setup-ros` 与 `./sim setup-lab` | `./sim ros-check --backend physx`、`./sim ros-goal --backend newton`，见[第十课](docs/lessons.md#lesson-10) |
| 同一策略放进另一套物理引擎会怎样 | `./sim setup-lab` | `./sim compare --html runs/paths.html` |
| 改动后怎么检查步态有没有退化 | 同上 | `./sim regress --backend both`，查看[跨仿真报告](http://127.0.0.1:8929/regress) |
| 如何从零更新一个策略 | 同上 | `./sim train cartpole 150` 与 `./sim tensorboard` |
| 继续训练后效果更好吗 | 刚训练过倒立摆 | `./sim cartpole --extra 50`，打开输出的 `report.html` |
| 如何验证 G1 的 PPO 训练流程 | `./sim setup-lab` | `./sim train g1 3` |
| 网页与训练时的 29 个动作怎样对齐 | `./sim setup` | `./sim gait` 和[第七课](docs/lessons.md#lesson-7) |

本仓库的 ROS 2 Jazzy 在隔离容器内使用本地通信。Isaac Lab 3.0.0 在单独的 CPU 虚拟环境中提供 Newton / MJWarp 和独立的 OVPhysX。它们可在没有 NVIDIA GPU 的机器上进行这些小实验。完整 Isaac Sim 6.2 的 Kit、RTX 渲染和传感器工作流需要[兼容硬件](https://docs.isaacsim.omniverse.nvidia.com/latest/installation/requirements.html)。

## 实验边界

网页行走默认使用宇树公开的 **29 轴预训练策略**。`./sim compare` 将它分别接到 MuJoCo 与 Isaac Lab 的物理反馈上。以 0.5 m/s 走 6 秒的一次参考运行中，MuJoCo 与独立 PhysX 的末端 X 分别为 2.761 m 和 2.722 m，Y 分别为 −0.166 m 和 +0.140 m。只比较前进距离会漏掉横向偏差。不同机器和软件版本的浮点结果可能变化。

内置训练任务 `Isaac-Velocity-Flat-G1` 接收 123 维观测，输出 37 个动作。网页策略接收 480 维观测，输出 29 个动作。训练所得检查点不能直接替换网页的 ONNX，3 轮训练只用于验证流程。

## 代码与资源

- [控制循环](lab/robot.py) 从状态得到观测，调用[速度策略](lab/policy.py)，每次推理之间做 10 次物理计算。[网页服务](lab/web.py) 负责收发图像、动作和读数。
- [ROS 2 节点](ros2/bridge.py) 与[宿主侧桥接](lab/ros.py) 传输速度与传感器数据。[定距控制器](ros2/distance.py) 使用同一套里程计与速度话题。[独立物理后端](isaac/drive.py) 按关节名对齐，供 ROS 2 和[跨仿真脚本](isaac/compare.py)共用。
- [G1 模型](https://github.com/unitreerobotics/unitree_mujoco/tree/1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d/unitree_robots/g1) 来自 unitree_mujoco（BSD-3-Clause）。[速度策略与配置](https://github.com/unitreerobotics/unitree_rl_lab/tree/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/deploy/robots/g1_29dof/config/policy/velocity/v0) 来自 unitree_rl_lab（仓库为 Apache-2.0）。下载脚本按[提交号和 SHA-256](scripts/assets.lock.json) 校验，许可证随资源保存在 `.local/unitree/`。
- [Isaac Lab](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/isaaclab/installation.html) 示例使用 NVIDIA 官方 6.2 资产源内的 G1、倒立摆和地面。`./sim setup-lab` 按[校验清单](isaac/assets.lock.json) 下载到 `.local/isaac-assets/`。第三方资产各自遵循上游的使用条款。
- Git 只跟踪代码、文档、配置与锁文件。虚拟环境、模型、权重、训练日志、CSV、录像等留在本机。
