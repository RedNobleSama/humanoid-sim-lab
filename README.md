# 多品牌人形机器人仿真实验平台

让傅利叶 N1 的左髋转动 20°，观察实际角度怎样追上目标。也可以从宇树 G1、加速进化 T1 和 N1 中任选两台，发出同一条前进指令，看看它们在第 6 秒走了多远。还可以固定一台机器人，换物理引擎，或者用 ROS 2 的里程计反馈让它停在 2 米处。网页、策略和仿真都在本机运行，项目不连接真机。

[机型手册](docs/robots.md) · [十六课教程与练习答案](docs/lessons.md) · [可修改的 Python 示例](examples/first_walk.py) · [开发计划](docs/roadmap.md) · [开发记录与复测结果](docs/development.md)

| 已接入的机型 | 启动命令 | 接入的控制器 | 默认网址 |
| --- | --- | --- | --- |
| 傅利叶 N1 | `./sim start --robot n1` | 23 轴，13 维动作，双臂十轴保持初始角 | [8939](http://127.0.0.1:8939/) |
| 加速进化 T1 | `./sim start --robot t1` | 23 轴，21 维动作，头部两轴保持零位 | [8936](http://127.0.0.1:8936/) |
| 宇树 G1 | `./sim start --robot g1` | 29 轴，29 维动作 | [8929](http://127.0.0.1:8929/) |

三款机型都支持 MuJoCo、Isaac Lab 独立 PhysX 与 Newton / MJWarp、ROS 2 Jazzy 和跨仿真回归。三款都可以**训练自己的步态策略，对照官方策略，回放失去平衡的过程**。 完整 Isaac Sim、Kit 与 RTX 相机待在[兼容设备](docs/isaac-sim.md)验证。

## 从这里开始

面向 Linux x86-64。需要 Git、Bash、Python 3.10 以上的系统解释器（读取机型清单）、[uv](https://docs.astral.sh/uv/) 和能访问 GitHub 的网络。uv 准备项目用的 Python 3.12。网页和视频用 EGL，原生窗口用 GLFW，导出 MP4 还需要 FFmpeg 与 libx264。

```bash
git clone https://github.com/RedNobleSama/humanoid-sim-lab.git
cd humanoid-sim-lab
./sim robots
./sim setup
./sim check
./sim start --robot t1
```

从旧版更新时，在项目目录运行 `git pull --ff-only` 和 `./sim setup`，重启原有服务。只想准备一款机型时运行 `./sim setup --robot t1` 和 `./sim check --robot t1`。旧命令 `./sim start` 继续使用 G1。

1. 在 [T1 实验台](http://127.0.0.1:8936/) 点 **开始实验**。6 秒后自动暂停。记下 X 位移，再点上方的 **宇树 G1** 做一遍。
2. 打开[双机对照](http://127.0.0.1:8936/matchup)，将 0.50 m/s 改成 0.30 m/s。观察两款机型的左膝和前进距离，按[第十一课](docs/lessons.md#lesson-11)核对读数。
3. 用 W / S 前后移动，A / D 侧移，Q / E 转弯，X 站定，空格暂停，R 重置。运动指令持续生效。切到实验 02 可观察撤去电机力矩后的变化。

一个 MuJoCo 官方策略服务就可以切换所有已安装机型。各机型独立保留状态，同一服务、同一机型的多个标签页共享控制。新克隆的项目默认只监听本机。Ctrl+C 退出前台。用户级 systemd 环境也可用 `./sim serve --robot t1` 临时后台运行，用 `./sim stop --robot t1` 停止。`./sim start --robot t1` 会复用该后台服务，不设置开机启动。

没有图形会话也可以运行以下命令，导出的 HTML 可离线打开。`./sim doctor` 检查本机依赖，`./sim help` 列出命令。

```bash
./sim lesson --robot t1
./sim matchup --html runs/pair.html --csv runs/pair.csv
./sim record walk --robot t1 --speed 0.5
./sim replay latest --robot t1 --at 1 --joint left_hip_pitch_joint --html runs/hip.html
```

## 在手机或另一台电脑上打开实验台

**请只在可信网络中开启。** 实验台没有登录验证，采用明文 HTTP。所有能连到端口的设备都能查看网页中的实验记录、操作仿真。同一服务、同一机型的控制会互相影响。

1. 在仿真主机的项目目录执行 `./sim web-host 0.0.0.0`，允许所有 IPv4 网卡接收连接。已经运行的后台实验台会重启，内存中的姿态和计时会重置，已导出的文件保留。前台服务需要手动重启。还没有服务时，执行 `./sim serve --robot t1` 或 `./sim start --robot t1`。
2. 在主机上运行 `ip -br -4 addr`，查找连接该网络的无线或有线网卡的 IPv4 地址，去掉末尾的 `/24` 等前缀长度。比如地址为 `192.0.2.10`，就在另一台设备打开 `http://192.0.2.10:8936/`。替换为主机的实际地址。G1 用端口 `8929`，N1 用 `8939`。`0.0.0.0` 用于监听，远端设备上的 `127.0.0.1` 指向设备自己。
3. 打开页面后确认显示「仿真已连接」和实时画面。用 `./sim web-host` 查看设置，用 `./sim web-host 127.0.0.1` 恢复仅本机访问。单独启动的前台服务仍需手动重启。

设置只写入本工作目录的 `.local/web-host`，不随 Git 同步。`./sim start`、`./sim serve` 和 `./sim ros` 的网页使用它。只想临时开放一个前台会话时，保留原来的本机设置，执行 `./sim start --robot t1 --port 8931 --host 0.0.0.0`，用完按 Ctrl+C。浏览器需要直接访问主机 IPv4 和对应端口。项目不会修改防火墙、路由器、ROS 2 通信范围或 TensorBoard 的监听地址。

## 从 N1 左髋开始

在 [N1 关节实验](http://127.0.0.1:8939/joint?robot=n1)查看第 1 秒，点「保持段」查看第 2 秒，再把 Kp 倍率改为 0.6，点「重新仿真」。这个实验固定基座，关闭重力和碰撞。打开[第十二课](docs/lessons.md#lesson-12)核对目标、角度和力矩。服务未启动时，先运行 `./sim start --robot n1`。

```bash
./sim joint --robot n1 --degrees 20 --csv runs/n1-hip.csv --html runs/n1-hip.html
./sim joint --replay runs/n1-hip.csv
./sim gait --robot n1
./sim matchup --robots t1 n1 --html runs/t1-n1.html
./sim ros-goal --robot n1 --html runs/n1-goal.html
```

前四条只需要基础环境和所选机型。最后一条还需要 Docker 和 `./sim setup-ros`。关节 CSV 由 `joint --replay` 读取，行走和定距 CSV 由 `replay` 读取。

## 同一实验台，切换动力学

`./sim matchup` 在同一个 MuJoCo 版本下比较两款机型及各自的策略。`./sim compare --robot t1` 将同一台 T1 和同一份策略分别放到 MuJoCo 与独立 PhysX 中。改用 Newton 可以加 `--backend newton`。

独立后端需要 `./sim setup-lab`，首次编译可能超过一分钟。运行时用 `--robot` 选机型，`--backend` 选物理引擎。

| 物理后端 | T1 命令 | T1 端口 | G1 端口 | N1 端口 |
| --- | --- | --- | --- | --- |
| MuJoCo | `./sim start --robot t1` | [8936](http://127.0.0.1:8936/) | [8929](http://127.0.0.1:8929/) | [8939](http://127.0.0.1:8939/) |
| 独立 PhysX | `./sim start --robot t1 --backend physx` | [8937](http://127.0.0.1:8937/) | [8934](http://127.0.0.1:8934/) | [8940](http://127.0.0.1:8940/) |
| Newton / MJWarp | `./sim start --robot t1 --backend newton` | [8938](http://127.0.0.1:8938/) | [8935](http://127.0.0.1:8935/) | [8941](http://127.0.0.1:8941/) |

三种环境各自计算运动，网页统一用对应机型的 MuJoCo 网格显示。ROS 2 需要 Docker 和 `./sim setup-ros`。用 `./sim ros-check --robot t1` 检查话题和停车，用 `./sim ros-goal --robot t1` 运行 2 米实验，或用 `./sim ros --robot t1 --backend physx` 在 [8930](http://127.0.0.1:8930/) 观察 ROS 2 接管。见[机型手册](docs/robots.md)。

## 查看实验分析与开发进度

以下示例默认使用 G1。`study`、`record`、`walk`、`replay`、`view` 和 ROS 2 实验也可以加 `--robot t1` 或 `--robot n1`。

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

## 训练 T1 的 21 维学生策略

完成 `./sim setup-lab` 后依次执行。第一条生成[官方策略的跨仿真报告](http://127.0.0.1:8936/regress?robot=t1)，第二条生成[训练报告](http://127.0.0.1:8936/training?robot=t1)。复测自己的策略时加 `--policy student`。不要把不同机型的 ONNX 文件混用。

```bash
./sim regress --robot t1 --backend both
./sim imitate --robot t1 --epochs 100 --seed 42
./sim replay first --robot t1 --html runs/t1-first.html
./sim walk --robot t1 --policy student
./sim compare --robot t1 --policy student --backend physx
```

参照[第十三课](docs/lessons.md#lesson-13)定位回归误差，再用[第十四课](docs/lessons.md#lesson-14)对照学生第一轮与最后一轮。训练仅使用本机仿真轨迹。

## N1 学生策略和三机型扰动实验

训练 N1 时用独立的 960 维观测、13 维动作与双臂位置保持。完成 `./sim setup-lab` 后运行以下命令。已有训练和扰动报告时，可以直接打开 [N1 训练](http://127.0.0.1:8939/training?robot=n1)、[N1 扰动](http://127.0.0.1:8939/stress?robot=n1)或 [T1 扰动](http://127.0.0.1:8936/stress?robot=t1)。

```bash
./sim imitate --robot n1 --seed 42 --epochs 100
./sim stress --robot n1
./sim stress --robot n1 --verify latest
./sim stress --robot n1 --repeat latest --case act40
./sim replay stress-act40-student --robot n1 --at 0.90 --html runs/n1-delay.html
```

[第十五课](docs/lessons.md#lesson-15)讲解训练与验证。[第十六课](docs/lessons.md#lesson-16)对照同样的 40 ms 延迟。在回放里先点「首次异常」，再点「首次跌倒」，用左右方向键每次前进或后退 20 ms。每个机型单独保存 256 条试验记录和 32 条代表轨迹，旧版 G1 的 208 条记录仍可复核。

## 训练自己的 G1 29 轴策略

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

省略机型时网页使用宇树公开的 **29 轴预训练策略**。`./sim compare` 将它分别接到 MuJoCo 与 Isaac Lab 的物理反馈上。以 0.5 m/s 走 6 秒的一次参考运行中，MuJoCo 与独立 PhysX 的末端 X 分别为 2.761 m 和 2.722 m，Y 分别为 −0.166 m 和 +0.140 m。只比较前进距离会漏掉横向偏差。不同机器和软件版本的浮点结果可能变化。

内置训练任务 `Isaac-Velocity-Flat-G1` 接收 123 维观测，输出 37 个动作。网页策略接收 480 维观测，输出 29 个动作。训练所得检查点不能直接替换网页的 ONNX，3 轮训练只用于验证流程。

## 代码与资源

- [控制循环](lab/robot.py) 按[机型注册表](robots/__init__.py)选择 [G1 速度策略](lab/policy.py)、[T1 速度策略](robots/booster_t1/policy.py) 或 [N1 速度策略](robots/fourier_n1/policy.py)，每次推理之间做 10 次物理计算。[网页服务](lab/web.py) 负责收发图像、动作和读数。
- [ROS 2 节点](ros2/bridge.py) 与[宿主侧桥接](lab/ros.py) 传输速度与传感器数据。[定距控制器](ros2/distance.py) 使用同一套里程计与速度话题。[独立物理后端](isaac/drive.py) 按关节名对齐，供 ROS 2 和[跨仿真脚本](isaac/compare.py)共用。
- [G1 模型](https://github.com/unitreerobotics/unitree_mujoco/tree/1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d/unitree_robots/g1) 来自 unitree_mujoco（BSD-3-Clause）。[速度策略与配置](https://github.com/unitreerobotics/unitree_rl_lab/tree/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/deploy/robots/g1_29dof/config/policy/velocity/v0) 来自 unitree_rl_lab（仓库为 Apache-2.0）。下载脚本按[提交号和 SHA-256](scripts/assets.lock.json) 校验，许可证随资源保存在 `.local/unitree/`。
- [N1 模型、网格与行走权重](https://github.com/FFTAI/Wiki-GRx-Mujoco/tree/5c30ece8683a3fe48f903adfa5bb355f6bfb2c9c/robots/N1) 来自傅利叶 Wiki-GRx-Mujoco 的同一提交。[N1 锁文件](robots/fourier_n1/assets.lock.json)对应 `.local/fourier_n1/`，随资源下载[上游许可证](https://github.com/FFTAI/Wiki-GRx-Mujoco/blob/5c30ece8683a3fe48f903adfa5bb355f6bfb2c9c/LICENSE)。
- [T1 模型及网格](https://github.com/BoosterRobotics/booster_assets/tree/12a97516f57469078707afb587a5f84c1cb110d1/robots/T1) 来自 booster_assets（BSD-3-Clause）。[行走策略与配置](https://github.com/BoosterRobotics/booster_deploy/tree/7bb1462e2ac742eba5c01659b815e2e99fbe617f/tasks/locomotion/robots/t1) 来自 booster_deploy（仓库为 Apache-2.0）。[锁文件](robots/booster_t1/assets.lock.json) 对应 `.local/booster_t1/`。推理比对和物理模型检查见[机型手册](docs/robots.md)。
- [Isaac Lab](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/isaaclab/installation.html) 示例使用 NVIDIA 官方 6.2 资产源内的 G1、倒立摆和地面。`./sim setup-lab` 按[校验清单](isaac/assets.lock.json) 下载到 `.local/isaac-assets/`。第三方资产各自遵循上游的使用条款。
- Git 只跟踪代码、文档、配置与锁文件。虚拟环境、模型、权重、训练日志、CSV、录像等留在本机。
