# 机型手册

**先选机型，再选实验。** 用 `./sim robots` 查看本地清单。省略 `--robot` 默认使用宇树 G1，已有的脚本和归档仍可使用。全部控制指令仅发送给本地仿真。

[在第十一课完成第一次双机实验](lessons.md#lesson-11) · [开发记录](development.md) · [下一个机型的接入计划](roadmap.md)

## 三款机型有哪些区别

| 项目 | 宇树 G1 | 加速进化 T1 | 傅利叶 N1 |
| --- | --- | --- | --- |
| 命令参数 | `--robot g1` | `--robot t1` | `--robot n1` |
| 接入的模型 | 29 轴，浮动骨盆 | 23 轴，串联踝 | 23 轴，refined 版本 |
| 行走策略输入 → 输出 | 480 → 29 | 720 → 21 | 960 → 13 |
| 历史 | 观测分组，每组 5 帧 | 每帧 72 维，10 帧 | 每帧 48 维，20 帧 |
| 保持初始角的关节 | 无 | 头部 2 轴 | 双臂 10 轴 |
| ROS 2 基座与左膝 | `pelvis`、`left_knee_joint` | `trunk`、`left_knee_pitch_joint` | `base_link`、`left_knee_pitch_joint` |
| 复位高度 / 跌倒高度线 | 0.793 / 0.48 m | 0.680 / 0.41 m | 0.700 / 0.41 m |
| MuJoCo / PhysX / Newton 端口 | 8929 / 8934 / 8935 | 8936 / 8937 / 8938 | 8939 / 8940 / 8941 |
| 关节实验、步态对照、批量回归、ROS 2 | 可用 | 可用 | 可用 |
| 行为克隆与学生部署 | 可用 | 可用 | 可用 |
| 扰动实验 | 可用 | 可用 | 可用 |

共同的控制周期为 20 ms，物理步长为 2 ms。基座低于本机型高度线，或机身向上轴的竖直分量低于 0.5 时记录跌倒。各模型基座原点不同，读数不能直接当作机器人身高。T1 和 N1 复位后会为缺失的历史补零，关节名称和顺序各有一套。`./sim gait --robot n1` 可逐帧核对。

**T1 为何有 23 个电机，却只有 21 个动作？** 头部偏航和俯仰两轴由位置控制保持零位。策略控制双臂、腰和双腿。动作先按名称映射到模型里的关节，再算目标角和力矩。以从 0 开始的编号看，左髋俯仰 `left_hip_pitch_joint` 在 T1 网络里排第 5，在电机列表里排第 11，左膝则是第 15 和第 14。把动作直接按下标抄到电机数组会让不同部位动起来。

**N1 的 13 个动作控制什么？** 左右腿各 6 轴，另有腰部偏航。左髋俯仰是电机 0、动作 0。左踝先横滚再俯仰，顺序与 T1 不同。左膝为电机 3、动作 3。网络输出经动作裁剪后直接加到初始角，双臂十轴始终按固定目标做 PD 控制。`./sim joint --robot n1 --list` 显示局部轴和物理角度限位。

## 启动与切换

首次在项目根目录执行以下命令。已经运行新版实验台时可以直接点顶部的机型名称。

```bash
./sim robots
./sim setup
./sim check
./sim start --robot t1
```

- [G1](http://127.0.0.1:8929/)、[T1](http://127.0.0.1:8936/) 和 [N1](http://127.0.0.1:8939/) 分别对应三条启动命令。只开一个 MuJoCo 官方策略服务也能切换所有已安装机型。安装新机型后，请重启服务刷新列表。
- 每个服务为每款机型保存各自的状态。同一服务、同一机型的标签页共享控制。没有浏览器连接且未启用 ROS 2 时，仿真暂停。服务重启会重置内存中的状态，已导出的文件仍在。
- 前台用 Ctrl+C 退出。后台用 `./sim serve --robot t1` 与 `./sim stop --robot t1`。停止时选启动服务时的默认机型。后台服务不随开机自启。
- 只下载 T1 时用 `./sim setup --robot t1` 和 `./sim check --robot t1`。这时可以练习单机，双机对照还需安装 G1 或 N1。`./sim doctor` 仍会列出缺少的可选组件和其他机型。
- `./sim start --backend physx --robot t1`、`./sim ros --robot t1` 和学生策略会话固定所选机型。切换时退出该会话并带新参数启动。

## 从其他设备访问

在仿真主机执行 `./sim web-host` 查看监听地址。新项目默认 `127.0.0.1`。在可信网络中，可用 `./sim web-host 0.0.0.0` 开启全部 IPv4 网卡。用 `ip -br -4 addr` 查找主机的局域网地址，在另一台设备打开 `http://主机IPv4:8936/`，也可以换成上表中已经启动的端口。教程里的实验台链接会沿用当前访问的主机 IP。

**没有登录验证。** 能连到端口的设备均可查看网页记录并操作仿真。同一机型、同一服务的控制相互影响。用 `./sim web-host 127.0.0.1` 恢复本机访问。修改设置会重启本工程已经运行的后台实验台，前台会话请自行停止并重启。要临时只让本机访问某一会话，可以用 `./sim start --robot t1 --port 8931 --host 127.0.0.1`。TensorBoard 仍需在仿真主机打开。

## 先问一个可测量的问题

**相同速度指令下，两款机型会走到同一位置吗？** 在[双机对照](http://127.0.0.1:8936/matchup)选择 0.50 m/s，拖到 1.00 s 和 6.00 s。两台机器人独立仿真，按时间对齐显示。图上的参考线是指令乘以时间，各自的实线是世界坐标 X 位移。如何读图见[第十一课](lessons.md#lesson-11)。

```bash
./sim lesson --robot t1
./sim matchup --csv runs/pair.csv --html runs/pair.html
./sim study --robot t1 --csv runs/t1-study.csv --html runs/t1-study.html
./sim walk --robot t1 --speed 0.5 --csv runs/t1.csv --video runs/t1.mp4
./sim replay runs/t1.csv --at 1 --joint left_hip_pitch_joint --html runs/t1-hip.html
```

`./sim matchup --robots t1 n1` 按左右顺序指定机型，省略参数时选 G1 与 T1。网页也可以用左右下拉框换机型。两台的命令都必须在共同速度范围内。`matchup` 改变机型和配套策略，物理引擎固定为 MuJoCo。默认共三档速度，每档每台 300 帧，CSV 有 1,800 条采样。`--speed 0.5` 可以单独指定一档。`study` 固定一个机型，改变指令、位置增益或是否给电机施力。`walk` 保存每个关节的目标角、实测角、力矩与足底受力。仅 `walk` 和 `ros-goal` 的逐帧 CSV 用于 `replay`。视频导出需要 EGL、FFmpeg 和 libx264，无图形界面可去掉 `--video`。每次导出请换用新文件名。

## 一次只动一个关节

```bash
./sim joint --robot n1 --joint left_hip_pitch_joint --degrees 20 --kp-scale 1 --csv runs/hip.csv
./sim joint --replay runs/hip.csv --html runs/hip.html
```

[关节实验](../lab/joint.py)在内存中固定基座到 0.90 m，关闭重力与碰撞。用当前机型的默认姿态、关节惯量、Kp、Kd 和力矩限制做 4 秒实验。单个目标角按五次多项式平滑变化，其他关节保持各自目标。只修改选中关节的比例增益，倍率为 0.5 至 1.5。增量限制为 ±45°，还必须落在该关节的模型限位内。全部机型的 75 个关节均可选择。

网页的「复位」回到第 0 帧，「+1 帧」前进 20 ms，「复位视角」只影响相机。「重新仿真」创建独立的数据实例。CSV 有含起点的 201 帧，保留全部实测关节角、选中关节的目标角、角速度和实际驱动力矩。`joint --replay` 按锁文件和关节配置摘要、列序、时间轴及目标曲线核对数据，按已存角度恢复姿态。离线 HTML 内嵌网格和许可，可以导出同一份 CSV。详见[第十二课](lessons.md#lesson-12)。

## 可复测的实验记录

```bash
./sim record walk --robot t1 --speed 0.5
./sim replay latest --robot t1 --at 1 --joint left_hip_pitch_joint
./sim repeat latest
./sim records
```

`replay latest --robot t1` 选择最新的 T1 行走，`repeat latest` 选择最新的任意实验。多项实验交错时，建议用 `records` 列出的完整编号代替 `latest`。`record study` 和 `record compare` 也能选机型。记录包含机型、参数、Git 版本、代码与资源摘要，保存在 `runs/experiments/`。

旧版 G1 清单没有机型字段时按 G1 读取。单独打开 CSV 时按完整关节表头识别，顺序不符、混用物理后端或机型不符都会报错。旧 v1 仅显示原有读数，v2 含 MuJoCo 足底接触力，v3 是独立后端的姿态、位置目标和力矩，未采集足底力。

## 保持 T1 和策略不变，换物理后端

```bash
./sim setup-lab
.local/isaac-venv/bin/python -m isaac.verify_t1
./sim compare --robot t1 --backend physx --html runs/t1-physx.html
./sim compare --robot t1 --backend newton --html runs/t1-newton.html
./sim start --robot t1 --backend physx
```

`compare` 在 MuJoCo 和所选的 Isaac Lab 独立后端分别计算动力学，各自用自己的反馈闭环。T1 在运行时用[转换代码](../isaac/mjcf_usd.py)将锁定的 MJCF 转为临时 USD，保留运动刚体、碰撞形状、惯量和关节限位。保留 `trunk` 为根，省略零质量、没有碰撞的固定相机坐标系。未启用自碰撞，材质和碰撞求解仍有差异。Newton 这里采用 MJWarp 求解器，结果与原生 MuJoCo 接近时，还应查看 PhysX 的对照。

显示层只用 MuJoCo 网格还原状态。独立后端的加速度通过相邻帧速度差和重力估算，不提供足底压力。以上实验可在 CPU 完成，完整的 [Isaac Sim、Kit 和 RTX 传感器](isaac-sim.md) 仍要另行验证。

## 在三款机器人上检查同一条实验流程

```bash
.local/isaac-venv/bin/python -m isaac.verify_robot --robot n1
./sim regress --robot n1 --backend both
./sim regress --robot t1 --backend both
./sim imitate --robot t1 --seed 42 --epochs 100
./sim walk --robot t1 --policy student
```

N1 的临时 USD 以 `base_link` 为浮动根。通过 MuJoCo 的 [fusestatic](https://mujoco.readthedocs.io/en/stable/XMLreference.html#compiler-fusestatic) 合并固定连接的 IMU、躯干、相机和手端，保留质量与惯量。临时模型的每只脚有一个薄碰撞盒和一个[顶点数受限的凸包](https://mujoco.readthedocs.io/en/stable/XMLreference.html#asset-mesh-maxhullvert)，本版为 112 个顶点、220 个三角面。原生仿真与回放仍用原始 MJCF。`verify_robot` 对照 10 组姿态的关节锚点、轴、质心和广义质量矩阵，再从写出的 USD 读回惯量、父子关系、限位与碰撞体。还会对照同一批观测下的 TorchScript 和 NumPy 动作。

`regress` 的四组测试按机型选取。G1 使用站立、低速、正常前进、转弯，T1 与 N1 用侧移替换低速。各自的速度、位移范围、航向与高度条件见[判据表](../isaac/measure.py)。结果按机型分目录，G1 沿用 `runs/regressions/`，T1 和 N1 分别保存在 `t1/`、`n1/` 子目录。`--verify` 从清单和每行 CSV 核对机型、重算判定，也能读取旧版 G1 归档。离线回归报告可定位异常时刻和原始数据行，步骤见[第十三课](lessons.md#lesson-13)。

三款机型共用 `./sim imitate --robot 机型` 入口，模型、示范轨迹和学生网络各自独立。T1 与 N1 的归一化参数只从训练部分估计，并随模型导出为 ONNX。G1 读取 `runs/gaits/` 根目录中的训练，T1 与 N1 分别读取 `runs/gaits/t1/` 和 `runs/gaits/n1/`。用 `--policy student` 部署最新完整训练，或用 `--policy 训练编号` 固定版本。训练完成后仍需看报告里的闭环判定。参考[第十四课](lessons.md#lesson-14)与[第十五课](lessons.md#lesson-15)。

### 三种不同的延迟

`./sim stress --robot t1` 先从本机加载 T1 学生策略，再用同样的初始角偏移对照官方策略。可加 `--student 训练编号`。G1 和 N1 用相应的机型名。每次只改变一个条件。地面与足底接触用实际摩擦值核对。质量试验仅调整浮动基座刚体的质量和转动惯量，基座原质量分别为 G1 3.813 kg、T1 11.7016 kg、N1 3.18 kg，同一倍率对应不同增量。

| 工况 | 改变的量 | 启动时怎么处理 |
| --- | --- | --- |
| `cmd100/400/800` | 速度指令首次到达时间 | 先发零速，延迟结束再切换到 0.50 m/s |
| `act20/40/80` | 动作进入关节 PD 的时间 | 先保持初始目标，上一次动作始终取已送入控制器的值 |
| `obs20/40/80` | 网络接收整帧观测的时间 | 重复第一帧。关节 PD 仍读取当前角度和速度 |

数字为毫秒。实验基于 MuJoCo，独立于 ROS 2 的消息传输。T1 每个动作先乘 0.25 再转成关节角偏移，N1 按各轴范围裁剪后直接叠加。延迟队列按 29、21 或 13 个策略动作设置，初始姿态按 29、23 或 23 个电机设置。两类数组不可互换。参见[第十六课](lessons.md#lesson-16)。

## 用同一个 ROS 2 节点前进 2 米

```bash
./sim setup-ros
./sim ros-check --robot t1
./sim ros-goal --robot t1 --distance 2 --html runs/t1-goal.html
./sim ros-goal --robot t1 --check-loss
./sim ros-goal --robot t1 --backend physx
```

需要本机 Docker。独立检查使用临时的 Jazzy 容器。交互模式在一个终端执行 `./sim ros --robot t1`，保持 [8930 实验台](http://127.0.0.1:8930/) 运行，在另一个终端执行 `./sim ros-goal --live --robot t1`。一台主机同一用户只开一个交互式 ROS 2 会话。指定机型与运行中的会话不符时会拒绝发指令。

- `/cmd_vel` 接收机身前向、左向和左转的速度。`/joint_states`、`/clock`、`/odom`、`/imu/data`、`/tf` 提供同一仿真步的反馈。只发布 `odom` 到该机型基座的 TF。T1 的 MuJoCo 加速度计在加载时添加到原模型的 `imu` 站点，源文件不改动。N1 使用原有的 `imu_sensor` 站点，位于 `base_link` 下方 0.1472 m 的固定 IMU 刚体上。
- 2 m 目标以起步方向为准。T1 接近目标时的最低前向指令为 0.42 m/s，剩余 0.11 m 请求站定。G1 为 0.30 m/s 和 0.07 m，N1 为 0.20 m/s 和 0.075 m。三款机型均按平面误差 8 cm 以内验收。
- 行程计时用里程计的仿真时间。反馈超过 0.25 秒真实时间没有新帧，节点主动发布零速。桥接器还会让超过 0.5 秒的旧命令失效。`--check-loss` 会中断并恢复里程计，同时检查是否发生再次起步。

## 代码入口与资源来源

- [机型注册表](../robots/__init__.py) 和 [RobotSpec](../robots/spec.py) 定义基座、膝、足端、策略、端口与可用后端。[控制循环](../lab/robot.py) 统一处理时钟、复位、状态和传感器。[关节控制](../robots/control.py) 用目标角和速度计算 PD 力矩，实际限幅依据各自的 XML。
- G1 使用 [Unitree 模型](https://github.com/unitreerobotics/unitree_mujoco/tree/1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d/unitree_robots/g1) 与 [Unitree 部署策略](https://github.com/unitreerobotics/unitree_rl_lab/tree/4960b84732b0c2ec593dccbfe963fda1bcd7b1e3/deploy/robots/g1_29dof/config/policy/velocity/v0)。[摘要清单](../scripts/assets.lock.json) 对应 `.local/unitree/`。
- T1 使用 Booster Robotics 的 [T1_23dof.xml 和网格](https://github.com/BoosterRobotics/booster_assets/tree/12a97516f57469078707afb587a5f84c1cb110d1/robots/T1)（BSD-3-Clause）与 [T1 部署参数和策略](https://github.com/BoosterRobotics/booster_deploy/tree/7bb1462e2ac742eba5c01659b815e2e99fbe617f/tasks/locomotion/robots/t1)（仓库为 Apache-2.0）。[T1 清单](../robots/booster_t1/assets.lock.json) 固定两份提交和文件 SHA-256。许可证随资源保存在 `.local/booster_t1/`。不同踝机构或位置伺服版本的模型需要重新适配。
- [T1 控制器](../robots/booster_t1/policy.py) 参考上游[观测与推理流程](https://github.com/BoosterRobotics/booster_deploy/blob/7bb1462e2ac742eba5c01659b815e2e99fbe617f/tasks/locomotion/locomotion.py)。基础环境仅读取校验过的浮点张量，用 NumPy 做归一化和网络推理。可选的 [verify_t1](../isaac/verify_t1.py) 用 PyTorch 加载同一份锁定文件，在五组运动指令下逐帧核对动作并检查 USD。
- N1 使用傅利叶 [Wiki-GRx-Mujoco 的 N1 资源](https://github.com/FFTAI/Wiki-GRx-Mujoco/tree/5c30ece8683a3fe48f903adfa5bb355f6bfb2c9c/robots/N1)。[清单](../robots/fourier_n1/assets.lock.json)锁定同一提交的 `scene.xml`、`N1_raw_refine.xml`、29 个 STL、`policy_jit_walk_refine.pt` 和[仓库许可证 LGPL-3.0](https://github.com/FFTAI/Wiki-GRx-Mujoco/blob/5c30ece8683a3fe48f903adfa5bb355f6bfb2c9c/LICENSE)，共 33 项。只将清单和适配代码纳入 Git。若要公开含网格的离线回放或另行分发第三方文件，先核对对应上游条款。
- [N1 控制器](../robots/fourier_n1/policy.py)对照了[上游 refined 配置](https://github.com/FFTAI/Wiki-GRx-Mujoco/blob/5c30ece8683a3fe48f903adfa5bb355f6bfb2c9c/src/wiki_grx_mujoco/config/n1_config_walk_refine.py)和[观测构造](https://github.com/FFTAI/Wiki-GRx-Mujoco/blob/5c30ece8683a3fe48f903adfa5bb355f6bfb2c9c/src/wiki_grx_mujoco/scripts/mjsim.py)。每帧依次为速度指令、角速度、重力方向、相对关节角、关节速度与上次动作。偏航指令和机身角速度乘 0.25，关节速度乘 0.1。上游示例以 10 ms × 2 子步为一个控制周期，本平台采用 XML 默认的 2 ms × 10 子步。两者均为 50 Hz 决策，积分和 PD 更新频率不同。
- 新机型接入先锁定资源和许可，检查初始姿态、关节顺序、单位、限位和碰撞，再接对应策略，最后验证记录、回放、ROS 2 与各物理后端。详见[开发计划](roadmap.md)。项目不会把本地模型、权重、日志或导出文件提交到 GitHub。
