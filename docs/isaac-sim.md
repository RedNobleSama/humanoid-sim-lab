# 在兼容的 RTX 机器上继续学习 Isaac Sim

本项目的网页是 MuJoCo 的实时渲染。`./sim compare` 默认使用独立 OVPhysX 做第二路动力学仿真。完整的 Isaac Sim 还提供 Kit 应用、场景编辑、RTX 相机与传感器等能力。这部分需要单独的运行环境。

## 1. 先核对硬件

在项目根目录执行 `./sim doctor`。将显卡型号、显存、驱动、系统与 [NVIDIA 的 Isaac Sim 系统要求](https://docs.isaacsim.omniverse.nvidia.com/latest/installation/requirements.html) 逐项对照。可先运行该页面给出的兼容性检查工具。只有集成 AMD 显卡的主机可以继续完成[本地教程](lessons.md)的所有 CPU 实验。

以下命令面向满足要求的 Linux x86-64 RTX 工作站，采用 [Isaac Lab 3.0.0 官方源码安装方式](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/isaaclab/installation.html)。这一节尚未在 RTX 主机上实测。请按实际提示自行阅读并决定是否接受 NVIDIA 的相关许可。首次启动需要下载扩展，耗时可能较长。

## 2. 新建独立环境

在兼容机器上进入本项目根目录，首次执行下面这一组命令。使用独立目录保留官方的依赖约束和 CUDA 配置。无需激活本项目的 CPU 虚拟环境。

```bash
mkdir -p .local
git clone --depth 1 --branch v3.0.0 https://github.com/isaac-sim/IsaacLab.git .local/IsaacLab-rtx
cd .local/IsaacLab-rtx
uv run --extra isaacsim isaacsim
```

先确认 Kit 主窗口能打开并显示空场景，再关闭窗口。之后每次从本项目根目录执行 `cd .local/IsaacLab-rtx`，在这个目录里继续。

## 3. 先验证倒立摆，再换成人形机器人

先在 4 个环境里跑三轮。`physics=isaacsim_physx` 选择完整的 Isaac Sim 后端，`--viz kit` 打开可视化。

```bash
uv run --extra isaacsim isaaclab train --rl_library rsl_rl \
  --task Isaac-Cartpole-Direct --device cuda:0 --num_envs 4 \
  --max_iterations 3 --viz kit physics=isaacsim_physx
```

确认有三轮更新和检查点后，换成相同框架中的 G1 平地任务。

```bash
uv run --extra isaacsim isaaclab train --rl_library rsl_rl \
  --task Isaac-Velocity-Flat-G1 --device cuda:0 --num_envs 4 \
  --max_iterations 3 --viz kit physics=isaacsim_physx
```

验收时先检查启动日志选中的物理后端，再看关节数、观测维度和检查点。三轮只够确认链路。学习相机时可从图形界面加载一个 G1 场景，添加相机，对比固定相机和机身相机在运动时的图像。

## 4. 把 ROS 2 验收条件带到 Isaac Sim

先完成[第十课](lessons.md#lesson-10)。`./sim ros-check --backend physx` 和 `./sim ros-goal --backend physx` 已能在独立 OVPhysX 运行。这里的状态来自 Isaac Lab 的物理模型，没有启动 Kit，也没有 RTX 相机。

在兼容主机上做 D21 时，先完成 D20 的相机验证。在同一隔离仿真网络里启用一个时钟源，逐项核对 `/clock`、`/joint_states`、`/odom`、`/tf` 和 `/imu/data` 的时间戳、单位与 `odom → pelvis` 坐标系。接着用 `/cmd_vel` 验证前进和超时站定，再复用[定距节点](../ros2/goal.py)验证 2 m 距离和反馈中断。保存日志和读数，单独记录传感器输出与估算值的差别。

本地 Jazzy 容器默认禁止外网，不会自动发现另一台机器上的 Isaac Sim。当前工程没有为 Kit 配置 ROS 2 图，也没有真机驱动。
