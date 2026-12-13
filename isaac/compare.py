"""在原生 MuJoCo 和 Isaac Lab 的 PhysX 或 Newton 中分别运行同一份 ONNX。

两路各自读取本路的物理反馈，相同的是策略、指令、控制周期、PD 和力矩限幅。
USD 和 MJCF 并非完全相同的机器人资产。这里比较行为，不要求每一步重合。
"""

import argparse
import csv
import math
from pathlib import Path

import numpy as np
import torch
from isaaclab.actuators import IdealPDActuatorCfg
from isaaclab.assets import AssetBaseCfg
from isaaclab.cloner import CloneCfg, clone_plan_from_env_0, replicate
from isaaclab.sim import SimulationCfg, build_simulation_context, create_prim
from isaaclab.utils import instantiate, replace
from isaaclab_assets.robots.unitree import G1_29DOF_CFG

from lab import trained
from lab.policy import VelocityPolicy
from lab.robot import Robot

from .measure import pose
from .report import write_report


def build_robot(sim, reference):
    cfg = replace(G1_29DOF_CFG, prim_path="/World/Env_[^/]*/Robot")
    cfg.init_state.pos = tuple(reference.data.qpos[:3].tolist())
    cfg.init_state.rot = (0.0, 0.0, 0.0, 1.0)  # Isaac Lab 3 使用 xyzw
    cfg.init_state.joint_pos = dict(zip(reference.names, reference.policy.target.tolist()))
    # 禁用内置 PD，在两路中显式计算同样的控制律。
    cfg.actuators = {
        "effort": IdealPDActuatorCfg(
            joint_names_expr=[".*"],
            stiffness=0.0,
            damping=0.0,
            armature=0.01,
            actuator_effort_limit=139.0,
        )
    }
    create_prim("/World/Env_0", "Xform", translation=(0, 0, 0))
    clone_plan_from_env_0(
        CloneCfg(clone_template="/World/Env_{}"),
        [cfg, AssetBaseCfg(prim_path="/World/defaultGroundPlane")],
        1,
        2.5,
    )
    robot = instantiate(cfg)
    replicate(sim.get_clone_plan())
    sim.reset()
    robot.write_joint_state_to_sim_index(
        position=robot.data.default_joint_pos.torch,
        velocity=robot.data.default_joint_vel.torch,
    )
    robot.reset()
    return robot


def make_physics(backend):
    if backend == "physx":
        from isaaclab_ov.physics import OvPhysxCfg

        from .cpu_physx import prepare

        prepare()
        return OvPhysxCfg()

    from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

    return NewtonCfg(
        solver_cfg=MJWarpSolverCfg(
            njmax=128, nconmax=40, iterations=20, ls_iterations=50, integrator="implicitfast"
        ),
        num_substeps=1,
        use_cuda_graph=False,
    )


def rollout(steps, speed, reference, backend, *, turn=0.0, stop_on_fall=True):
    dt = reference.model.opt.timestep
    physics = make_physics(backend)
    cfg = SimulationCfg(device="cpu", dt=dt, use_newton_actuators=False, physics=physics)
    other = VelocityPolicy(reference.policy.model_file)
    velocity = other.command((speed, 0.0, turn))
    effort_limits = reference.model.actuator_ctrlrange.T
    rows = []
    with build_simulation_context(sim_cfg=cfg, add_ground_plane=True) as sim:
        robot = build_robot(sim, reference)
        ids = np.array([robot.joint_names.index(n) for n in reference.names])
        fingers = set(robot.joint_names).difference(reference.names)
        if any("_hand_" not in name for name in fingers):
            raise ValueError("USD 包含意料之外的关节，需核对映射。")
        print(
            f"Isaac Lab ({backend}) 与 MuJoCo。相同 ONNX / 29 轴 / 50 Hz。USD 另有 {len(fingers)} 个手指关节。"
        )
        data = robot.data
        for i in range(steps):
            reference.step(velocity)
            target = other.infer(
                data.root_com_ang_vel_b.torch[0].numpy(),
                data.projected_gravity_b.torch[0].numpy(),
                velocity,
                data.joint_pos.torch[0].numpy()[ids],
                data.joint_vel.torch[0].numpy()[ids],
            )
            for _ in range(reference.substeps):
                q, dq = data.joint_pos.torch[0].numpy(), data.joint_vel.torch[0].numpy()
                # 额外的手指关节用弱 PD 保持零位，不接收策略的动作。
                torque = -3 * q - 0.3 * dq
                torque[ids] = np.clip(other.torque(target, q[ids], dq[ids]), *effort_limits)
                robot.actuators.target_command.set_effort_index(
                    value=torch.from_numpy(torque[None])
                )
                robot.write_data_to_sim()
                sim.step(render=False)
                robot.update(dt)
            native = reference.data.qpos[:3]
            lab_root = data.root_link_pose_w.torch[0].numpy()
            lab_pose = lab_root[:3]
            w, x, y, z = reference.data.qpos[3:7]
            row = [
                round((i + 1) * reference.dt, 5),
                *pose(native, (x, y, z, w)),
                *pose(lab_pose, lab_root[3:]),
            ]
            rows.append(row)
            if (i + 1) % 50 == 0 or i + 1 == steps:
                print(
                    f"{row[0]:5.2f} s    MuJoCo x={native[0]:6.3f} m    Isaac Lab x={lab_pose[0]:6.3f} m"
                )
            if stop_on_fall and (
                reference.fallen
                or lab_pose[2] < 0.48
                or data.projected_gravity_b.torch[0, 2] > -0.5
            ):
                raise RuntimeError(f"{row[0]:.2f} 秒时有模型失稳，试着降低速度")
    return rows


def compare(steps, speed, reference, backend):
    # 保留早期报告的 7 列协议，标准化回归额外保留航向和竖直方向余弦。
    rows = rollout(steps, speed, reference, backend)
    return [row[:4] + row[6:9] for row in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backend",
        choices=("physx", "newton"),
        default="physx",
        help="Isaac Lab 后端。独立 PhysX 或 Newton / MJWarp，均使用 CPU",
    )
    parser.add_argument("--speed", type=float, default=0.5)
    parser.add_argument("--seconds", type=float, default=6)
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--html", type=Path, help="生成可离线查看的交互轨迹图")
    trained.attach(parser)
    args = parser.parse_args()
    if not -0.5 <= args.speed <= 1.0 or not math.isfinite(args.seconds) or args.seconds < 0.02:
        parser.error("速度应在 [-0.5, 1]，时长至少 0.02 秒")
    for path in (args.csv, args.html):
        if path and path.exists():
            parser.error(f"{path} 已存在，请换个文件名")
    if args.csv and args.html and args.csv.resolve() == args.html.resolve():
        parser.error("CSV 和 HTML 需要不同的文件名")
    reference = Robot(trained.select(parser, args))
    rows = compare(round(args.seconds / reference.dt), args.speed, reference, args.backend)
    _, mx, my, _, bx, by, _ = rows[-1]
    print(f"两路均未跌倒，末端 X 相差 {abs(mx - bx):.3f} m，Y 相差 {abs(my - by):.3f} m")
    print(f"两处落点在水平面上相距 {math.hypot(mx - bx, my - by):.3f} m")
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("x", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                ["time_s", "mj_x", "mj_y", "mj_z", *(f"{args.backend}_{c}" for c in "xyz")]
            )
            writer.writerows(rows)
        print(f"已保存数据 {args.csv}")
    if args.html:
        write_report(args.html, rows, args.speed, args.backend)
        print(f"用浏览器打开 {args.html} 可查看交互轨迹图。")


if __name__ == "__main__":
    main()
