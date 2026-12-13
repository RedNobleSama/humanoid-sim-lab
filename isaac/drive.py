"""Isaac Lab 独立物理后端的机型适配器。关节名、PD 和限幅按部署模型对齐。"""

from contextlib import contextmanager, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco as mj
import numpy as np
import torch
from isaaclab.actuators import IdealPDActuatorCfg
from isaaclab.assets import AssetBaseCfg
from isaaclab.cloner import CloneCfg, clone_plan_from_env_0, replicate
from isaaclab.sim import SimulationCfg, build_simulation_context, create_prim
from isaaclab.utils import instantiate, replace
from isaaclab_assets.robots.unitree import G1_29DOF_CFG

from robots import G1, N1, T1


def effort_bounds(model):
    """G1 和 N1 在 ctrlrange 限幅，T1 在 forcerange 限幅。仅用于已核验的直驱电机。"""
    ctrl = np.where(
        model.actuator_ctrllimited[:, None], model.actuator_ctrlrange, [-np.inf, np.inf]
    )
    force = np.where(
        model.actuator_forcelimited[:, None], model.actuator_forcerange, [-np.inf, np.inf]
    )
    limits = np.stack((np.maximum(ctrl[:, 0], force[:, 0]), np.minimum(ctrl[:, 1], force[:, 1])))
    if not np.isfinite(limits).all() or not np.all(limits[0] < limits[1]):
        raise ValueError("需要每个关节有效的力矩范围")
    return limits


def build_robot(sim, reference, folder):
    if reference.spec is G1:
        cfg = replace(G1_29DOF_CFG, prim_path="/World/Env_[^/]*/Robot")
        armature = 0.01
    elif reference.spec in (T1, N1):
        from .mjcf_usd import config

        cfg = config(reference, Path(folder) / (reference.spec.key + ".usda"))
        armature = dict(
            zip(reference.names, reference.model.dof_armature[6:].tolist(), strict=True)
        )
    else:
        raise ValueError("此机型缺少 Isaac Lab 适配器")
    cfg.init_state.pos = tuple(reference.data.qpos[:3].tolist())
    cfg.init_state.rot = (0.0, 0.0, 0.0, 1.0)  # Isaac Lab 3 使用 xyzw
    cfg.init_state.joint_pos = dict(zip(reference.names, reference.policy.target.tolist()))
    # 禁用内置 PD，在两路中显式计算同样的控制律。
    cfg.actuators = {
        "effort": IdealPDActuatorCfg(
            joint_names_expr=[".*"],
            stiffness=0.0,
            damping=0.0,
            armature=armature,
            actuator_effort_limit=float(np.abs(effort_bounds(reference.model)).max()),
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


class LabDrive:
    """500 Hz 物理、50 Hz 位置目标。MuJoCo 实例仅提供配置与初始值，不用作状态源。"""

    def __init__(self, reference, sim, robot, backend):
        self.backend = backend
        self.display_model = reference.model
        self.spec = reference.spec
        self.initial_pose = robot.data.root_link_pose_w.torch.clone()
        self.initial_velocity = torch.cat(
            (robot.data.root_link_lin_vel_w.torch, robot.data.root_link_ang_vel_w.torch), dim=-1
        )
        self.sim = sim
        self.robot = robot
        self.data = robot.data
        self.policy = self.spec.policy(reference.names, reference.policy.model_file)
        self.names = reference.names
        self.ids = np.array([robot.joint_names.index(n) for n in reference.names])
        fingers = set(robot.joint_names).difference(reference.names)
        if any("_hand_" not in name for name in fingers):
            raise ValueError("USD 包含意料之外的关节，需核对映射。")
        self.dt = reference.dt
        self.substeps = reference.substeps
        self.effort_limits = effort_bounds(reference.model)
        self.ticks = 0
        self.cmd = np.zeros(3)
        self.previous_velocity = np.zeros(3)
        if self.spec in (T1, N1):
            # PhysX 初始化时已推进了场景，不能把首帧的接触冲量带进复位。
            self.initial_velocity.zero_()
            self.reset()
        print(
            f"Isaac Lab ({backend}) · {self.spec.label} · {len(self.names)} 轴 · 50 Hz。"
            + (f"USD 另有 {len(fingers)} 个手指关节。" if fingers else "")
        )

    def reset(self):
        """恢复根节点和全部关节，同时清空控制历史、时钟与上一帧速度。"""
        r, d = self.robot, self.data
        r.reset()
        r.write_root_link_pose_to_sim_index(root_pose=self.initial_pose.clone())
        r.write_root_link_velocity_to_sim_index(root_velocity=self.initial_velocity.clone())
        r.write_joint_state_to_sim_index(
            position=d.default_joint_pos.torch, velocity=d.default_joint_vel.torch
        )
        self.policy.reset()
        self.ticks = 0
        self.cmd.fill(0)
        self.previous_velocity.fill(0)

    @property
    def root(self):
        return self.data.root_link_pose_w.torch[0].numpy()

    @property
    def fallen(self):
        return bool(
            self.root[2] < self.spec.fall_height or self.data.projected_gravity_b.torch[0, 2] > -0.5
        )

    @property
    def velocity(self):
        return self.data.root_link_lin_vel_b.torch[0].numpy().copy()

    def step(self, command, *, active=True):
        p, d, ids = self.policy, self.data, self.ids
        self.previous_velocity = d.root_link_lin_vel_w.torch[0].numpy().astype(float)
        self.cmd = p.command(command)
        if active:
            target = p.infer(
                d.root_com_ang_vel_b.torch[0].numpy(),
                d.projected_gravity_b.torch[0].numpy(),
                self.cmd,
                d.joint_pos.torch[0].numpy()[ids],
                d.joint_vel.torch[0].numpy()[ids],
            )
        for _ in range(self.substeps):
            q, dq = d.joint_pos.torch[0].numpy(), d.joint_vel.torch[0].numpy()
            if active:
                # 额外手指用弱 PD 保持零位，不接收步态策略动作。
                torque = -3 * q - 0.3 * dq
                torque[ids] = np.clip(p.torque(target, q[ids], dq[ids]), *self.effort_limits)
            else:
                torque = np.zeros_like(q)
            self.robot.actuators.target_command.set_effort_index(
                value=torch.from_numpy(torque[None])
            )
            self.robot.write_data_to_sim()
            self.sim.step(render=False)
            self.robot.update(self.dt / self.substeps)
        self.ticks += 1

    def state(self):
        d = self.data
        root = self.root.astype(float)
        quat = np.roll(root[3:], 1)
        quat /= np.linalg.norm(quat)
        rotation = np.empty(9)
        mj.mju_quat2Mat(rotation, quat)
        # 无独立 IMU 传感器。由相邻 50 Hz 世界速度估算基座原点的比力，换算到机身系。
        world_velocity = d.root_link_lin_vel_w.torch[0].numpy().astype(float)
        acceleration = (world_velocity - self.previous_velocity) / self.dt
        acceleration[2] += 9.81
        return {
            "robot": self.spec.key,
            "base": self.spec.base,
            "time": round(self.ticks * self.dt, 8),
            "position": root[:3].tolist(),
            "quaternion": quat.tolist(),
            "linear": self.velocity.tolist(),
            "angular": d.root_link_ang_vel_b.torch[0].numpy().tolist(),
            "acceleration": (rotation.reshape(3, 3).T @ acceleration).tolist(),
            "names": self.names,
            "q": d.joint_pos.torch[0].numpy()[self.ids].tolist(),
            "dq": d.joint_vel.torch[0].numpy()[self.ids].tolist(),
            "effort": self.robot.actuators.applied_effort.torch[0].numpy()[self.ids].tolist(),
            "command": self.cmd.tolist(),
            "fallen": self.fallen,
        }


@contextmanager
def open_drive(reference, backend):
    if backend not in ("newton", "physx"):
        raise ValueError("独立后端需选 physx 或 newton")
    physics = make_physics(backend)
    cfg = SimulationCfg(
        device="cpu", dt=reference.model.opt.timestep, use_newton_actuators=False, physics=physics
    )
    temp = (
        TemporaryDirectory(dir=reference.spec.assets, prefix=".physics-")
        if reference.spec in (T1, N1)
        else nullcontext()
    )
    with temp as folder, build_simulation_context(sim_cfg=cfg, add_ground_plane=True) as sim:
        yield LabDrive(reference, sim, build_robot(sim, reference, folder), backend)
