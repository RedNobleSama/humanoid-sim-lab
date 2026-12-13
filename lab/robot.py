"""G1 的 MuJoCo 物理循环。控制接口统一使用米、秒和弧度。"""

import mujoco as mj
import numpy as np

from .policy import ASSETS, VelocityPolicy

STOP = (0.0, 0.0, 0.0)


class Robot:
    backend = "mujoco"

    def __init__(self, model_file=None):
        self.model = m = mj.MjModel.from_xml_path(str(ASSETS / "scene_29dof.xml"))
        self.data = mj.MjData(m)
        self.policy = p = VelocityPolicy(model_file)
        self.dt = p.dt
        self.substeps = round(self.dt / m.opt.timestep)
        if not np.isclose(self.substeps * m.opt.timestep, self.dt):
            raise ValueError("策略周期必须是仿真步长的整数倍")
        if (m.nq, m.nv, m.nu) != (36, 35, 29) or not np.array_equal(
            m.actuator_trnid[:, 0], np.arange(1, 30)
        ):
            raise ValueError("关节或电机顺序与 G1 29 轴模型不匹配")
        self.names = [m.joint(i + 1).name for i in range(m.nu)]
        self.reset()

    def reset(self):
        self.policy.reset()
        mj.mj_resetData(self.model, self.data)
        self.data.qpos[7:] = self.policy.target
        mj.mj_forward(self.model, self.data)
        self.ticks = 0
        self.cmd = np.zeros(3)

    def step(self, command=STOP, *, active=True):
        """前进一个控制周期。active=False 可演示撤去控制后的自由跌落。"""
        self.cmd = self.policy.command(command)
        if active:
            observation = self.observation(self.cmd)
            self.policy.set_action(self.policy.predict(observation))
        self._advance(active)

    def observation(self, command):
        """追加当前帧。qpos 前 7 维为基座位姿，qvel 前 6 维为基座速度。"""
        d = self.data
        return self.policy.observe(
            d.qvel[3:6], -d.body("pelvis").xmat[6:9], command, d.qpos[7:], d.qvel[6:]
        )

    def step_action(self, command, action):
        """训练任务已在上一步生成观测，直接使用外部策略的动作。"""
        self.cmd = self.policy.command(command)
        self.policy.set_action(action)
        self._advance(True)

    def _advance(self, active):
        p, m, d = self.policy, self.model, self.data
        for _ in range(self.substeps):
            # 模拟器内的位置 PD 控制。MuJoCo 还会按 XML 设置限制各电机力矩。
            if active:
                d.ctrl[:] = p.torque(p.target, d.qpos[7:], d.qvel[6:])
            else:
                d.ctrl[:] = 0
            mj.mj_step(m, d)
        self.ticks += 1
        # 同步派生量，例如姿态、接触点和惯性传感器，避免落后最后一个子步。
        mj.mj_forward(m, d)
        if not np.isfinite(d.qpos).all() or abs(d.time - self.ticks * self.dt) > 1e-5:
            raise FloatingPointError("仿真状态异常，请重置")

    @property
    def fallen(self):
        return self.data.qpos[2] < 0.48 or self.data.body("pelvis").xmat[8] < 0.5

    @property
    def velocity(self):
        # MuJoCo 浮动基座线速度在世界系。ROS 里程计希望得到机身系速度。
        rotation = self.data.body("pelvis").xmat.reshape(3, 3)
        return rotation.T @ self.data.qvel[:3]

    def state(self):
        d = self.data
        return {
            "time": round(self.ticks * self.dt, 8),
            "position": d.qpos[:3].tolist(),
            "quaternion": d.qpos[3:7].tolist(),  # MuJoCo w,x,y,z
            "linear": self.velocity.tolist(),
            "angular": d.sensor("imu_gyro").data.tolist(),
            "acceleration": d.sensor("imu_acc").data.tolist(),
            "names": self.names,
            "q": d.qpos[7:].tolist(),
            "dq": d.qvel[6:].tolist(),
            "effort": d.actuator_force.tolist(),
            "command": self.cmd.tolist(),
            "fallen": bool(self.fallen),
        }
