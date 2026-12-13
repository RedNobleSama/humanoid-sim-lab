"""N1 refined 控制接口。对应 FFTAI 的 n1_config_walk_refine 与 mjsim，见机型手册。"""

import numpy as np

from ..control import JointPD
from ..network import StudentNetwork, WalkNetwork
from . import N1

# 每项为部署姿态（度）、Kp、Kd。踝关节顺序与 T1 不同。
LEG = {
    "hip_pitch": (-14, 180, 10),
    "hip_roll": (0, 120, 10),
    "hip_yaw": (0, 90, 8),
    "knee_pitch": (29.5, 120, 8),
    "ankle_roll": (0, 45, 2.5),
    "ankle_pitch": (-13.7, 45, 2.5),
}
ARM = {
    "shoulder_pitch": (0, 90, 8),
    "shoulder_roll": (0, 45, 2.5),
    "shoulder_yaw": (0, 45, 2.5),
    "elbow_pitch": (0, 45, 2.5),
    "wrist_yaw": (0, 45, 2.5),
}


def both_sides(limb):
    return {
        f"{side}_{joint}_joint": value
        for side in ("left", "right")
        for joint, value in limb.items()
    }


CONTROLLED = both_sides(LEG) | {"waist_yaw_joint": (0, 90, 8)}
ALL = CONTROLLED | both_sides(ARM)


class N1Policy(JointPD):
    dt = 0.02

    def __init__(self, names, model_file=None):
        if len(names) != N1.axes or set(names) != ALL.keys():
            raise ValueError("N1 关节名与 refined 部署接口不符")
        degrees, self.kp, self.kd = np.array([ALL[name] for name in names], dtype=float).T
        self.rest = np.deg2rad(degrees)
        self.ids = np.array([names.index(name) for name in CONTROLLED])
        self.bounds = np.array(N1.limits)
        # 上游网络的动作裁剪范围独立于 MJCF 的物理关节限位。
        self.lower = (
            np.array(
                [
                    -2.618,
                    -0.262,
                    -1.571,
                    -0.087,
                    -0.436,
                    -0.785,
                    -2.618,
                    -1.571,
                    -1.571,
                    -0.087,
                    -0.436,
                    -0.785,
                    -2.618,
                ]
            )
            - 0.5
        )
        self.upper = (
            np.array(
                [
                    2.618,
                    1.571,
                    1.571,
                    2.356,
                    0.436,
                    0.785,
                    2.618,
                    0.262,
                    1.571,
                    2.356,
                    0.436,
                    0.785,
                    2.618,
                ]
            )
            + 0.5
        )
        self.model_file = model_file
        self.network = (
            WalkNetwork(N1, N1.observations, "policy_jit")
            if model_file is None
            else StudentNetwork(N1, model_file)
        )
        self.reset()

    def reset(self):
        self.history = np.zeros((20, 48), dtype=np.float32)
        self.observation = None
        self.action = np.zeros(N1.actions, dtype=np.float32)
        self.target = self.rest.copy()

    def observe(self, angular, gravity, velocity, q, dq):
        # 速度命令在首位，偏航指令与机体系角速度均乘 0.25。
        frame = np.concatenate(
            (
                np.asarray(velocity) * [1, 1, 0.25],
                np.asarray(angular) * 0.25,
                gravity,
                q[self.ids] - self.rest[self.ids],
                dq[self.ids] * 0.1,
                self.action,
            )
        )
        self.history[:-1] = self.history[1:]
        self.history[-1] = frame.clip(-100, 100)
        self.observation = self.history.flatten()
        return self.observation

    def predict(self, observation):
        return self.network(observation)

    def set_action(self, action):
        values = np.asarray(action, dtype=np.float32)
        if values.shape != (N1.actions,) or not np.isfinite(values).all():
            raise ValueError("N1 策略动作必须是 13 个有限数值")
        self.action = values.clip(self.lower, self.upper).astype(np.float32)
        self.target[:] = self.rest
        self.target[self.ids] += self.action
        return self.target
