"""适配 Booster Robotics 的 t1_walk。仅用于本地仿真。

关节顺序、增益和观测约定来自 booster_deploy 的 T1WalkControllerCfg
和 LocomotionPolicy。上游版本、协议和对照方法见 docs/robots.md。
"""

import numpy as np

from ..control import JointPD
from ..network import StudentNetwork, WalkNetwork
from . import T1

# 网络按层级排列，MuJoCo 按分支排列。两路头部电机只有位置保持，没有策略输出。
POLICY_JOINTS = (
    "left_shoulder_pitch",
    "right_shoulder_pitch",
    "waist_yaw",
    "left_shoulder_roll",
    "right_shoulder_roll",
    "left_hip_pitch",
    "right_hip_pitch",
    "left_elbow_pitch",
    "right_elbow_pitch",
    "left_hip_roll",
    "right_hip_roll",
    "left_elbow_yaw",
    "right_elbow_yaw",
    "left_hip_yaw",
    "right_hip_yaw",
    "left_knee_pitch",
    "right_knee_pitch",
    "left_ankle_pitch",
    "right_ankle_pitch",
    "left_ankle_roll",
    "right_ankle_roll",
)


def gains():
    """按关节名生成 (初始角度, Kp, Kd)，避免相同维数的关节错位。"""
    settings = {"aahead_yaw": (0, 4, 1), "aahead_pitch": (0, 4, 1), "waist_yaw": (0, 200, 5)}
    for side, sign in (("left", -1), ("right", 1)):
        limb = {
            "shoulder_pitch": (0.2, 50, 1),
            "shoulder_roll": (1.3 * sign, 50, 1),
            "elbow_pitch": (0, 50, 1),
            "elbow_yaw": (0.5 * sign, 50, 1),
            "hip_pitch": (-0.2, 200, 5),
            "hip_roll": (0, 200, 5),
            "hip_yaw": (0, 200, 5),
            "knee_pitch": (0.4, 200, 5),
            "ankle_pitch": (-0.2, 50, 2),
            "ankle_roll": (0, 50, 2),
        }
        settings.update({f"{side}_{name}": value for name, value in limb.items()})
    return {name + "_joint": value for name, value in settings.items()}


class T1Policy(JointPD):
    dt = 0.02

    def __init__(self, names, model_file=None):
        settings = gains()
        if len(names) != T1.axes or set(names) != settings.keys():
            raise ValueError("T1 关节名称与部署配置不一致")
        self.rest, self.kp, self.kd = np.array([settings[n] for n in names], dtype=float).T
        self.ids = np.array([names.index(j + "_joint") for j in POLICY_JOINTS])
        self.bounds = np.array(T1.limits)
        self.model_file = model_file
        self.network = (
            WalkNetwork(T1, T1.observations, "exported_policy", normalize=True)
            if model_file is None
            else StudentNetwork(T1, model_file)
        )
        self.reset()

    def reset(self):
        self.history = np.zeros((10, 72), dtype=np.float32)
        self.observation = None
        self.action = np.zeros(T1.actions, dtype=np.float32)
        self.target = self.rest.copy()

    def observe(self, angular, gravity, velocity, q, dq):
        # 每行是完整的一帧。第一次推理时前 9 帧为零，末行是当前观测。
        frame = np.concatenate(
            (
                angular,
                gravity,
                velocity,
                q[self.ids] - self.rest[self.ids],
                dq[self.ids],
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
        if values.shape != (T1.actions,) or not np.isfinite(values).all():
            raise ValueError("T1 策略动作必须是 21 个有限数值")
        self.action = values.clip(-100, 100)
        self.target[:] = self.rest
        self.target[self.ids] += 0.25 * self.action
        return self.target
