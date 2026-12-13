"""适配 Booster Robotics 的 t1_walk。仅用于本地仿真。

关节顺序、增益和观测约定来自 booster_deploy 的 T1WalkControllerCfg
和 LocomotionPolicy。上游版本、协议和对照方法见 docs/robots.md。
"""

import hashlib
import io
import json
from itertools import pairwise
from zipfile import ZipFile

import numpy as np

from ..control import JointPD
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


class WalkNetwork:
    """只读取锁定版本的 float32 张量，不执行 TorchScript 代码或反序列化 pickle。

    张量位置与网络结构只对这份文件成立。换版需重做与上游模型的逐帧比对。
    """

    def __init__(self):
        raw = (T1.assets / T1.weights).read_bytes()
        expected = json.loads(T1.manifest.read_text())["files"][T1.weights]["sha256"]
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError("T1 权重校验失败，请运行 ./sim setup --robot t1")
        with ZipFile(io.BytesIO(raw)) as archive:

            def tensor(key):
                return np.frombuffer(archive.read(f"exported_policy/data/{key}"), dtype="<f4")

            # 导出顺序是四组权重/偏置，然后是均值、方差、标准差和计数。
            widths = (720, 512, 256, 128, 21)
            self.layers = [
                (tensor(2 * i).reshape(out, width), tensor(2 * i + 1).reshape(out))
                for i, (width, out) in enumerate(pairwise(widths))
            ]
            self.mean = tensor(8).reshape(720)
            self.scale = tensor(10).reshape(720) + np.float32(1e-8)

    def __call__(self, observation):
        x = np.asarray(observation, dtype=np.float32)
        if x.shape != (720,) or not np.isfinite(x).all():
            raise ValueError("T1 需要 720 个有限观测值")
        x = (x - self.mean) / self.scale
        for index, (weight, bias) in enumerate(self.layers):
            # 单样本矩阵向量积，避免在不同 BLAS 线程数之间切换。
            x = np.einsum("ij,j->i", weight, x) + bias
            if index < len(self.layers) - 1:
                negative = x < 0
                x[negative] = np.expm1(x[negative])  # ELU，alpha=1
        return x


class T1Policy(JointPD):
    dt = 0.02
    model_file = None  # 这是官方策略，不是本地训练的学生网络。

    def __init__(self, names):
        settings = gains()
        if len(names) != T1.axes or set(names) != settings.keys():
            raise ValueError("T1 关节名称与部署配置不一致")
        self.rest, self.kp, self.kd = np.array([settings[n] for n in names], dtype=float).T
        self.ids = np.array([names.index(j + "_joint") for j in POLICY_JOINTS])
        self.bounds = np.array(T1.limits)
        self.network = WalkNetwork()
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
