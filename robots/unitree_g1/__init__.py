"""宇树 G1。保留原有模型目录、部署参数与学生策略入口。"""

from ..spec import RobotSpec


def policy(names, model_file):
    from lab.policy import VelocityPolicy

    return VelocityPolicy(model_file)


G1 = RobotSpec(
    key="g1",
    label="宇树 G1",
    port=8929,
    axes=29,
    actions=29,
    observations=480,
    asset_dir="unitree",
    lock="scripts/assets.lock.json",
    scene="scene_29dof.xml",
    weights="policy.onnx",
    sources=("robots/unitree_g1/__init__.py", "lab/policy.py"),
    base="pelvis",
    gyro="imu_gyro",
    acceleration="imu_acc",
    floor="floor",
    knees=("left_knee_joint", "right_knee_joint"),
    feet=("left_ankle_roll_link", "right_ankle_roll_link"),
    fall_height=0.48,
    initial_height=None,
    policy=policy,
    lab_ports=(8934, 8935),
    backends=("mujoco", "physx", "newton"),
    student=True,
)
