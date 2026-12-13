"""加速进化 T1，Booster 官方串联踝 23 轴模型。"""

from ..spec import RobotSpec


def policy(names, model_file):
    from .policy import T1Policy

    return T1Policy(names, model_file)


T1 = RobotSpec(
    key="t1",
    label="加速进化 T1",
    port=8936,
    axes=23,
    actions=21,
    observations=720,
    asset_dir="booster_t1",
    lock="robots/booster_t1/assets.lock.json",
    scene="T1_23dof.xml",
    weights="t1_walk.pt",
    sources=("robots/booster_t1/__init__.py", "robots/booster_t1/policy.py", "robots/network.py"),
    base="trunk",
    gyro="angular-velocity",
    acceleration="linear-acceleration",
    accelerometer_site="imu",
    floor="ground",
    knees=("left_knee_pitch_joint", "right_knee_pitch_joint"),
    feet=("left_ankle_roll_link", "right_ankle_roll_link"),
    fall_height=0.41,
    # 此初态双脚离地约 0.9 mm。直接套用通用部署示例的 0.60 m 会穿入地面。
    initial_height=0.68,
    policy=policy,
    student=True,
    lab_ports=(8937, 8938),
    backends=("mujoco", "physx", "newton"),
    limits=((-1.0, 1.0),) * 3,
    reverse=-0.5,
    strafe=0.45,
    approach=0.42,
    brake=0.11,
)
