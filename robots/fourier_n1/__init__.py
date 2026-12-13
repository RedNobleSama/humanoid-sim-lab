"""傅利叶 N1。使用 FFTAI 同一次提交中的 refined MJCF 与 13 维行走策略。"""

from ..spec import RobotSpec


def policy(names, model_file):
    from .policy import N1Policy

    return N1Policy(names, model_file)


N1 = RobotSpec(
    key="n1",
    label="傅利叶 N1",
    port=8939,
    axes=23,
    actions=13,
    observations=960,
    asset_dir="fourier_n1",
    lock="robots/fourier_n1/assets.lock.json",
    scene="mjcf/scene.xml",
    weights="policy/policy_jit_walk_refine.pt",
    sources=("robots/fourier_n1/__init__.py", "robots/fourier_n1/policy.py", "robots/network.py"),
    base="base_link",
    gyro="angular-velocity",
    acceleration="linear-acceleration",
    floor="floor",
    knees=("left_knee_pitch_joint", "right_knee_pitch_joint"),
    feet=("left_foot_pitch_link", "right_foot_pitch_link"),
    fall_height=0.41,
    initial_height=None,
    lab_ports=(8940, 8941),
    backends=("mujoco", "physx", "newton"),
    visual_group=2,
    policy=policy,
    student=True,
    model_source="https://github.com/FFTAI/Wiki-GRx-Mujoco/tree/5c30ece8683a3fe48f903adfa5bb355f6bfb2c9c/robots/N1",
    strafe=0.3,
    approach=0.20,
    brake=0.075,
    mesh_tones=(0.05, 0.39),
)
