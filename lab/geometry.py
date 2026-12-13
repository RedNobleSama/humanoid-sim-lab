"""用所选机型的真实网格和 MuJoCo 正向运动学还原历史姿态，无策略推理或积分。"""

import base64
from functools import lru_cache

import mujoco as mj
import numpy as np

from robots import DEFAULT, get_robot


def binary(array):
    return base64.b64encode(array.tobytes()).decode("ascii")


@lru_cache(maxsize=8)
def model(robot=DEFAULT):
    # 只加载注册表里的官方模型。CSV / 归档 / HTTP 不提供模型路径。
    spec = get_robot(robot)
    spec.check_assets(model_only=True)
    m = spec.load_model()
    if (m.nq, m.njnt) != (spec.axes + 7, spec.axes + 1) or np.any(m.jnt_pos):
        raise ValueError(f"请检查 {spec.label} 的刚体与关节对应关系")
    return m


def joint_names(robot=DEFAULT):
    m = model(robot)
    return [m.joint(i).name for i in range(1, m.njnt)]


def layout(robot=DEFAULT):
    """部分机型含有固定的相机或 IMU 刚体。渲染索引不能用关节序号加一推断。"""
    spec, m = get_robot(robot), model(robot)
    return {
        "parents": (m.body_parentid[1:] - 1).tolist(),
        "jointBodies": (m.jnt_bodyid[1:] - 1).tolist(),
        "feet": [m.body(foot).id - 1 for foot in spec.feet],
        "fallHeight": spec.fall_height,
    }


def kinematics(m, data, frame):
    data.time = frame["t"]
    data.qpos[:] = [*frame["position"], *frame["quat"], *frame["q"]]
    mj.mj_kinematics(m, data)


def poses(frames, robot=DEFAULT):
    m = model(robot)
    data = mj.MjData(m)
    # 跳过 world，保留没有铰链的刚体。仅渲染使用 float32，测量和 CLI 保留 CSV 的双精度数值。
    transforms = np.empty((len(frames), m.nbody - 1, 7), dtype="<f4")
    for target, frame in zip(transforms, frames, strict=True):
        kinematics(m, data, frame)
        target[:, :3] = data.xpos[1:]
        target[:, 3:] = data.xquat[1:]
    if not np.isfinite(transforms).all():
        raise ValueError("姿态超出显示范围")
    return binary(transforms)


@lru_cache(maxsize=8)
def meshes(robot=DEFAULT):
    """转换到各刚体的本地坐标。只传可视几何，忽略重复的碰撞网格。"""
    m = model(robot)
    parts = []
    if not np.array_equal(m.mesh_face, m.mesh_facenormal):
        raise ValueError("模型的法线与顶点索引不一致")
    spec = get_robot(robot)
    for geom in np.flatnonzero(m.geom_group == spec.visual_group):
        mesh = m.geom_dataid[geom]
        first, count = m.mesh_vertadr[mesh], m.mesh_vertnum[mesh]
        tri, size = m.mesh_faceadr[mesh], m.mesh_facenum[mesh]
        ni = m.mesh_normaladr[mesh]
        rotation = np.empty(9)
        mj.mju_quat2Mat(rotation, m.geom_quat[geom])
        rotation = rotation.reshape(3, 3).T
        xyz = m.mesh_vert[first : first + count] @ rotation + m.geom_pos[geom]
        normals = m.mesh_normal[ni : ni + count] @ rotation
        triangles = m.mesh_face[tri : tri + size]
        if np.abs(xyz).max() > 1 or triangles.max() > 65535 or triangles.min() < 0:
            raise ValueError("网格超出回放编码的范围")
        packed = np.rint(np.clip(np.hstack((xyz, normals)), -1, 1) * 32767).astype("<i2")
        parts.append(
            {
                "body": int(m.geom_bodyid[geom] - 1),
                "dark": bool(m.geom_rgba[geom, 0] < 0.4),
                "shade": float(np.interp(m.geom_rgba[geom, 0], spec.mesh_tones, [1, 0]))
                if spec.mesh_tones
                else None,
                "vertices": binary(packed),
                "triangles": binary(triangles.astype("<u2")),
            }
        )
    return {
        "robot": robot,
        "parts": parts,
        "license": (spec.model_source + "\n" if spec.model_source else "")
        + (spec.assets / "LICENSE-model").read_text(),
    }
