"""用 G1 的真实网格和 MuJoCo 正向运动学还原历史姿态，无策略推理或积分。"""

import base64
import json
from functools import lru_cache

import mujoco as mj
import numpy as np

from .archive import ROOT, digest
from .policy import ASSETS


def binary(array):
    return base64.b64encode(array.tobytes()).decode("ascii")


@lru_cache(maxsize=1)
def model():
    # 始终从项目锁定的模型取网格，CSV 或本地归档都不能提供资产路径。
    files = json.loads((ROOT / "scripts/assets.lock.json").read_text())["files"]
    for name, info in files.items():
        if info["source"] == "unitree_mujoco" and digest(ASSETS / name) != info["sha256"]:
            raise ValueError("模型资源与锁文件不匹配，请运行 ./sim setup")
    m = mj.MjModel.from_xml_path(str(ASSETS / "scene_29dof.xml"))
    # 本模型每个运动刚体对应一个关节，原点就在关节上。网页以此定位选中关节。
    if (
        (m.nq, m.njnt, m.nbody) != (36, 30, 31)
        or not np.array_equal(m.jnt_bodyid, np.arange(1, 31))
        or np.any(m.jnt_pos)
    ):
        raise ValueError("请检查 G1 刚体与关节对应关系")
    return m


def joint_names():
    m = model()
    return [m.joint(i).name for i in range(1, m.njnt)]


def kinematics(m, data, frame):
    data.time = frame["t"]
    data.qpos[:] = [*frame["position"], *frame["quat"], *frame["q"]]
    mj.mj_kinematics(m, data)


def poses(frames):
    m = model()
    data = mj.MjData(m)
    # 每帧 30 个刚体。仅渲染使用 float32，测量和 CLI 保留 CSV 的双精度数值。
    transforms = np.empty((len(frames), m.nbody - 1, 7), dtype="<f4")
    for target, frame in zip(transforms, frames, strict=True):
        kinematics(m, data, frame)
        target[:, :3] = data.xpos[1:]
        target[:, 3:] = data.xquat[1:]
    if not np.isfinite(transforms).all():
        raise ValueError("姿态超出显示范围")
    return binary(transforms)


@lru_cache(maxsize=1)
def meshes():
    """转换到各刚体的本地坐标。只传可视几何，忽略重复的碰撞网格。"""
    m = model()
    parts = []
    if not np.array_equal(m.mesh_face, m.mesh_facenormal):
        raise ValueError("模型的法线与顶点索引不一致")
    for geom in np.flatnonzero(m.geom_group == 1):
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
            raise ValueError("网格超出 G1 回放编码的范围")
        packed = np.rint(np.clip(np.hstack((xyz, normals)), -1, 1) * 32767).astype("<i2")
        parts.append(
            {
                "body": int(m.geom_bodyid[geom] - 1),
                "dark": bool(m.geom_rgba[geom, 0] < 0.4),
                "vertices": binary(packed),
                "triangles": binary(triangles.astype("<u2")),
            }
        )
    return {"parts": parts, "license": (ASSETS / "LICENSE-model").read_text()}
