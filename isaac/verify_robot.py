"""用可选的 Isaac Lab Python 环境核对 T1 或 N1 权重解释和临时 USD。无需 GPU、Docker 或 Kit。"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import mujoco as mj
import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics

from lab.robot import Robot

from .mjcf_usd import collision_model, hull, make_usd
from .verify_network import verify_network


def verify_fusion(robot, model):
    """合并惯量后，原关节在多组姿态的锚点、轴、质心与广义质量矩阵都应保持。"""
    original = robot.model
    np.testing.assert_allclose(original.dof_armature, model.dof_armature)
    np.testing.assert_allclose(original.jnt_range, model.jnt_range)
    gap = 0.0
    rng = np.random.default_rng(7)
    rests = [robot.policy.target, np.zeros(model.nu)]
    for angles in [*rests, *rng.uniform(*model.jnt_range[1:].T, size=(8, model.nu))]:
        snapshots = []
        for m in (original, model):
            d = mj.MjData(m)
            d.qpos[7:] = angles
            mj.mj_forward(m, d)
            mass = np.empty((m.nv, m.nv))
            mj.mj_fullM(m, d, mass)
            snapshots.append((mass, d.xanchor.copy(), d.xaxis.copy(), d.subtree_com[1].copy()))
        for a, b in zip(*snapshots, strict=True):
            np.testing.assert_allclose(a, b, atol=1e-6, rtol=0)
        gap = max(gap, np.abs(snapshots[0][0] - snapshots[1][0]).max())
    print(f"固定刚体合并 · 10 组姿态 · 质量矩阵最大元素差 {gap:.3g}")


def verify_usd(robot):
    robot.reset()
    spec = robot.spec
    model = collision_model(robot)
    verify_fusion(robot, model)
    with TemporaryDirectory() as folder:
        usd = Usd.Stage.Open(str(make_usd(model, Path(folder) / "collision.usda", spec)))
        roots, bodies, joints, collisions = [], [], [], 0
        for prim in usd.Traverse():
            name = prim.GetName()
            if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
                roots.append(name)
            if prim.HasAPI(UsdPhysics.MassAPI):
                bodies.append(name)
                mass = UsdPhysics.MassAPI(prim)
                source = model.body(name)
                np.testing.assert_allclose(mass.GetMassAttr().Get(), source.mass[0], rtol=1e-6)
                np.testing.assert_allclose(mass.GetCenterOfMassAttr().Get(), source.ipos, atol=1e-7)
                np.testing.assert_allclose(
                    mass.GetDiagonalInertiaAttr().Get(), source.inertia, rtol=1e-6
                )
                orientation = mass.GetPrincipalAxesAttr().Get()
                np.testing.assert_allclose(
                    [orientation.GetReal(), *orientation.GetImaginary()], source.iquat, atol=1e-7
                )
            if prim.IsA(UsdPhysics.RevoluteJoint):
                joints.append(name)
                joint = UsdPhysics.RevoluteJoint(prim)
                limits = [joint.GetLowerLimitAttr().Get(), joint.GetUpperLimitAttr().Get()]
                np.testing.assert_allclose(np.deg2rad(limits), model.joint(name).range, atol=1e-6)
                child = int(model.joint(name).bodyid[0])
                np.testing.assert_allclose(
                    joint.GetLocalPos0Attr().Get(), model.body_pos[child], atol=1e-7
                )
                axis = "XYZ".index(joint.GetAxisAttr().Get())
                np.testing.assert_array_equal(np.eye(3)[axis], model.joint(name).axis)
                for link, relation in (
                    (child, joint.GetBody1Rel()),
                    (int(model.body_parentid[child]), joint.GetBody0Rel()),
                ):
                    if [p.name for p in relation.GetTargets()] != [model.body(link).name]:
                        raise ValueError(f"{name} 的父子关系错误")
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                collisions += 1
                if prim.IsA(UsdGeom.Mesh):
                    mesh = UsdGeom.Mesh(prim)
                    geom = int(name.rsplit("_", 1)[-1])
                    vertices, triangles = hull(model, model.geom_dataid[geom])
                    np.testing.assert_allclose(mesh.GetPointsAttr().Get(), vertices, atol=1e-7)
                    np.testing.assert_array_equal(
                        mesh.GetFaceVertexIndicesAttr().Get(), triangles.ravel()
                    )
                    if (
                        UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get()
                        != "convexHull"
                    ):
                        raise ValueError("脚底网格需要凸包碰撞")
                    print(
                        f"{prim.GetParent().GetName()} · 凸包 {len(vertices)} 点 · {len(triangles)} 面"
                    )
        count = int(
            np.count_nonzero(
                (model.geom_bodyid > 0) & ((model.geom_contype | model.geom_conaffinity) != 0)
            )
        )
        if (
            roots != [spec.base]
            or len(joints) != spec.axes
            or len(bodies) != spec.axes + 1
            or collisions != count
        ):
            raise ValueError("临时 USD 与原始浮动基座、运动关节或碰撞模型不一致")
        print(
            f"USD · {spec.base} 基座 · {len(joints)} 个关节 · {len(bodies)} 个刚体 · 总质量 {model.body_mass.sum():.4f} kg · {collisions} 个碰撞体"
        )


def verify(key):
    robot = Robot(robot=key)
    verify_network(robot)
    verify_usd(robot)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", choices=("t1", "n1"), required=True)
    verify(parser.parse_args().robot)
