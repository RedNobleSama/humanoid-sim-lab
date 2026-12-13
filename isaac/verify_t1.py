"""用可选的 Isaac Lab Python 环境核对 T1 权重解释和临时 USD。无需 GPU、Docker 或 Kit。"""

import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from pxr import Usd, UsdPhysics

from lab.robot import STOP, Robot
from robots import T1

from .booster import make_usd


def verify_network(robot):
    """只允许校验过的上游文件，比较同一批观测下的动作，避免轨迹误差积累。"""
    data = (T1.assets / T1.weights).read_bytes()
    if (
        hashlib.sha256(data).hexdigest()
        != json.loads(T1.manifest.read_text())["files"][T1.weights]["sha256"]
    ):
        raise ValueError("T1 权重与清单不符，拒绝执行")
    torch.set_num_threads(1)
    reference = torch.jit.load(io.BytesIO(data), map_location="cpu").eval()
    errors = []
    with torch.inference_mode():
        for cmd in (STOP, (0.5, 0, 0), (-0.6, 0, 0), (0, 0.5, 0), (0, 0, -0.5)):
            robot.reset()
            for _ in range(100):
                robot.step(cmd)
                obs = torch.from_numpy(robot.policy.observation)
                expected = reference(obs).numpy().reshape(T1.actions)
                diff = np.abs(robot.policy.action - expected)
                if not np.isfinite(diff).all() or diff.max() > 1e-5:
                    raise ValueError(f"第 {len(errors) + 1} 帧与上游推理结果不符")
                errors.append(diff)
    print(
        f"T1 · {len(errors)} 帧 × {T1.actions} 个动作，与 TorchScript 最大绝对差 {np.max(errors):.3g}，平均差 {np.mean(errors):.3g}"
    )


def verify_usd(model):
    with TemporaryDirectory() as folder:
        usd = Usd.Stage.Open(str(make_usd(model, Path(folder) / "t1.usda")))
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
                for link, relation in (
                    (child, joint.GetBody1Rel()),
                    (int(model.body_parentid[child]), joint.GetBody0Rel()),
                ):
                    if [p.name for p in relation.GetTargets()] != [model.body(link).name]:
                        raise ValueError(f"{name} 的父子关系错误")
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                collisions += 1
        count = int(
            np.count_nonzero(
                (model.geom_bodyid > 0) & ((model.geom_contype | model.geom_conaffinity) != 0)
            )
        )
        if (
            roots != [T1.base]
            or len(joints) != T1.axes
            or len(bodies) != T1.axes + 1
            or collisions != count
        ):
            raise ValueError("临时 USD 与原始浮动基座、运动关节或碰撞模型不一致")
        print(
            f"USD · {T1.base} 基座 · {len(joints)} 个关节 · {len(bodies)} 个刚体 · 总质量 {model.body_mass.sum():.4f} kg · {collisions} 个碰撞体"
        )


if __name__ == "__main__":
    robot = Robot(robot=T1.key)
    verify_network(robot)
    verify_usd(robot.model)
