"""从锁定的 T1 串联踝 MJCF 生成临时碰撞模型。USD 只供独立物理后端使用。"""

from pathlib import Path

import mujoco as mj
import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics


def _vector(value):
    return Gf.Vec3f(*map(float, value))


def _rotation(wxyz):
    return Gf.Quatf(*map(float, wxyz))


def _transform(prim, position, rotation):
    xform = UsdGeom.Xformable(prim)
    xform.AddTranslateOp().Set(Gf.Vec3d(*map(float, position)))
    xform.AddOrientOp().Set(_rotation(rotation))


def _collision(stage, path, model, i):
    kind, size = model.geom_type[i], model.geom_size[i]
    if kind == mj.mjtGeom.mjGEOM_BOX:
        shape = UsdGeom.Cube.Define(stage, path)
        shape.CreateSizeAttr(2.0)
    elif kind == mj.mjtGeom.mjGEOM_CYLINDER:
        shape = UsdGeom.Cylinder.Define(stage, path)
        shape.CreateRadiusAttr(float(size[0]))
        shape.CreateHeightAttr(float(size[1]) * 2)
        shape.CreateAxisAttr("Z")
    elif kind == mj.mjtGeom.mjGEOM_SPHERE:
        shape = UsdGeom.Sphere.Define(stage, path)
        shape.CreateRadiusAttr(float(size[0]))
    else:
        raise ValueError(f"T1 碰撞形状未支持，geom={i}")
    prim = shape.GetPrim()
    _transform(prim, model.geom_pos[i], model.geom_quat[i])
    if kind == mj.mjtGeom.mjGEOM_BOX:
        UsdGeom.Xformable(prim).AddScaleOp().Set(_vector(size))
    UsdPhysics.CollisionAPI.Apply(prim)


def make_usd(model, destination: Path):
    """复用 MJCF 的刚体质量、惯性主轴、关节、限位和碰撞几何。仅计算一次零位正向运动学。"""
    if model.nu != 23 or model.body(1).name != "trunk" or np.any(model.jnt_pos):
        raise ValueError("需要 Booster T1 串联踝模型与零偏置铰链")
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/T1").GetPrim()
    stage.SetDefaultPrim(root)
    UsdGeom.Scope.Define(stage, "/T1/joints")
    data = mj.MjData(model)
    data.qpos[:3] = 0
    mj.mj_kinematics(model, data)
    links = {}
    for body in range(1, model.nbody):
        name = model.body(body).name
        # 固定相机坐标系没有惯性、碰撞形状或运动关节。
        if name == "head_realsense_rgb_link" and model.body_mass[body] == 0:
            continue
        path = f"/T1/{name}"
        links[body] = path
        prim = UsdGeom.Xform.Define(stage, path).GetPrim()
        _transform(prim, data.xpos[body], data.xquat[body])
        UsdPhysics.RigidBodyAPI.Apply(prim)
        # 浮动基座必须明确是 trunk。把根标记放在上层 Xform 会让 PhysX 自动选腰部。
        if body == 1:
            UsdPhysics.ArticulationRootAPI.Apply(prim)
        mass = UsdPhysics.MassAPI.Apply(prim)
        mass.CreateMassAttr(float(model.body_mass[body]))
        mass.CreateCenterOfMassAttr(_vector(model.body_ipos[body]))
        mass.CreateDiagonalInertiaAttr(_vector(model.body_inertia[body]))
        mass.CreatePrincipalAxesAttr(_rotation(model.body_iquat[body]))
    for i in range(model.ngeom):
        body = model.geom_bodyid[i]
        if body and (model.geom_contype[i] or model.geom_conaffinity[i]):
            _collision(stage, f"{links[body]}/collision_{i}", model, i)

    for i in range(1, model.njnt):
        axis = model.jnt_axis[i]
        dim = int(np.argmax(axis))
        if not np.array_equal(axis, np.eye(3)[dim]):
            raise ValueError("T1 关节轴方向已变更，需重新验证")
        child = model.jnt_bodyid[i]
        parent = model.body_parentid[child]
        joint = UsdPhysics.RevoluteJoint.Define(stage, "/T1/joints/" + model.joint(i).name)
        joint.CreateBody0Rel().SetTargets([links[parent]])
        joint.CreateBody1Rel().SetTargets([links[child]])
        joint.CreateLocalPos0Attr(_vector(model.body_pos[child]))
        joint.CreateLocalRot0Attr(_rotation(model.body_quat[child]))
        joint.CreateLocalPos1Attr(Gf.Vec3f(0))
        joint.CreateLocalRot1Attr(Gf.Quatf(1))
        joint.CreateAxisAttr("XYZ"[dim])
        lo, hi = np.rad2deg(model.jnt_range[i])
        joint.CreateLowerLimitAttr(float(lo))
        joint.CreateUpperLimitAttr(float(hi))
    if not stage.GetRootLayer().Export(str(destination)):
        raise RuntimeError("无法在本机写入 T1 物理模型")
    return destination


def config(reference, path):
    from isaaclab.assets import ArticulationCfg
    from isaaclab.sim import UsdFileCfg
    from isaaclab_newton.sim.schemas import NewtonArticulationCfg
    from isaaclab_physx.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg

    return ArticulationCfg(
        prim_path="/World/Env_[^/]*/Robot",
        spawn=UsdFileCfg(
            usd_path=str(make_usd(reference.model, path)),
            rigid_props=PhysxRigidBodyCfg(
                disable_gravity=False,
                linear_damping=0.0,
                angular_damping=0.0,
                max_depenetration_velocity=1.0,
            ),
            articulation_props=[
                PhysxArticulationCfg(
                    enabled_self_collisions=False,
                    solver_position_iteration_count=8,
                    solver_velocity_iteration_count=4,
                ),
                NewtonArticulationCfg(self_collision_enabled=False),
            ],
            fix_root_link=False,
        ),
        actuators={},
    )
