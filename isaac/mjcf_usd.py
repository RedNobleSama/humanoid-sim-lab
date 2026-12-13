"""从锁定的 T1 与 N1 MJCF 生成临时碰撞模型。USD 只供独立物理后端使用。"""

from pathlib import Path

import mujoco as mj
import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics, Vt

from robots import N1, T1

MAX_HULL_VERTICES = 112


def collision_model(reference):
    """只合并固定连接的刚体。保留悬浮基座、浮动关节和 23 个电机的顺序。"""
    spec = reference.spec
    if spec not in (T1, N1):
        raise ValueError("本转换器仅核验了 T1 和 N1")
    spec.check_assets(model_only=True)
    doc = mj.MjSpec.from_file(str(spec.assets / spec.scene))
    doc.compiler.fusestatic = True
    if spec is N1:
        # 两个碰撞网格仍使用鞋底凸包。显示模型和原生 MuJoCo 不受此精简影响。
        for foot in spec.feet:
            doc.mesh(foot).maxhullvert = MAX_HULL_VERTICES
    m = doc.compile()
    original = reference.model
    if (
        m.nbody != spec.axes + 2
        or m.body(1).name != spec.base
        or np.any(m.jnt_pos)
        or [m.joint(i).name for i in range(1, m.njnt)] != reference.names
        or not np.allclose(m.body_mass.sum(), original.body_mass.sum(), rtol=1e-9)
    ):
        raise ValueError("合并固定连接后基座、总质量、轴数或关节顺序发生变化")
    return m


def hull(model, mesh):
    """读取锁定的 MuJoCo 3.12 凸包图，三角面原先使用完整网格的局部顶点编号。"""
    start = model.mesh_graphadr[mesh]
    if start < 0:
        raise ValueError("碰撞网格缺少凸包数据")
    graph = model.mesh_graph[start:]
    nv, nf = map(int, graph[:2])
    if not 4 <= nv <= MAX_HULL_VERTICES or nf != 2 * nv - 4:
        raise ValueError("碰撞凸包的顶点或三角面数量不符合预期")
    # 两个计数值之后为邻接偏移、原网格索引、以 -1 分隔的邻接表、三角面。
    ids = graph[2 + nv : 2 + 2 * nv]
    begin = 2 + 3 * nv + 3 * nf
    triangles = graph[begin : begin + 3 * nf]
    used, faces = np.unique(triangles, return_inverse=True)
    if (
        len(triangles) != 3 * nf
        or not np.array_equal(used, np.sort(ids))
        or used[0] < 0
        or used[-1] >= model.mesh_vertnum[mesh]
    ):
        raise ValueError("碰撞网格与凸包索引不一致")
    xyz = model.mesh_vert[model.mesh_vertadr[mesh] + used].copy()
    return xyz, faces.astype(np.int32).reshape(-1, 3)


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
    elif kind == mj.mjtGeom.mjGEOM_MESH:
        xyz, faces = hull(model, model.geom_dataid[i])
        shape = UsdGeom.Mesh.Define(stage, path)
        shape.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(xyz))
        shape.CreateFaceVertexCountsAttr([3] * len(faces))
        shape.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.ravel()))
        shape.CreateSubdivisionSchemeAttr("none")
        UsdPhysics.MeshCollisionAPI.Apply(shape.GetPrim()).CreateApproximationAttr("convexHull")
    else:
        raise ValueError(f"碰撞形状未支持，geom={i}")
    prim = shape.GetPrim()
    _transform(prim, model.geom_pos[i], model.geom_quat[i])
    if kind == mj.mjtGeom.mjGEOM_BOX:
        UsdGeom.Xformable(prim).AddScaleOp().Set(_vector(size))
    UsdPhysics.CollisionAPI.Apply(prim)


def make_usd(model, destination: Path, spec):
    """复用 MJCF 的刚体质量、惯性主轴、关节、限位和碰撞几何。仅计算一次零位正向运动学。"""
    root_path = "/" + spec.key.upper()
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, root_path).GetPrim()
    stage.SetDefaultPrim(root)
    UsdGeom.Scope.Define(stage, root_path + "/joints")
    data = mj.MjData(model)
    data.qpos[:3] = 0
    mj.mj_kinematics(model, data)
    links = {}
    for body in range(1, model.nbody):
        name = model.body(body).name
        path = f"{root_path}/{name}"
        links[body] = path
        prim = UsdGeom.Xform.Define(stage, path).GetPrim()
        _transform(prim, data.xpos[body], data.xquat[body])
        UsdPhysics.RigidBodyAPI.Apply(prim)
        # 浮动基座必须显式指定。把根标记放在上层 Xform 会让 PhysX 自动选腰部。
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
            raise ValueError("关节轴方向已变更，需重新验证")
        child = model.jnt_bodyid[i]
        parent = model.body_parentid[child]
        joint = UsdPhysics.RevoluteJoint.Define(stage, root_path + "/joints/" + model.joint(i).name)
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
        raise RuntimeError("无法在本机写入临时物理模型")
    return destination


def config(reference, path):
    from isaaclab.assets import ArticulationCfg
    from isaaclab.sim import UsdFileCfg
    from isaaclab_newton.sim.schemas import NewtonArticulationCfg
    from isaaclab_physx.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg

    return ArticulationCfg(
        prim_path="/World/Env_[^/]*/Robot",
        spawn=UsdFileCfg(
            usd_path=str(make_usd(collision_model(reference), path, reference.spec)),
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
