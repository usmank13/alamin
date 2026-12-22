"""Isaac Sim spike for the forest carrier: does the RCU75-class tracked carrier
(scripts/forest_masticator.py) drive acceptably under PhysX?

    # 1. export (eval venv: MuJoCo + pxr): carrier + a forest patch with bumps, trees, rocks
    python scripts/forest_isaac_spike.py export OUT
    # 2. drive (Isaac Sim python): scripted track commands, measurements, frames
    ~/isaacsim-6.1/verified/python.sh scripts/forest_isaac_spike.py drive OUT

The carrier is exported through the same MuJoCo-to-USD articulation path as the
gen3 rover (scene_pipeline.inicio_usd), extended here for what this robot has
and the rover does not: prismatic suspension joints, anonymous roller hinges and
a fixed link with its own mass (the mulching head). Every track station is a hub
with 16 passive rollers, the MuJoCo surrogate for track shear.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
ROBOT = Path.home() / "construction-sim/runs/forest-masticator/robot-bogie"
PATCH = np.array([[-14.0, -7.0], [16.0, 7.0]])
START = (-8.0, 0.0)
# Bumps across the straight lane: (x, height m, half length along x m, y-span or None = full width)
ROLLER_MASS_KG = 2.0  # PhysX only; MuJoCo keeps 0.15 kg (0 keeps the MuJoCo value)
# The scripted drive: (phase, forward m/s, yaw rate rad/s, seconds)
PHASES = [("settle", 0.0, 0.0, 2.0), ("straight", 0.48, 0.0, 16.0), ("stop", 0.0, 0.0, 2.0),
          ("pivot", 0.0, 0.45, 14.0), ("stop2", 0.0, 0.0, 2.0), ("reverse", -0.30, 0.0, 10.0),
          ("stop3", 0.0, 0.0, 2.0), ("bumps", 0.48, 0.0, 24.0)]
# The drum's lowest point is ~3 cm off flat ground and the head is fixed, so ridges are
# kept low; the last one is under the left track only (roll).
BUMPS = [(2.0, 0.04, 0.30, None), (4.5, 0.06, 0.35, None), (7.0, 0.08, 0.30, (0.2, 1.4))]


def heights(xs, ys, seed=5):
    """The forest floor's undulation plus explicit bumps across the test lane."""
    from scipy.ndimage import gaussian_filter

    rng = np.random.default_rng(seed)
    z = 0.045 * gaussian_filter(rng.normal(size=(len(ys), len(xs))), 14) / 0.02
    z = np.clip(z, -0.06, 0.06)
    X, Y = np.meshgrid(xs, ys)
    for x0, h, half, span in BUMPS:
        profile = h * np.clip(1 - ((X - x0) / half) ** 2, 0, None)
        if span is not None:
            profile *= (Y > span[0]) & (Y < span[1])
        z += profile
    return z


# ---------------------------------------------------------------- export (MuJoCo + pxr)


def _articulation(stage, model, data, material, label):
    """scene_pipeline.inicio_usd._articulation, plus prismatic joints, generated
    names for anonymous joints, and fixed links that carry mass (own rigid body
    with a fixed joint)."""
    import mujoco as mj
    from pxr import Sdf, Tf, UsdGeom, UsdPhysics
    from scipy.spatial.transform import Rotation

    from scene_pipeline.inicio_usd import _body, _class, _collider, _mesh, _pose, _vec
    from pxr import Gf

    def quat(rotation):
        x, y, z, w = rotation.as_quat()
        return Gf.Quatf(float(w), _vec((x, y, z)))

    robot = "/World/Robot"
    UsdGeom.Xform.Define(stage, robot)
    root = model.body("element/chassis").id
    paths, parents, joints = {}, {}, {}
    groups = {}
    for i in range(root, model.nbody):
        if model.body_rootid[i] != root:
            continue
        name = model.body(i).name
        short = name.removeprefix("element/")
        path = robot + "/" + Tf.MakeValidIdentifier(short)
        parent = model.body_parentid[i]
        paths[i] = parents[name] = parents[short] = path
        body = _body(stage, path, model, data, name)
        if "_roller_" in short and ROLLER_MASS_KG:
            # PhysX: 0.15 kg rollers under a 3.2 t chassis make a 20000:1 mass ratio in one
            # articulation; heavier rollers (track pads weigh more than that anyway) keep it solvable.
            scale = ROLLER_MASS_KG / float(model.body_mass[i])
            mass = UsdPhysics.MassAPI(body.GetPrim())
            mass.GetMassAttr().Set(ROLLER_MASS_KG)
            mass.GetDiagonalInertiaAttr().Set(_vec(model.body_inertia[i] * scale))
        rel = Rotation.from_quat(model.body_quat[i], scalar_first=True)
        if i == root:
            UsdPhysics.ArticulationRootAPI.Apply(body.GetPrim())
            prim = body.GetPrim()
            prim.CreateAttribute("physxArticulation:solverPositionIterationCount", Sdf.ValueTypeNames.Int).Set(64)
            prim.CreateAttribute("physxArticulation:solverVelocityIterationCount", Sdf.ValueTypeNames.Int).Set(8)
        elif model.body_jntnum[i] == 0:
            joint = UsdPhysics.FixedJoint.Define(stage, robot + "/joints/" + Tf.MakeValidIdentifier(short) + "_fixed")
            joint.CreateBody0Rel().SetTargets([paths[parent]])
            joint.CreateBody1Rel().SetTargets([path])
            joint.CreateLocalPos0Attr(_vec(model.body_pos[i]))
            joint.CreateLocalRot0Attr(quat(rel))
            joint.CreateLocalPos1Attr(_vec((0, 0, 0)))
            joint.CreateLocalRot1Attr(quat(Rotation.identity()))
        else:
            j = model.body_jntadr[i]
            kind = int(model.jnt_type[j])
            HINGE, SLIDE = int(mj.mjtJoint.mjJNT_HINGE), int(mj.mjtJoint.mjJNT_SLIDE)
            if model.body_jntnum[i] != 1 or kind not in (HINGE, SLIDE):
                raise ValueError(f"Unsupported joint on {name}")
            logical = model.joint(j).name or (name + "_joint")
            dof = Tf.MakeValidIdentifier(logical.removeprefix("element/")) + (
                "_hinge" if kind == HINGE else "_slide")
            joints[logical] = dof
            cls = UsdPhysics.RevoluteJoint if kind == HINGE else UsdPhysics.PrismaticJoint
            joint = cls.Define(stage, robot + "/joints/" + dof)
            joint.CreateBody0Rel().SetTargets([paths[parent]])
            joint.CreateBody1Rel().SetTargets([path])
            axis = model.jnt_axis[j]
            y = np.cross(axis, np.eye(3)[np.argmin(abs(axis))])
            y /= np.linalg.norm(y)
            basis = Rotation.from_matrix(np.column_stack((axis, y, np.cross(axis, y))))
            anchor = model.jnt_pos[j]
            joint.CreateAxisAttr("X")
            joint.CreateLocalPos1Attr(_vec(anchor))
            joint.CreateLocalPos0Attr(_vec(model.body_pos[i] + rel.apply(anchor)))
            joint.CreateLocalRot1Attr(quat(basis))
            joint.CreateLocalRot0Attr(quat(rel * basis))
            angular = kind == HINGE
            unit = np.degrees if angular else (lambda v: v)
            per_unit = np.radians if angular else (lambda v: v)
            if model.jnt_limited[j]:
                lo, hi = unit(model.jnt_range[j])
                joint.CreateLowerLimitAttr(float(lo))
                joint.CreateUpperLimitAttr(float(hi))
            k = model.jnt_stiffness[j]
            d = model.dof_damping[model.jnt_dofadr[j]]
            spring = k * model.qpos_spring[model.jnt_qposadr[j]]
            motors = np.flatnonzero((model.actuator_trntype == mj.mjtTrn.mjTRN_JOINT) & (model.actuator_trnid[:, 0] == j))
            drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "angular" if angular else "linear")
            if len(motors):
                a, = motors
                kp = -model.actuator_biasprm[a, 1]
                k += kp
                d -= model.actuator_biasprm[a, 2]
                spring += kp * data.ctrl[a]
                if model.actuator_forcelimited[a]:
                    drive.CreateMaxForceAttr(float(max(abs(model.actuator_forcerange[a]))))
            drive.CreateStiffnessAttr(float(per_unit(k)))
            drive.CreateDampingAttr(float(per_unit(d)))
            drive.CreateTargetPositionAttr(float(unit(spring / k)) if k else 0.0)
            drive.CreateTargetVelocityAttr(0.0)
            if angular:
                # PhysX caps articulation joint speed (physxJoint:maxJointVelocity, deg/s); a roller
                # spins at ~400 deg/s while the carrier pivots and the drum at ~2000 deg/s.
                joint.GetPrim().CreateAttribute("physxJoint:maxJointVelocity", Sdf.ValueTypeNames.Float).Set(5000.0)
        for g in range(model.body_geomadr[i], model.body_geomadr[i] + model.body_geomnum[i]):
            geom = path + "/geom_" + str(g)
            kind = mj.mjtGeom(model.geom_type[g])
            size = model.geom_size[g]
            if kind == mj.mjtGeom.mjGEOM_MESH:
                m = model.geom_dataid[g]
                v, f = model.mesh_vertadr[m], model.mesh_faceadr[m]
                shape = _mesh(stage, geom, model.mesh_vert[v:v + model.mesh_vertnum[m]],
                              model.mesh_face[f:f + model.mesh_facenum[m]], model.geom_rgba[g])
            elif kind == mj.mjtGeom.mjGEOM_BOX:
                shape = UsdGeom.Cube.Define(stage, geom)
                shape.CreateSizeAttr(2.0)
            elif kind in (mj.mjtGeom.mjGEOM_CYLINDER, mj.mjtGeom.mjGEOM_CAPSULE):
                shape = (UsdGeom.Cylinder if kind == mj.mjtGeom.mjGEOM_CYLINDER else UsdGeom.Capsule).Define(stage, geom)
                shape.CreateRadiusAttr(float(size[0]))
                shape.CreateHeightAttr(float(2 * size[1]))
            elif kind == mj.mjtGeom.mjGEOM_SPHERE:
                shape = UsdGeom.Sphere.Define(stage, geom)
                shape.CreateRadiusAttr(float(size[0]))
            else:
                raise ValueError(f"Unsupported robot geometry {kind} in {name}")
            _pose(shape, model.geom_pos[g], model.geom_quat[g])
            if kind == mj.mjtGeom.mjGEOM_BOX:
                shape.AddScaleOp().Set(_vec(size))
            shape.CreateDisplayColorAttr([_vec(model.geom_rgba[g, :3])])
            _class(shape.GetPrim(), label)
            if model.geom_contype[g] or model.geom_conaffinity[g]:
                if kind == mj.mjtGeom.mjGEOM_MESH:
                    UsdPhysics.MeshCollisionAPI.Apply(shape.GetPrim()).CreateApproximationAttr("convexHull")
                _collider(shape, material, hidden=model.geom_group[g] == 3)
                bits = (int(model.geom_contype[g]), int(model.geom_conaffinity[g]))
                if bits not in groups:
                    groups[bits] = UsdPhysics.CollisionGroup.Define(stage, f"{robot}/filters/mask_{bits[0]}_{bits[1]}")
                groups[bits].GetCollidersCollectionAPI().CreateIncludesRel().AddTarget(shape.GetPath())
            elif model.geom_group[g] == 3:
                shape.CreateVisibilityAttr("invisible")
    for (ka, ma), a in groups.items():
        for (kb, mb), b in groups.items():
            if not (ka & mb or kb & ma):
                a.CreateFilteredGroupsRel().AddTarget(b.GetPath())
    return paths[root], parents, joints


def rig(profile, width=320, height=240):
    """The carrier's five cameras as a sim_harness CameraRig (optical frames), plus an exterior view."""
    from scipy.spatial.transform import Rotation

    from sim_harness.camera_rig import CameraRig, CameraSpec

    cams = []
    for name, c in profile["cameras"].items():
        q_mj = Rotation.from_quat(c["quaternion_wxyz"], scalar_first=True)
        q_opt = (q_mj * Rotation.from_euler("x", 180, degrees=True)).as_quat(scalar_first=True)
        f = height / (2 * math.tan(math.radians(c["fovy_deg"]) / 2))
        cams.append(CameraSpec(name=name, width=width, height=height, fx=f, fy=f, cx=(width - 1) / 2,
                               cy=(height - 1) / 2, parent="chassis", position=tuple(c["position_m"]),
                               quaternion_wxyz=tuple(q_opt), modalities=("rgb", "depth")))
    eye, target = np.array([-5.5, -5.0, 3.2]), np.array([0.6, 0.0, 0.0])
    fwd = (target - eye) / np.linalg.norm(target - eye)
    right = np.cross(fwd, [0, 0, 1])
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    q = Rotation.from_matrix(np.column_stack([right, down, fwd])).as_quat(scalar_first=True)
    cams.append(CameraSpec(name="exterior", width=640, height=360, fx=430.0, fy=430.0, cx=319.5, cy=179.5,
                           parent="chassis", position=tuple(eye), quaternion_wxyz=tuple(q), modalities=("rgb",)))
    return CameraRig(tuple(cams))


def compose(out: Path):
    """The carrier on the patch's heightfield in MuJoCo, settled."""
    import mujoco as mj

    from scene_pipeline.agriculture import compile_environment, compose_robot

    xs = np.arange(PATCH[0, 0], PATCH[1, 0] + 1e-6, 0.1)
    ys = np.arange(PATCH[0, 1], PATCH[1, 1] + 1e-6, 0.1)
    z = heights(xs, ys)
    np.savez_compressed(out / "terrain_full.npz", elevation_m=z.astype(np.float32))
    env, _ = compile_environment(dict(terrain=dict(file="terrain_full.npz", bounds_m=PATCH.tolist()), instances=[],
                                      class_names={}, rows=[]), out)
    (out / "terrain_full.npz").unlink()
    profile = json.loads((ROBOT / "robot_profile.json").read_text())
    _, model, data = compose_robot(env, mj.MjSpec.from_zip(str(ROBOT / "robot.mjz")), profile,
                                   dict(position_m=list(START), yaw_rad=0.0), PATCH)
    for _ in range(400):  # settle on the suspension so the export starts at rest
        mj.mj_step(model, data)
    return xs, ys, z, profile, model, data


def mujoco_reference(out: Path):
    """The same scripted phases in MuJoCo, for comparison."""
    import mujoco as mj

    from scene_pipeline.agriculture_drive import wheel_targets

    out.mkdir(parents=True, exist_ok=True)
    _, _, _, profile, m, d = compose(out)
    body = m.body("element/chassis").id
    motors = [m.actuator("element/" + w["id"]).id for w in profile["wheels"]]
    trace = []
    for phase, v, w, seconds in PHASES:
        d.ctrl[motors] = wheel_targets(profile, v, w)[0]
        for k in range(int(round(seconds / m.opt.timestep))):
            mj.mj_step(m, d)
            if k % 25 == 0:
                w0, x, y, zq = d.xquat[body]
                trace.append(dict(phase=phase, t=float(d.time), x=float(d.xpos[body, 0]), y=float(d.xpos[body, 1]),
                                  z=float(d.xpos[body, 2]),
                                  yaw=math.atan2(2 * (w0 * zq + x * y), 1 - 2 * (y * y + zq * zq)),
                                  pitch=math.asin(max(-1, min(1, 2 * (w0 * y - zq * x)))),
                                  roll=math.atan2(2 * (w0 * x + y * zq), 1 - 2 * (x * x + y * y)), v=v, w=w))
    result = metrics(trace, profile)
    (out / "mujoco-reference.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


def export(out: Path):
    from dataclasses import asdict

    sys.path.insert(0, str(REPO / "scripts"))

    import mujoco as mj
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

    from build_two_fields import vegetation
    from scene_pipeline.agriculture import compile_environment, compose_robot
    from scene_pipeline.inicio_usd import _collider, _mesh, _pose
    from sim_harness.camera_backends import add_usd_cameras

    out.mkdir(parents=True, exist_ok=True)
    xs, ys, z, profile, model, data = compose(out)

    stage = Usd.Stage.CreateNew(str(out / "scene.usdc"))
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    scene = UsdPhysics.Scene.Define(stage, "/World/Physics")
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    scene.CreateGravityMagnitudeAttr(9.81)
    scene.GetPrim().CreateAttribute("physxScene:timeStepsPerSecond", Sdf.ValueTypeNames.UInt).Set(500)
    material = UsdShade.Material.Define(stage, "/World/Surface")
    contact = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    contact.CreateStaticFrictionAttr(0.95)
    contact.CreateDynamicFrictionAttr(0.95)
    contact.CreateRestitutionAttr(0.0)
    UsdLux.DomeLight.Define(stage, "/World/Light").CreateIntensityAttr(700.0)
    sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
    sun.CreateIntensityAttr(2600)
    sun.AddRotateXYZOp().Set(Gf.Vec3f(28, -35, 20))
    X, Y = np.meshgrid(xs, ys)
    nx = len(xs)
    idx = np.arange(z.size).reshape(z.shape)[:-1, :-1].ravel()
    faces = np.vstack([np.stack((idx, idx + 1, idx + nx + 1), 1), np.stack((idx, idx + nx + 1, idx + nx), 1)])
    ground = _mesh(stage, "/World/Terrain", np.stack([X, Y, z], -1).reshape(-1, 3), faces, [0.30, 0.22, 0.13])
    _collider(ground, material, hidden=False)
    # A few retained trees (trunk colliders, crown visuals) and rocks beside the lane.
    template = vegetation(True, 8573)
    tm = template.compile()
    crowns = [(tm.mesh_vert[tm.mesh_vertadr[k]:tm.mesh_vertadr[k] + tm.mesh_vertnum[k]],
               tm.mesh_face[tm.mesh_faceadr[k]:tm.mesh_faceadr[k] + tm.mesh_facenum[k]],
               tm.geom_rgba[[g for g in range(tm.ngeom) if tm.geom_dataid[g] == k][0], :3]) for k in range(tm.nmesh)]
    for i, (x, y) in enumerate([(-3.0, 3.2), (4.0, -3.4), (10.5, 3.0), (0.5, -5.2)]):
        root = f"/World/Trees/tree_{i}"
        UsdGeom.Xform.Define(stage, root).AddTranslateOp().Set(Gf.Vec3d(x, y, 0.0))
        trunk = UsdGeom.Capsule.Define(stage, root + "/trunk")
        trunk.CreateRadiusAttr(0.19)
        trunk.CreateHeightAttr(3.8)
        _pose(trunk, (0, 0, 1.9))
        trunk.CreateDisplayColorAttr([Gf.Vec3f(0.25, 0.18, 0.11)])
        _collider(trunk, material, hidden=False)
        for k, (v, f, c) in enumerate(crowns):
            _mesh(stage, f"{root}/crown_{k}", v, f, c)
    rng = np.random.default_rng(3)
    from scipy.spatial import ConvexHull

    for i, (x, y, r) in enumerate([(-1.0, -3.0, 0.6), (7.0, 3.3, 0.55)]):
        v = np.array([[r * s * math.cos(a) * rng.uniform(0.9, 1.1), r * s * math.sin(a) * rng.uniform(0.85, 1.1),
                       h * r * 1.65] for a in np.linspace(0, 2 * math.pi, 9, endpoint=False)
                      for h, s in [(0.0, 0.83), (0.44, 1.0), (1.0, 0.48)]])
        rock = _mesh(stage, f"/World/Rocks/rock_{i}", v, ConvexHull(v).simplices, [0.32, 0.30, 0.25])
        _pose(rock, (x, y, -0.02))
        UsdPhysics.MeshCollisionAPI.Apply(rock.GetPrim()).CreateApproximationAttr("convexHull")
        _collider(rock, material, hidden=False)
    # Understory: fuel-plant templates scattered for render load.
    tdir = ROBOT.parent / "fuel-templates"
    meta = json.loads((tdir / "templates.json").read_text())["templates"]
    with np.load(tdir / "templates.npz") as a:
        parts = [[(a[f"t{t}_p{k}_v"], a[f"t{t}_p{k}_f"], p["color"]) for k, p in enumerate(e["parts"])]
                 for t, e in enumerate(meta)]
    count = 0
    for x in np.arange(-6, 12, 0.6):
        for y in np.arange(-5, 5.1, 0.6):
            if abs(y) < 2.2:
                continue  # keep the test lane clear of anything but the bumps
            xy = np.array([x, y]) + rng.uniform(-0.2, 0.2, 2)
            root = f"/World/Fuel/f{count}"
            UsdGeom.Xform.Define(stage, root).AddTranslateOp().Set(Gf.Vec3d(xy[0], xy[1], 0.0))
            for k, (v, f, c) in enumerate(parts[rng.integers(len(parts))]):
                _mesh(stage, f"{root}/p{k}", v, f, c)
            count += 1
    chassis, parents, joints = _articulation(stage, model, data, material, "robot")
    cams = rig(profile)
    add_usd_cameras(stage, cams, parents)
    stage.GetRootLayer().Save()
    wheels = {w["id"]: joints["element/" + w["id"]] for w in profile["wheels"]}
    config = dict(schema_version=1, engine="isaac", embodiment="forest_masticator", stage="scene.usdc",
                  articulation=chassis, timestep_s=0.002, parents=parents, joints=joints,
                  joint_paths={k: "/World/Robot/joints/" + v for k, v in joints.items()}, class_ids={"robot": 4},
                  rig=asdict(cams), wheels=wheels, drum=joints.get("element/drum"), fuel_instances=count,
                  bumps=BUMPS, start=START)
    (out / "isaac.json").write_text(json.dumps(config, indent=2) + "\n")
    print(json.dumps(dict(stage=str(out / "scene.usdc"), bodies=len(set(parents.values())), joints=len(joints),
                          fuel=count)))


# ---------------------------------------------------------------- drive (Isaac Sim)


def drive(out: Path, gpu: int):
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "multi_gpu": False, "active_gpu": gpu, "physics_gpu": gpu,
                         "renderer": "RaytracedLighting", "disable_viewport_updates": True})
    from contextlib import ExitStack

    from PIL import Image

    def wheel_targets(profile, forward, yaw_rate):  # scene_pipeline.agriculture_drive, without MuJoCo
        v = float(np.clip(forward, -profile["max_forward_mps"], profile["max_forward_mps"]))
        w = float(np.clip(yaw_rate, -profile["max_yaw_rate_rps"], profile["max_yaw_rate_rps"]))
        return np.array([wh.get("drive_sign", 1) * (v - w * wh["center_m"][1]) / wh["radius_m"]
                         for wh in profile["wheels"]]), [v, w]

    from sim_harness.camera_backends import IsaacCameraAdapter
    from sim_harness.camera_rig import CameraRig
    from sim_harness.isaac_physics import start
    from isaacsim.core.experimental.utils.stage import open_stage

    config = json.loads((out / "isaac.json").read_text())
    profile = json.loads((ROBOT / "robot_profile.json").read_text())
    frames = out / "frames"
    frames.mkdir(exist_ok=True)
    report = {}
    with ExitStack() as resources:
        opened, _ = open_stage(str(out / config["stage"]))
        if not opened:
            raise RuntimeError("stage did not open")
        world, art, _ = start(config, "physx", resources, True, None)
        names = list(art.view.dof_names)
        wheel_ids = [names.index(config["wheels"][w["id"]]) for w in profile["wheels"]]
        rig_all = CameraRig.from_dict(config["rig"])
        nav = CameraRig(tuple(c for c in rig_all.cameras if c.name != "exterior"))
        ext = CameraRig(tuple(c for c in rig_all.cameras if c.name == "exterior"))
        cams = IsaacCameraAdapter(world, nav, parents=config["parents"])
        exterior = IsaacCameraAdapter(world, ext, parents=config["parents"])
        dt = config["timestep_s"]
        trace = []

        def pose():
            p, q = art.get_world_pose()
            w, x, y, zq = q
            yaw = math.atan2(2 * (w * zq + x * y), 1 - 2 * (y * y + zq * zq))
            pitch = math.asin(max(-1, min(1, 2 * (w * y - zq * x))))
            roll = math.atan2(2 * (w * x + y * zq), 1 - 2 * (x * x + y * y))
            return np.array(p, float), yaw, pitch, roll

        def command(v, w):
            rates, _ = wheel_targets(profile, v, w)
            art.view.set_dof_velocity_targets(np.asarray(rates, np.float32).reshape(1, -1), dof_indices=wheel_ids)

        def run(phase, v, w, seconds, camera_hz=0.0, film_hz=0.0):
            command(v, w)
            steps = int(round(seconds / dt))
            t0 = time.perf_counter()
            render_s, shots = 0.0, 0
            for k in range(steps):
                world.step()
                t = k * dt
                if k % 25 == 0:
                    p, yaw, pitch, roll = pose()
                    trace.append(dict(phase=phase, t=round(world.current_time, 3), x=p[0], y=p[1], z=p[2],
                                      yaw=yaw, pitch=pitch, roll=roll, v=v, w=w))
                if camera_hz and (k % int(round(1 / (camera_hz * dt))) == 0):
                    r0 = time.perf_counter()
                    cams.capture()
                    render_s += time.perf_counter() - r0
                    shots += 1
                if film_hz and (k % int(round(1 / (film_hz * dt))) == 0):
                    f = exterior.capture()["exterior"]
                    Image.fromarray(f.rgb).save(frames / f"{len(list(frames.iterdir())):05d}.jpg", quality=85)
            wall = time.perf_counter() - t0
            return dict(sim_s=seconds, wall_s=round(wall, 2), realtime_factor=round(seconds / wall, 3),
                        camera_captures=shots, camera_s_per_capture=round(render_s / shots, 4) if shots else None)

        def align(heading, limit_s=30.0):
            """Closed-loop pivot back to a heading (2 degrees), outside the measured phases."""
            for _ in range(int(limit_s / 0.1)):
                err = math.atan2(math.sin(heading - pose()[1]), math.cos(heading - pose()[1]))
                if abs(err) < math.radians(2):
                    break
                command(0.0, float(np.clip(1.5 * err, -0.45, 0.45)))
                for _ in range(int(0.1 / dt)):
                    world.step()
            command(0.0, 0.0)
            for _ in range(int(1.0 / dt)):
                world.step()
            report.setdefault("align_residual_deg", []).append(round(math.degrees(err), 1))

        timing = {}
        timing["settle"] = run("settle", 0.0, 0.0, 2.0)
        # Rendering costs, measured apart from the drive phases.
        timing["physics_only"] = run("idle", 0.0, 0.0, 2.0)
        timing["cameras_4hz"] = run("idle", 0.0, 0.0, 2.0, camera_hz=4)
        timing["cameras_10hz"] = run("idle", 0.0, 0.0, 2.0, camera_hz=10)
        p0, yaw0, *_ = pose()
        for phase, v, w, seconds in PHASES[1:]:
            if phase in ("reverse", "bumps"):
                align(0.0)  # each test starts facing +x, whatever the pivot left
            moving = bool(v or w)
            timing[phase] = run(phase, v, w, seconds, camera_hz=4 if moving else 0, film_hz=4)
        # a sample from every nav camera
        shots = cams.capture()
        for name, f in shots.items():
            Image.fromarray(f.rgb).save(out / f"camera-{name}.jpg", quality=88)
        report["timing"] = timing
        report["start_pose"] = dict(x=float(p0[0]), y=float(p0[1]), yaw_deg=math.degrees(yaw0))
    (out / "trace.json").write_text(json.dumps(trace))
    report["metrics"] = metrics(trace, profile)
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    app.close()


def metrics(trace, profile):
    """Tracking numbers per phase from the sampled chassis poses."""
    def phase(name):
        return [r for r in trace if r["phase"] == name]

    out = {}
    for name in ("straight", "bumps", "reverse"):
        rows = phase(name)
        if len(rows) < 3:
            continue
        a, b = rows[0], rows[-1]
        heading = a["yaw"]
        d = np.array([[r["x"] - a["x"], r["y"] - a["y"]] for r in rows])
        along = d @ [math.cos(heading), math.sin(heading)]
        lateral = d @ [-math.sin(heading), math.cos(heading)]
        span = b["t"] - a["t"]
        steady = rows[len(rows) // 4:]
        out[name] = dict(
            commanded_mps=a["v"], achieved_mps=round(float((along[-1] - along[len(rows) // 4]) /
                                                          (b["t"] - steady[0]["t"])), 3),
            distance_m=round(float(along[-1]), 2), lateral_drift_m=round(float(lateral[-1]), 3),
            lateral_drift_per_10m=round(float(abs(lateral[-1]) / max(abs(along[-1]), 1e-6) * 10), 3),
            heading_change_deg=round(math.degrees(math.atan2(math.sin(b["yaw"] - a["yaw"]), math.cos(b["yaw"] - a["yaw"]))), 2),
            max_pitch_deg=round(max(abs(math.degrees(r["pitch"])) for r in rows), 2),
            max_roll_deg=round(max(abs(math.degrees(r["roll"])) for r in rows), 2),
            max_z_m=round(max(r["z"] for r in rows), 3), seconds=round(span, 2))
    rows = phase("pivot")
    if rows:
        yaw = np.unwrap([r["yaw"] for r in rows])
        steady = slice(len(rows) // 4, None)
        rate = np.polyfit([r["t"] for r in rows][steady], yaw[steady], 1)[0]
        centre = np.array([[r["x"], r["y"]] for r in rows])
        out["pivot"] = dict(commanded_rps=rows[0]["w"], achieved_rps=round(float(rate), 4),
                            turned_deg=round(float(np.degrees(yaw[-1] - yaw[0])), 1),
                            centre_drift_m=round(float(np.linalg.norm(centre[-1] - centre[0])), 3),
                            max_centre_excursion_m=round(float(np.max(np.linalg.norm(centre - centre[0], axis=1))), 3))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["export", "drive", "mujoco"])
    p.add_argument("out", type=Path)
    p.add_argument("--gpu", type=int, default=1)
    a = p.parse_args()
    if a.cmd == "export":
        export(a.out)
    elif a.cmd == "mujoco":
        sys.path.insert(0, str(REPO / "scripts"))
        mujoco_reference(a.out)
    else:
        drive(a.out, a.gpu)
