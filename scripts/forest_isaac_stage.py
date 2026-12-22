"""The seeded forest plot of `forest-t2` as an Isaac Sim stage, with the carrier on it.

    python scripts/forest_isaac_stage.py SEED OUT        (eval venv: MuJoCo + pxr)

The layout is the MuJoCo task's own (scripts/forest_plot.py `build`: the same seed
gives the same retained trees, boulders, fuel plants and terrain); the scene it
compiles is then written to USD geom for geom, so the rocks' shapes and every
plant's position are the ones the MuJoCo task scores. The carrier goes through the
articulation export of scripts/forest_isaac_spike.py.

OUT gets `scene/` (forest_plot's files: layout.json, forest.json, mission.json,
terrain.npz, environment.mjz), `stage.usdc` and `isaac.json` (the manifest
sim_harness.runtime opens). Prims:

    /World/Terrain             the heightfield as a mesh (collider)
    /World/Retained/<geom>     trunks and rocks, named as forest.json `protected_geoms`: kinematic
                               bodies with a contact report, one collider each
    /World/Canopy/...          crowns (visual only)
    /World/Fuel/<fuel id>      one Xform per fuel plant (visual only; hidden once cut)
    /World/Robot/...           the carrier articulation and its five cameras
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
for p in (REPO / "src", REPO / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

# Camera frames as rendered (the machine's own optics, docs/forest_masticator.md).
CAMERA_SIZE = (640, 480)


def camera_rig(profile, size=CAMERA_SIZE):
    """The carrier's five cameras (optical frames) as a sim_harness CameraRig."""
    from scipy.spatial.transform import Rotation

    from sim_harness.camera_rig import CameraRig, CameraSpec

    width, height = size
    cams = []
    for name, c in profile["cameras"].items():
        q_mj = Rotation.from_quat(c["quaternion_wxyz"], scalar_first=True)
        q_opt = (q_mj * Rotation.from_euler("x", 180, degrees=True)).as_quat(scalar_first=True)
        f = height / (2 * math.tan(math.radians(c["fovy_deg"]) / 2))
        cams.append(CameraSpec(name=name, width=width, height=height, fx=f, fy=f, cx=(width - 1) / 2,
                               cy=(height - 1) / 2, parent="chassis", position=tuple(c["position_m"]),
                               quaternion_wxyz=tuple(float(v) for v in q_opt), modalities=("rgb", "depth")))
    return CameraRig(tuple(cams))


def build(seed: int, out: Path, robot: Path, templates: Path, settle_steps: int = 400) -> dict:
    import mujoco as mj
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

    import forest_plot
    from forest_isaac_spike import _articulation
    from scene_pipeline.agriculture import compose_robot
    from scene_pipeline.inicio_usd import _collider, _mesh, _pose, _vec
    from sim_harness.camera_backends import add_usd_cameras

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    scene = out / "scene"
    if not (scene / "environment.mjz").exists():
        forest_plot.build(int(seed), templates, scene)
    public = json.loads((scene / "mission.json").read_text())
    truth = json.loads((scene / "forest.json").read_text())
    profile = json.loads((robot / "robot_profile.json").read_text())
    _, model, data = compose_robot(mj.MjSpec.from_zip(str(scene / "environment.mjz")),
                                   mj.MjSpec.from_zip(str(robot / "robot.mjz")), profile, public["spawn"],
                                   np.array(public["operating_bounds_m"]))
    for _ in range(settle_steps):  # at rest on its suspension, so the export starts settled
        mj.mj_step(model, data)
    mj.mj_forward(model, data)

    stage = Usd.Stage.CreateNew(str(out / "stage.usdc"))
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    physics = UsdPhysics.Scene.Define(stage, "/World/Physics")
    physics.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    physics.CreateGravityMagnitudeAttr(9.81)
    physics.GetPrim().CreateAttribute("physxScene:timeStepsPerSecond", Sdf.ValueTypeNames.UInt).Set(500)
    material = UsdShade.Material.Define(stage, "/World/Surface")
    contact = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    contact.CreateStaticFrictionAttr(0.95)
    contact.CreateDynamicFrictionAttr(0.95)
    contact.CreateRestitutionAttr(0.0)
    UsdLux.DomeLight.Define(stage, "/World/Light").CreateIntensityAttr(700.0)
    sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
    sun.CreateIntensityAttr(2600)
    sun.AddRotateXYZOp().Set(Gf.Vec3f(28, -35, 20))

    # Terrain: the heightfield's own samples as a triangle mesh.
    with np.load(scene / "terrain.npz") as a:
        z, xs, ys = a["elevation_m"], a["x_m"], a["y_m"]
    X, Y = np.meshgrid(xs, ys)
    nx = len(xs)
    idx = np.arange(z.size).reshape(z.shape)[:-1, :-1].ravel()
    faces = np.vstack([np.stack((idx, idx + 1, idx + nx + 1), 1), np.stack((idx, idx + nx + 1, idx + nx), 1)])
    ground = _mesh(stage, "/World/Terrain", np.stack([X, Y, z], -1).reshape(-1, 3), faces, [0.30, 0.22, 0.13])
    _collider(ground, material, hidden=False)

    for scope in ("Retained", "Canopy", "Fuel"):
        UsdGeom.Scope.Define(stage, "/World/" + scope)
    robot_root = model.body("element/chassis").id
    protected = set(truth["protected_geoms"])
    fuel_ids = {f["id"] for f in truth["fuels"]}
    counts = dict(retained=0, canopy=0, fuel_parts=0)
    # MuJoCo's collision classes of the environment's colliders: (contype, conaffinity) -> prims.
    hfield = next(g for g in range(model.ngeom) if mj.mjtGeom(model.geom_type[g]) == mj.mjtGeom.mjGEOM_HFIELD)
    classes = {(int(model.geom_contype[hfield]), int(model.geom_conaffinity[hfield])): ["/World/Terrain"]}
    for g in range(model.ngeom):
        b = int(model.geom_bodyid[g])
        if model.body_rootid[b] == robot_root:
            continue
        name = model.geom(g).name
        kind = mj.mjtGeom(model.geom_type[g])
        body = model.body(b).name
        if kind == mj.mjtGeom.mjGEOM_HFIELD or body.endswith("_mulch"):
            continue
        pos, rot = data.geom_xpos[g], data.geom_xmat[g].reshape(3, 3)
        quat = np.zeros(4)
        mj.mju_mat2Quat(quat, data.geom_xmat[g])
        color = model.geom_rgba[g, :3]
        if body in fuel_ids:
            root = f"/World/Fuel/{body}"
            if not stage.GetPrimAtPath(root):
                UsdGeom.Xform.Define(stage, root)
            path = f"{root}/part{counts['fuel_parts']}"
            counts["fuel_parts"] += 1
        elif name in protected:
            # A kinematic body that reports its contacts: what the judge scores a strike by
            # (scene_pipeline.isaac_forest_judge). It never moves.
            holder = UsdGeom.Xform.Define(stage, f"/World/Retained/{name}").GetPrim()
            UsdPhysics.RigidBodyAPI.Apply(holder).CreateKinematicEnabledAttr(True)
            holder.AddAppliedSchema("PhysxContactReportAPI")
            holder.CreateAttribute("physxContactReport:threshold", Sdf.ValueTypeNames.Float).Set(0.0)
            path = f"/World/Retained/{name}/collider"
            counts["retained"] += 1
        else:
            path = f"/World/Canopy/g{g}"
            counts["canopy"] += 1
        if kind == mj.mjtGeom.mjGEOM_MESH:
            m = model.geom_dataid[g]
            v, f = model.mesh_vertadr[m], model.mesh_faceadr[m]
            verts = model.mesh_vert[v:v + model.mesh_vertnum[m]] @ rot.T + pos  # world frame, no xform
            shape = _mesh(stage, path, verts, model.mesh_face[f:f + model.mesh_facenum[m]], color)
            if name in protected:
                UsdPhysics.MeshCollisionAPI.Apply(shape.GetPrim()).CreateApproximationAttr("convexHull")
        elif kind == mj.mjtGeom.mjGEOM_CAPSULE:
            shape = UsdGeom.Capsule.Define(stage, path)
            shape.CreateRadiusAttr(float(model.geom_size[g, 0]))
            shape.CreateHeightAttr(float(2 * model.geom_size[g, 1]))
            shape.CreateAxisAttr("Z")
            _pose(shape, pos, quat)
            shape.CreateDisplayColorAttr([_vec(color)])
        else:
            raise ValueError(f"Unsupported forest geometry {kind} ({name})")
        if name in protected:
            _collider(shape, material, hidden=False)
            classes.setdefault((int(model.geom_contype[g]), int(model.geom_conaffinity[g])), []).append(path)

    chassis, parents, joints = _articulation(stage, model, data, material, "robot")
    # The carrier's parts collide with the environment as MuJoCo's contype/conaffinity say
    # (_articulation filters the carrier's own classes among themselves only). Without this
    # the drum's scoring cylinder, which has 3 cm of ground clearance and collides with
    # nothing in MuJoCo, drags on the terrain.
    filtered = []
    for (ke, me), paths in classes.items():
        env = UsdPhysics.CollisionGroup.Define(stage, f"/World/filters/env_{ke}_{me}")
        includes = env.GetCollidersCollectionAPI().CreateIncludesRel()
        for path in paths:
            includes.AddTarget(path)
        for group in stage.GetPrimAtPath("/World/Robot/filters").GetChildren():
            kr, mr = (int(v) for v in group.GetName().split("_")[1:])
            if not (ke & mr or kr & me):
                env.CreateFilteredGroupsRel().AddTarget(group.GetPath())
                UsdPhysics.CollisionGroup(group).CreateFilteredGroupsRel().AddTarget(env.GetPath())
                filtered.append(group.GetName())
    rig = camera_rig(profile)
    add_usd_cameras(stage, rig, parents)
    stage.GetRootLayer().Save()
    site_body = model.body(int(model.site_bodyid[model.site("element/cutter_center").id]))
    site = model.site("element/cutter_center").id
    site_rot = np.zeros(9)
    mj.mju_quat2Mat(site_rot, model.site_quat[site])
    cutter = model.geom("element/cutter")
    manifest = dict(
        schema_version=1, engine="isaac", embodiment="forest_masticator", stage="stage.usdc", articulation=chassis,
        timestep_s=0.002, parents=parents, joints=joints,
        joint_paths={k: "/World/Robot/joints/" + v for k, v in joints.items()}, class_ids={"robot": 4},
        rig=asdict(rig), seed=int(seed),
        forest=dict(scene="scene", retained_root="/World/Retained", fuel_root="/World/Fuel",
                    cutter_body=site_body.name.removeprefix("element/"), drum_joint="element/drum",
                    # The cutter site (drum centre, axle along its y) in the frame of the body carrying it.
                    cutter_in_body_m=[float(v) for v in model.site_pos[site]],
                    cutter_axis_in_body=[float(v) for v in site_rot.reshape(3, 3)[:, 1]],
                    # The scored cylinder, as forest_treatment.Treatment reads it from the model.
                    cutter_radius_m=float(cutter.size[0]), cutter_half_width_m=float(cutter.size[1]),
                    drum_speed_rad_s=float(profile["cutter"]["working_speed_rad_s"]),
                    # How far ahead of the chassis centre the drum's centre is (machine geometry).
                    drum_offset_m=float((data.xmat[robot_root].reshape(3, 3).T
                                         @ (data.site_xpos[site] - data.xpos[robot_root]))[0]),
                    cutter_start_xyz=[float(v) for v in data.site_xpos[site]]),
        start=dict(xyz=[float(v) for v in data.xpos[robot_root]],
                   yaw_rad=float(public["spawn"]["yaw_rad"])))
    (out / "isaac.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return dict(stage=str(out / "stage.usdc"), seed=int(seed), fuels=len(fuel_ids), **counts,
                not_colliding_with_environment=sorted(set(filtered)),
                bodies=len(set(parents.values())), joints=len(joints))


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("seed", type=int)
    p.add_argument("out", type=Path)
    p.add_argument("--assets", type=Path, default=Path.home() / "construction-sim/runs/forest-masticator")
    a = p.parse_args()
    print(json.dumps(build(a.seed, a.out, a.assets / "robot-bogie", a.assets / "fuel-templates")))
