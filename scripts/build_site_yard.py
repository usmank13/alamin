#!/usr/bin/env python3
"""One seeded construction yard or quarry of the offroad suite as an Isaac Sim stage,
with the Gen 3 rover on it.

    ~/construction-sim/.venv/bin/python scripts/build_site_yard.py C1 1 OUT   (MuJoCo + pxr)

The layout is the MuJoCo task's own (scripts/offroad_site.py and offroad_quarry.py
`build`: the same seed gives the same stations, props, terrain and private task), with
the changes agent_evals.tasks.site_isaac `yard` makes for this machine. The scene those
scripts compile is written to USD geom for geom, so what the rover sees and can hit is
what the MuJoCo task has. The rover is the weeding stage's (scripts/build_transit_fields.py
`copy_robot`), standing at the stage origin heading +x: the yard is turned and moved so
that its spawn pose is there, and `frame` in yard.json says how.

OUT gets `scene/` (the suite's files: environment.mjz, task.json, manifest.json),
`stage.usdc`, `isaac.json` (the manifest sim_harness.runtime opens) and `yard.json`:
the frame, and `solids`, the plan footprint and height of every collider in the yard
frame, which the task scores contact by.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
for p in (REPO / "src", REPO / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

STATION = Path.home() / "construction-sim"
SOURCE = STATION / "runs/gen3-isaac-weeding"
TERRAIN_STEP = 2  # every second heightfield sample (0.2 m)
# A mesh's contact footprint is taken from its vertices up to this height, what of it can
# touch the Gen 3 (1.15 m to its top, with a margin): a truck's bed reaches further back
# than its chassis, above the rover.
REACH_M = 1.3


def _texture(model, mat, where):
    """The material's colour texture as a PNG, or None."""
    from PIL import Image

    ids = [int(t) for t in np.atleast_1d(model.mat_texid[mat]) if t >= 0]
    if not ids:
        return None
    t = ids[0]
    h, w, n = int(model.tex_height[t]), int(model.tex_width[t]), int(model.tex_nchannel[t])
    a = model.tex_data[model.tex_adr[t]:model.tex_adr[t] + h * w * n].reshape(h, w, n)
    path = where / f"texture_{t}.png"
    if not path.exists():
        Image.fromarray(a[::-1].copy()).save(path)  # MuJoCo stores rows bottom-up; so does UV space
    return path


def convex_hull(xy):
    """The convex hull of points in plan, counter-clockwise."""
    pts = sorted({(round(float(x), 6), round(float(y), 6)) for x, y in xy})

    def chain(seq):
        out = []
        for p in seq:
            while len(out) >= 2 and ((out[-1][0] - out[-2][0]) * (p[1] - out[-2][1])
                                     - (out[-1][1] - out[-2][1]) * (p[0] - out[-2][0])) <= 0:
                out.pop()
            out.append(p)
        return out

    return np.array(chain(pts)[:-1] + chain(pts[::-1])[:-1] if len(pts) > 2 else pts, float)


def plan_box(xy):
    """The smallest rectangle round points in plan: centre, yaw, length, width. A mesh's
    footprint: MuJoCo turns a mesh into its principal axes, so its frame says nothing of
    how the shape stands."""
    hull = convex_hull(xy)
    best = None
    for i in range(len(hull)):
        d = hull[(i + 1) % len(hull)] - hull[i]
        a = math.atan2(d[1], d[0])
        u, v = hull @ [math.cos(a), math.sin(a)], hull @ [-math.sin(a), math.cos(a)]
        area = np.ptp(u) * np.ptp(v)
        if best is None or area < best[0] - 1e-9:
            best = (area, a, u, v)
    _, a, u, v = best
    cu, cv = (u.max() + u.min()) / 2, (v.max() + v.min()) / 2
    a = math.remainder(a, math.pi)  # a rectangle is the same turned half round
    return ([math.cos(a) * cu - math.sin(a) * cv, math.sin(a) * cu + math.cos(a) * cv], a,
            float(np.ptp(u)), float(np.ptp(v)))


def convert(scene: Path, out: Path, spawn, source: Path = SOURCE, ground=(0.33, 0.29, 0.23)) -> dict:
    """Write `out/stage.usdc` from `scene/environment.mjz` with the rover at the origin."""
    import mujoco as mj
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

    from build_transit_fields import collider, copy_robot, label, mesh

    model = mj.MjSpec.from_zip(str(scene / "environment.mjz")).compile()
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    path = out / "stage.usdc"
    if path.exists():
        path.unlink()
    stage = Usd.Stage.CreateNew(str(path))
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    copy_robot(stage, Sdf.Layer.FindOrOpen(str(source / "weed-pass.usdc")), (0.0, 0.0))
    material = UsdShade.Material(stage.GetPrimAtPath("/World/Surface"))

    # The yard frame in the stage: p_stage = R(-yaw0) (p_yard - spawn).
    sx, sy, yaw0 = (float(v) for v in spawn)
    c, s = math.cos(-yaw0), math.sin(-yaw0)
    yard = UsdGeom.Xform.Define(stage, "/World/Yard")
    yard.AddTranslateOp().Set(Gf.Vec3d(-(c * sx - s * sy), -(s * sx + c * sy), 0.0))
    yard.AddRotateZOp().Set(math.degrees(-yaw0))

    def pose(shape, pos, mat, scale=None):
        q = np.zeros(4)
        mj.mju_mat2Quat(q, np.asarray(mat, float).ravel())
        shape.AddTranslateOp().Set(Gf.Vec3d(*map(float, pos)))
        shape.AddOrientOp().Set(Gf.Quatf(float(q[0]), Gf.Vec3f(*map(float, q[1:]))))
        if scale is not None:
            shape.AddScaleOp().Set(Gf.Vec3f(*map(float, scale)))

    textures = out / "textures"
    solids, counts = [], dict(terrain_vertices=0, colliders=0, visual_only=0, textured=0)
    rng = np.random.default_rng(3)
    for g in range(model.ngeom):
        kind = mj.mjtGeom(model.geom_type[g])
        name = model.geom(g).name or f"geom{g}"
        prim = "/World/Yard/" + "".join(ch if ch.isalnum() else "_" for ch in name) + f"_{g}"
        pos, rot = data.geom_xpos[g], data.geom_xmat[g].reshape(3, 3)
        size, color = model.geom_size[g], model.geom_rgba[g, :3]
        solid = bool(model.geom_contype[g] or model.geom_conaffinity[g])
        if kind == mj.mjtGeom.mjGEOM_HFIELD:
            h = int(model.geom_dataid[g])
            nrow, ncol = int(model.hfield_nrow[h]), int(model.hfield_ncol[h])
            rx, ry, top, _ = model.hfield_size[h]
            z = model.hfield_data[model.hfield_adr[h]:model.hfield_adr[h] + nrow * ncol].reshape(nrow, ncol) * top
            xs = np.linspace(-rx, rx, ncol)[::TERRAIN_STEP] + pos[0]
            ys = np.linspace(-ry, ry, nrow)[::TERRAIN_STEP] + pos[1]
            z = z[::TERRAIN_STEP, ::TERRAIN_STEP] + pos[2]
            X, Y = np.meshgrid(xs, ys)
            nx = len(xs)
            idx = np.arange(z.size).reshape(z.shape)[:-1, :-1].ravel()
            faces = np.vstack([np.stack((idx, idx + 1, idx + nx + 1), 1), np.stack((idx, idx + nx + 1, idx + nx), 1)])
            # Raised ground (mounds, stockpiles) a shade lighter, as the MuJoCo scenes tint it.
            shade = (np.array(ground) * (0.9 + 0.2 * rng.random(z.shape))[..., None]
                     + 0.06 * np.clip(z - z.min(), 0, 1)[..., None])
            terrain = mesh(stage, "/World/Yard/Terrain", np.stack([X, Y, z], -1).reshape(-1, 3), faces,
                           colors=np.clip(shade, 0, 1).reshape(-1, 3))
            collider(terrain.GetPrim(), material)
            counts["terrain_vertices"] = int(z.size)
            continue
        if kind == mj.mjtGeom.mjGEOM_BOX:
            shape = UsdGeom.Cube.Define(stage, prim)
            shape.CreateSizeAttr(1.0)
            pose(shape, pos, rot, 2 * size)
            half = size.copy()
        elif kind == mj.mjtGeom.mjGEOM_CYLINDER:
            shape = UsdGeom.Cylinder.Define(stage, prim)
            shape.CreateRadiusAttr(float(size[0]))
            shape.CreateHeightAttr(float(2 * size[1]))
            shape.CreateAxisAttr("Z")
            pose(shape, pos, rot)
            half = np.array([size[0], size[0], size[1]])
        elif kind == mj.mjtGeom.mjGEOM_ELLIPSOID:
            shape = UsdGeom.Sphere.Define(stage, prim)
            shape.CreateRadiusAttr(1.0)
            pose(shape, pos, rot, size)
            half = size.copy()
        elif kind == mj.mjtGeom.mjGEOM_MESH:
            m = int(model.geom_dataid[g])
            v, f = int(model.mesh_vertadr[m]), int(model.mesh_faceadr[m])
            verts = model.mesh_vert[v:v + model.mesh_vertnum[m]]
            faces = model.mesh_face[f:f + model.mesh_facenum[m]]
            world = verts @ rot.T + pos
            shape = mesh(stage, prim, world, faces, color=color, cls="obstruction")
            lo, hi = verts.min(0), verts.max(0)
            half, pos = (hi - lo) / 2, pos + rot @ ((lo + hi) / 2)
            mat = int(model.geom_matid[g])
            textures.mkdir(exist_ok=True)
            image = _texture(model, mat, textures) if mat >= 0 and model.mesh_texcoordnum[m] else None
            if image:
                ta = int(model.mesh_texcoordadr[m])
                st = model.mesh_texcoord[ta:ta + model.mesh_texcoordnum[m]]
                corners = st[model.mesh_facetexcoord[f:f + model.mesh_facenum[m]].ravel()]
                UsdGeom.PrimvarsAPI(shape.GetPrim()).CreatePrimvar(
                    "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying).Set(
                    Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(corners, dtype=np.float32)))
                look = UsdShade.Material.Define(stage, prim + "_look")
                shader = UsdShade.Shader.Define(stage, prim + "_look/surface")
                shader.CreateIdAttr("UsdPreviewSurface")
                reader = UsdShade.Shader.Define(stage, prim + "_look/st")
                reader.CreateIdAttr("UsdPrimvarReader_float2")
                reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
                tex = UsdShade.Shader.Define(stage, prim + "_look/texture")
                tex.CreateIdAttr("UsdUVTexture")
                tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(image.resolve()))
                tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
                    reader.ConnectableAPI(), "result")
                shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
                    tex.ConnectableAPI(), "rgb")
                look.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
                UsdShade.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(look)
                counts["textured"] += 1
        else:
            raise ValueError(f"Unsupported yard geometry {kind} ({name})")
        if kind != mj.mjtGeom.mjGEOM_MESH:
            shape.CreateDisplayColorAttr([Gf.Vec3f(*map(float, color))])
            label(shape.GetPrim(), "obstruction")
        if not solid:
            counts["visual_only"] += 1
            continue
        collider(shape.GetPrim(), material)
        counts["colliders"] += 1
        # The collider's plan footprint: a mesh's smallest rectangle round its vertices (and
        # their convex hull, `hull`, which contact is scored against); a
        # shape's box in its own frame where it stands upright, else the box around it
        # along the yard's axes.
        upright = abs(rot[2, 2]) > 0.999
        if kind == mj.mjtGeom.mjGEOM_MESH:  # from its vertices: its frame is its principal axes
            low = world[world[:, 2] <= REACH_M]
            low = (low if len(low) >= 3 else world)[:, :2]
            centre, yaw, length, width = plan_box(low)
            hull = [[round(float(x), 4), round(float(y), 4)] for x, y in convex_hull(low)]
            pos = np.array([*centre, (world[:, 2].max() + world[:, 2].min()) / 2])
            hx, hy, hz = length / 2, width / 2, np.ptp(world[:, 2]) / 2
        elif upright:
            yaw, hx, hy, hz = math.atan2(rot[1, 0], rot[0, 0]), half[0], half[1], half[2]
        else:
            ext = np.abs(rot) @ half
            yaw, hx, hy, hz = 0.0, ext[0], ext[1], ext[2]
        solids.append(dict(name=name, body=model.body(int(model.geom_bodyid[g])).name,
                           c=[round(float(pos[0]), 4), round(float(pos[1]), 4)], yaw=round(float(yaw), 5),
                           size=[round(float(2 * hx), 4), round(float(2 * hy), 4)], shape="box",
                           top_m=round(float(pos[2] + hz), 4), bottom_m=round(float(pos[2] - hz), 4),
                           **({"hull": hull} if kind == mj.mjtGeom.mjGEOM_MESH else {})))
    stage.GetRootLayer().Save()
    manifest = json.loads((source / "lane-pass.json").read_text())
    manifest["stage"] = str(path.resolve())
    (out / "isaac.json").write_text(json.dumps(manifest, indent=2) + "\n")
    frame = dict(spawn_yard=[sx, sy, yaw0], note="p_stage = R(-yaw) (p_yard - spawn_xy); the rover starts at the "
                                                  "stage origin heading +x")
    (out / "yard.json").write_text(json.dumps(dict(frame=frame, solids=solids, **counts), indent=2) + "\n")
    return dict(stage=str(path), **counts, solids=len(solids))


def build(task_id: str, seed: int, out: Path) -> dict:
    from agent_evals.tasks import site_isaac

    out = Path(out)
    scene = out / "scene"
    scene.mkdir(parents=True, exist_ok=True)
    module = site_isaac.suite(task_id)
    design = lambda t, s: site_isaac.yard(t, s)  # this machine's layout, where it differs
    original, module.design = module.design, design
    try:
        module.build(task_id, int(seed), scene, None)
    finally:
        module.design = original
    task = site_isaac.yard(task_id, int(seed))
    ground = (0.33, 0.29, 0.23) if task_id.startswith("C") else (0.36, 0.34, 0.30)
    return convert(scene, out, site_isaac.spawn(task), ground=ground)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("task")
    p.add_argument("seed", type=int)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    print(json.dumps(build(a.task, a.seed, a.out)))
