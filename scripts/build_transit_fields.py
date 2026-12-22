#!/usr/bin/env python3
"""Build the transit farm's static Isaac stage: terrain with a ditch, five crop
plots, hedges, woodland, gate posts, and the Gen 3 rover taken from the weeding
stage. What a seed varies (gates, trailer, implement, bins, pallets, brush) is
not in it: the transit task writes a small layer per episode that adds those
over this stage (agent_evals.tasks.rover_transit.stage_layer).

    ~/construction-sim/.venv/bin/python scripts/build_transit_fields.py \
        --output ~/construction-sim/runs/transit-fields

The layout is agent_evals.tasks.transit_layout: one definition for the stage,
the oracle's route and the scorer. Offline; local assets only.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from agent_evals.tasks import transit_layout as L  # noqa: E402
from render_transit import topdown  # noqa: E402

STATION = Path.home() / "construction-sim"
SOURCE = STATION / "runs/gen3-isaac-weeding"
GRASS, TRACK, SOIL = np.array([.30, .40, .17]), np.array([.52, .43, .31]), np.array([.31, .23, .15])


def label(prim, name):
    prim.AddAppliedSchema("SemanticsAPI:Semantics")
    for key, value in (("semanticType", "class"), ("semanticData", name)):
        prim.CreateAttribute("semantic:Semantics:params:" + key, Sdf.ValueTypeNames.String).Set(value)


def mesh(stage, path, vertices, faces, colors=None, color=None, cls="background"):
    m = UsdGeom.Mesh.Define(stage, path)
    m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(vertices, dtype=np.float32)))
    faces = np.ascontiguousarray(faces, dtype=np.int32)
    m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, dtype=np.int32)))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.ravel()))
    m.CreateSubdivisionSchemeAttr("none")
    m.CreateDoubleSidedAttr(True)
    if colors is not None:
        m.CreateDisplayColorPrimvar(UsdGeom.Tokens.vertex).Set(
            Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(colors, dtype=np.float32)))
    else:
        m.CreateDisplayColorAttr([Gf.Vec3f(*map(float, color))])
    label(m.GetPrim(), cls)
    return m


def collider(prim, material, visible=True):
    UsdPhysics.CollisionAPI.Apply(prim)
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, materialPurpose="physics")
    if not visible:
        UsdGeom.Imageable(prim).CreateVisibilityAttr("invisible")


def place(xf, xyz, yaw=0.0, scale=None):
    xf.AddTranslateOp().Set(Gf.Vec3d(*map(float, xyz)))
    if yaw:
        xf.AddRotateZOp().Set(math.degrees(yaw))
    if scale is not None:
        xf.AddScaleOp().Set(Gf.Vec3f(*map(float, scale)))


def in_rect(poly, x, y):
    xs, ys = [p[0] for p in poly], [p[1] for p in poly]
    return (x >= min(xs)) & (x <= max(xs)) & (y >= min(ys)) & (y <= max(ys))


def terrain(stage, material):
    x0, y0, x1, y1 = L.BOUNDS
    fine = lambda c, h: np.arange(c - h, c + h + 1e-9, 0.1)
    xs = np.unique(np.round(np.r_[np.arange(x0, x1 + 1e-9, 0.25),
                                  *[fine(x + s * L.CULVERT_HALF_M, 0.3) for x in L.CROSSINGS.values() for s in (-1, 1)]], 3))
    ys = np.unique(np.round(np.r_[np.arange(y0, y1 + 1e-9, 0.25), fine(L.DITCH_Y, L.DITCH_HALF_M + 0.2)], 3))
    X, Y = np.meshgrid(xs, ys)
    rng = np.random.default_rng(7)
    z = .012 * np.sin(X * .45 + 1.0) * np.sin(Y * .31) + .006 * np.sin(X * 1.7) * np.cos(Y * 1.3)
    z *= np.clip((np.hypot(X, Y) - 2.5) / 3.0, 0, 1)  # level where the rover starts
    culvert = np.zeros_like(X, dtype=bool)
    for x in L.CROSSINGS.values():
        culvert |= np.abs(X - x) <= L.CULVERT_HALF_M
    bank = np.clip((L.DITCH_HALF_M - np.abs(Y - L.DITCH_Y)) / 0.3, 0, 1)
    z = np.where(culvert, z, z - L.DITCH_DEPTH_M * bank)
    colors = np.broadcast_to(GRASS, X.shape + (3,)).copy()
    for poly in L.TRACKS.values():
        colors[in_rect(poly, X, Y)] = TRACK
    for crop in L.CROPS.values():
        colors[in_rect(crop["polygon"], X, Y)] = SOIL
    colors[in_rect(L.WOODLAND, X, Y)] = [.22, .26, .12]
    colors = np.where((bank > 0)[..., None] & ~culvert[..., None], [.18, .2, .1] + 0.08 * (1 - bank)[..., None], colors)
    colors *= (0.9 + 0.2 * rng.random(X.shape))[..., None]
    ny, nx = X.shape
    idx = np.arange(X.size).reshape(X.shape)[:-1, :-1].ravel()
    faces = np.vstack([np.stack((idx, idx + 1, idx + nx + 1), 1), np.stack((idx, idx + nx + 1, idx + nx), 1)])
    ground = mesh(stage, "/World/Terrain", np.stack([X, Y, z], -1).reshape(-1, 3), faces,
                  colors=np.clip(colors, 0, 1).reshape(-1, 3))
    collider(ground.GetPrim(), material)
    return len(xs) * len(ys)


def _plants(base_xy, heights, radii, leaves, rng):
    """Low-poly plants: `leaves` triangles fanned from a stem top, each plant its own size."""
    verts, faces = [], []
    for (x, y), h, r in zip(base_xy, heights, radii):
        o = len(verts)
        verts.append([x, y, 0.0])
        a0 = rng.uniform(0, 2 * math.pi)
        for k in range(leaves):
            a = a0 + 2 * math.pi * k / leaves
            verts += [[x + r * math.cos(a - .35), y + r * math.sin(a - .35), h * (0.55 + 0.2 * (k % 2))],
                      [x + r * math.cos(a + .35), y + r * math.sin(a + .35), h * (0.55 + 0.2 * (k % 2))],
                      [x + 0.25 * r * math.cos(a), y + 0.25 * r * math.sin(a), h]]
            b = o + 1 + 3 * k
            faces += [[o, b, b + 1], [b + 2, b, b + 1]]
    return np.array(verts), np.array(faces)


def crops(stage, rng):
    counts = {}
    for name, crop in L.CROPS.items():
        poly = crop["polygon"]
        (xa, ya), (xb, yb) = poly[0], poly[2]
        along_x = crop["rows"] == "x"
        kind = crop["crop"]
        pitch, step, h, r, leaves, color = {
            "soybean": (L.ROW_PITCH_M, 0.12, (0.12, 0.2), (0.08, 0.13), 4, (.25, .48, .14)),
            "maize": (L.ROW_PITCH_M, 0.22, (0.16, 0.23), (0.12, 0.18), 5, (.32, .5, .16)),
            # Every crop stays under nav_model's 0.25 m obstacle height: taller (0.5 m wheat,
            # 2 m maize), the
            # odometry-anchored grid misplaced them after wheel slip in turns and stopped the rover.
            "wheat": (0.25, 0.08, (0.14, 0.2), (0.06, 0.1), 3, (.45, .58, .22)),
            "beet": (0.5, 0.3, (0.15, 0.22), (0.15, 0.22), 6, (.2, .42, .15)),
        }[kind]
        lo, hi = (ya, yb) if along_x else (xa, xb)
        a, b = (xa, xb) if along_x else (ya, yb)
        rows = np.arange(lo + pitch / 2, hi - pitch / 4, pitch)
        pos = []
        for c in rows:
            t = np.arange(a + step / 2, b, step) + rng.uniform(-.25, .25, int(np.ceil((b - a - step / 2) / step))) * step
            t = t[(t > a) & (t < b)]
            off = c + rng.normal(0, 0.015, len(t))
            pos += list(zip(t, off)) if along_x else list(zip(off, t))
        v, f = _plants(pos, rng.uniform(*h, len(pos)), rng.uniform(*r, len(pos)), leaves, rng)
        if kind == "maize" and h[0] > 0.5:  # a grown stalk per plant: two crossed thin quads
            sv, sf = [], []
            for (x, y), hh in zip(pos, rng.uniform(*h, len(pos))):
                for dx, dy in ((0.03, 0), (0, 0.03)):
                    k = len(v) + len(sv)
                    sv += [[x - dx, y - dy, 0], [x + dx, y + dy, 0], [x + dx, y + dy, hh], [x - dx, y - dy, hh]]
                    sf += [[k, k + 1, k + 2], [k, k + 2, k + 3]]
            v, f = np.vstack([v, sv]), np.vstack([f, sf])
        shade = np.array(color) * (0.85 + 0.3 * rng.random((len(v), 1)))
        mesh(stage, f"/World/Crops/{name}", v, f, colors=np.clip(shade, 0, 1), cls="crop_foliage")
        counts[name] = {"crop": kind, "rows": len(rows), "plants": len(pos)}
    return counts


def solid(stage, path, s, material, visible=True, cls="obstruction"):
    """One collision solid of the layout as a USD Cube or Cylinder."""
    if s["shape"] == "box":
        g = UsdGeom.Cube.Define(stage, path)
        g.CreateSizeAttr(1.0)
        place(g, [*s["c"], s["z0"] + s["size"][2] / 2], s["yaw"], s["size"])
    else:
        g = UsdGeom.Cylinder.Define(stage, path)
        g.CreateRadiusAttr(float(s["r"]))
        g.CreateHeightAttr(float(s["h"]))
        g.CreateAxisAttr("Z")
        place(g, [*s["c"], s["z0"] + s["h"] / 2])
    g.CreateDisplayColorAttr([Gf.Vec3f(*map(float, s["color"]))])
    label(g.GetPrim(), cls)
    collider(g.GetPrim(), material, visible)
    return g


def blob(stage, path, xyz, radii, color, cls):
    s = UsdGeom.Sphere.Define(stage, path)
    s.CreateRadiusAttr(1.0)
    place(s, xyz, scale=radii)
    s.CreateDisplayColorAttr([Gf.Vec3f(*map(float, color))])
    label(s.GetPrim(), cls)


def scenery(stage, material, rng):
    for s in L.static_solids():
        path = f"/World/Scenery/{s['name']}"
        if s["kind"] == "hedge":
            solid(stage, path + "_collision", s, material, visible=False, cls="barrier")
            (x, y), (l, w, h) = s["c"], s["size"]
            n = max(1, int(l / 0.8))
            for k in range(n):
                px = x - l / 2 + (k + 0.5) * l / n
                r = rng.uniform(0.55, 0.85)
                blob(stage, f"{path}_leaf{k}", [px + rng.uniform(-.2, .2), y + rng.uniform(-.1, .1), h * 0.5],
                     [r, w / 2 + 0.15, h * 0.55], np.array([.2, .33, .12]) * rng.uniform(.8, 1.15), "barrier")
        elif s["kind"] == "tree":
            solid(stage, path, s, material, cls="obstruction")
            for k in range(3):
                r = rng.uniform(1.4, 2.2)
                blob(stage, f"{path}_crown{k}", [s["c"][0] + rng.uniform(-.8, .8), s["c"][1] + rng.uniform(-.8, .8),
                                                 s["h"] + r * 0.6 + k * 0.4], [r, r, r * 0.8],
                     np.array([.18, .32, .1]) * rng.uniform(.8, 1.2), "obstruction")
        else:
            solid(stage, path, s, material, cls="barrier")
    # The woodland behind its edge: crowns only, out of the rover's reach.
    for k in range(36):
        x, y = rng.uniform(-17, -3), rng.uniform(7, 33)
        r = rng.uniform(1.6, 2.6)
        blob(stage, f"/World/Scenery/wood{k}", [x, y, 3.0 + r * 0.5], [r, r, r * 0.8],
             np.array([.16, .3, .1]) * rng.uniform(.8, 1.2), "obstruction")
        cyl = UsdGeom.Cylinder.Define(stage, f"/World/Scenery/wood{k}_trunk")
        cyl.CreateRadiusAttr(0.22)
        cyl.CreateHeightAttr(3.2)
        place(cyl, [x, y, 1.6])
        cyl.CreateDisplayColorAttr([Gf.Vec3f(.3, .23, .16)])


def copy_robot(stage, source_layer, start):
    layer = stage.GetRootLayer()
    for path in ("/World/Physics", "/World/Surface", "/World/Light", "/World/Sun", "/World/Robot"):
        if not Sdf.CopySpec(source_layer, path, layer, path):
            raise RuntimeError(f"could not copy {path}")
    robot = stage.GetPrimAtPath("/World/Robot")
    chassis = UsdGeom.Xformable(stage.GetPrimAtPath("/World/Robot/chassis")).GetOrderedXformOps()[0].Get()
    shift = Gf.Vec3d(start[0] - chassis[0], start[1] - chassis[1], 0.0)
    for child in robot.GetChildren():
        ops = UsdGeom.Xformable(child).GetOrderedXformOps() if child.IsA(UsdGeom.Xformable) else []
        if ops and ops[0].GetOpType() == UsdGeom.XformOp.TypeTranslate and child.HasAPI(UsdPhysics.RigidBodyAPI):
            ops[0].Set(ops[0].Get() + shift)
    return [round(v, 3) for v in shift]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=STATION / "runs/transit-fields")
    parser.add_argument("--source", type=Path, default=SOURCE)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(11)
    stage_path = out / "base.usdc"
    if stage_path.exists():
        stage_path.unlink()
    stage = Usd.Stage.CreateNew(str(stage_path))
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    source = Sdf.Layer.FindOrOpen(str(args.source / "weed-pass.usdc"))
    shift = copy_robot(stage, source, L.NOMINAL_START)
    material = UsdShade.Material(stage.GetPrimAtPath("/World/Surface"))
    vertices = terrain(stage, material)
    planted = crops(stage, rng)
    scenery(stage, material, rng)
    stage.GetRootLayer().Save()
    manifest = json.loads((args.source / "lane-pass.json").read_text())
    manifest["stage"] = "base.usdc"
    (out / "isaac.json").write_text(json.dumps(manifest, indent=2) + "\n")
    layout = {"bounds": L.BOUNDS, "tracks": L.TRACKS, "crops": L.CROPS, "ditch": L.ditch_rects(),
              "woodland": L.WOODLAND, "entry": L.ENTRY, "static_solids": L.static_solids(),
              "robot_shift_m": shift, "terrain_vertices": vertices, "plants": planted,
              "source_stage": str(args.source / "weed-pass.usdc")}
    (out / "layout.json").write_text(json.dumps(layout, indent=2) + "\n")
    topdown(out / "layout.png", title="transit farm: static layout (yellow box: field B entry zone)")
    print(json.dumps({"stage": str(stage_path), "robot_shift_m": shift, "terrain_vertices": vertices,
                      "plants": planted}, indent=2))


if __name__ == "__main__":
    main()
