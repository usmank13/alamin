"""Seeded forest fuel-treatment plots for the `forest-t2` agent eval.

A variant of `forest_treatment.build` whose layout depends on a seed: the
number and placement of retained trees and rocks inside and along the plot
change, so some seeds leave whole lanes open and others break most lanes and
force the machine around obstacles. Every layout is checked to be solvable by
the lane planner below (the scripted oracle's plan) before it is accepted.

The fuel plants are Inicio L-Py weed specimens (Palmer amaranth and parthenium)
taken once from an Inicio simulation bundle into a small template file
(`templates`). Terrain is a gently undulating procedural heightfield. Outputs
match what `forest_treatment.Treatment` scores: `environment.mjz`,
`mission.json`, `generation.json`, `forest.json` (private), `terrain.npz`,
plus `layout.json` (private: obstacles, buffers, the oracle's plan).

    python scripts/forest_plot.py templates BUNDLE_DIR OUT_DIR
    python scripts/forest_plot.py build SEED TEMPLATE_DIR OUT_DIR
"""

from __future__ import annotations

import argparse
import json
import math
from io import BytesIO
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image

ASSETS = Path(__file__).resolve().parents[1] / "mujoco" / "forest_treatment"
PLOT = np.array([[-6.0, -3.5], [6.0, 3.5]])  # the treatment rectangle, metres
BOUNDS = np.array([[-17.0, -11.0], [17.0, 11.0]])  # terrain / operating area
SPAWN = dict(position_m=[-11.0, 0.0], yaw_rad=0.0)
BUFFER_M = 1.0  # keep the drum this far from the edge of a retained tree or rock
TRUNK_R = 0.19  # vegetation(True) trunk radius
DRUM_HALF = 0.74  # half the 1.48 m working width
DRUM_R = 0.185
BODY_HALF = 0.888 + 0.40  # carrier half width plus the nav grid's lateral standoff
LANE_EDGE = PLOT[1, 1] - DRUM_HALF - 0.06  # outermost lane centre the head gate allows
MIN_ESTIMATE = {"sparse": 0.82, "medium": 0.76, "dense": 0.70}  # oracle-plan coverage a layout must allow
STAGE_X = 9.8  # |x| of the chassis when staging outside the plot ends (1.7 m behind a strip start)


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


# ---------------------------------------------------------------- layout


def lanes(count=5):
    return np.linspace(-LANE_EDGE, LANE_EDGE, count)


def blocked_intervals(y, islands, margin=0.12):
    """x intervals where a drum centred on lane y would treat inside a buffer."""
    out = []
    for cx, cy, r in islands:
        d = abs(cy - y) - DRUM_HALF
        if d >= r + margin:
            continue
        half = math.sqrt(max(0.0, (r + margin) ** 2 - max(0.0, d) ** 2)) + DRUM_R
        out.append((cx - half, cx + half))
    return sorted(out)


X0 = PLOT[0, 0] + DRUM_R + 0.03  # drum end points of a full-length strip
X1 = PLOT[1, 0] - DRUM_R - 0.03


def strip_options(islands, ys=None, min_len=0.6):
    """Every candidate strip: for each drum line y, the free stretch reachable from
    the west end (cut eastward) and from the east end (cut westward), or the whole
    length when nothing blocks the line. A stretch boxed in between two buffers is
    not attempted: the carrier cannot be staged inside it."""
    ys = np.round(np.arange(-LANE_EDGE, LANE_EDGE + 1e-6, 0.15), 3) if ys is None else ys
    out = []
    for y in ys:
        cuts = blocked_intervals(float(y), islands)
        if not cuts:
            out.append(dict(y=float(y), start=X0, end=X1, full=True))
            continue
        west, east = min(c[0] for c in cuts), max(c[1] for c in cuts)
        if west - X0 >= min_len:
            out.append(dict(y=float(y), start=X0, end=float(west), full=False))
        if X1 - east >= min_len:
            out.append(dict(y=float(y), start=X1, end=float(east), full=False))
    return out


def _cells(islands):
    xs = np.arange(PLOT[0, 0] + 0.05, PLOT[1, 0], 0.1)
    ys = np.arange(PLOT[0, 1] + 0.05, PLOT[1, 1], 0.1)
    X, Y = np.meshgrid(xs, ys)
    eligible = np.ones(X.shape, bool)
    for cx, cy, r in islands:
        eligible &= (X - cx) ** 2 + (Y - cy) ** 2 > r * r
    return X, Y, eligible


def _swath(X, Y, j, half=DRUM_HALF - 0.05):
    a, b = sorted((j["start"], j["end"]))
    return (abs(Y - j["y"]) <= half) & (X >= a - DRUM_R + 0.05) & (X <= b + DRUM_R - 0.05)


def strip_cost_s(j):
    """Rough machine time of a strip: staging and turns, the cut, and backing out."""
    length = abs(j["end"] - j["start"])
    return 30.0 + length / 0.45 + (0 if j["full"] else length / 0.45)


def plan(islands, budget_s=470.0, min_gain_m2=1.5):
    """The oracle's strips, chosen greedily by new eligible area per second of
    machine time within a time budget."""
    X, Y, eligible = _cells(islands)
    options = strip_options(islands)
    masks = [_swath(X, Y, j) & eligible for j in options]
    done = np.zeros(X.shape, bool)
    chosen, spent = [], 0.0
    while True:
        best, score = None, 0.0
        for k, (j, m) in enumerate(zip(options, masks)):
            gain = (m & ~done).sum() * 0.01
            if gain >= min_gain_m2 and spent + strip_cost_s(j) <= budget_s and gain / strip_cost_s(j) > score:
                best, score = k, gain / strip_cost_s(j)
        if best is None:
            break
        chosen.append(options[best])
        done |= masks[best]
        spent += strip_cost_s(options[best])
    return chosen, float(done.sum() / eligible.sum())


def corridor_clear(y, obstacles, x0=-STAGE_X - 1.6, x1=STAGE_X + 1.6, margin=0.5):
    """Whether the carrier can drive along y from one staging end to the other."""
    for o in obstacles:
        if x0 - o["r"] <= o["x"] <= x1 + o["r"] and abs(o["y"] - y) < BODY_HALF + o["r"] + margin:
            return False
    return True


def design(seed: int) -> dict:
    """The seeded layout. Deterministic per seed; retried until it is solvable."""
    rng = np.random.default_rng([seed, 7031])
    for attempt in range(2000):
        # The seed sets how crowded the plot is, so every split mixes all three.
        density = ("sparse", "medium", "dense")[seed % 3]
        n_trees = {"sparse": 1, "medium": int(rng.integers(2, 4)), "dense": int(rng.integers(2, 4))}[density]
        n_rocks = {"sparse": int(rng.integers(1, 3)), "medium": int(rng.integers(1, 4)),
                   "dense": int(rng.integers(2, 4))}[density]
        n_edge = int(rng.integers(0, 3))
        obstacles = []

        def fits(o, gap):
            return all(math.dist((o["x"], o["y"]), (p["x"], p["y"])) >= o["r"] + p["r"] + gap for p in obstacles)

        def rock(**where):
            # Boulders of mixed size; some stand below the nav grid's 0.75 m tall-cell cutoff
            # and are then visible only to the cameras.
            r = float(rng.uniform(0.3, 0.7))
            return dict(kind="rock", r=r, h=round(r * float(rng.uniform(1.1, 1.8)), 3), **where)

        def place(make, count):
            placed = 0
            for _ in range(200):
                if placed == count:
                    break
                o = make()
                # Leave room for the carrier (and a strip) between trees.
                if fits(o, 2 * BUFFER_M + (0.2 if o["kind"] == "rock" else 1.0)):
                    obstacles.append(o)
                    placed += 1

        place(lambda: dict(kind="tree", x=float(rng.uniform(-4.3, 4.3)), y=float(rng.uniform(-3.1, 3.1)),
                           r=TRUNK_R), n_trees)
        # One rock sits on a swath line, so the strips there must be segmented.
        place(lambda: rock(x=float(rng.uniform(-4.3, 4.3)), y=float(rng.choice(lanes()) + rng.uniform(-0.15, 0.15)),
                           on_lane=True), 1)
        place(lambda: rock(x=float(rng.uniform(-4.3, 4.3)), y=float(rng.uniform(-3.1, 3.1))), n_rocks - 1)
        for _ in range(n_edge):
            side = rng.choice([-1, 1])
            if rng.random() < 0.6:
                make = lambda: dict(kind="tree", x=float(rng.uniform(-4.0, 4.0)), r=TRUNK_R, edge=True,
                                    y=float(side * (PLOT[1, 1] + rng.uniform(0.4, 1.3))))
            else:
                make = lambda: rock(x=float(rng.uniform(-4.0, 4.0)), edge=True,
                                    y=float(side * (PLOT[1, 1] + rng.uniform(0.5, 1.2))))
            place(make, 1)
        islands = [(o["x"], o["y"], o["r"] + BUFFER_M) for o in obstacles]
        corridors = [float(y) for y in (*lanes(), -5.4, 5.4) if corridor_clear(y, obstacles)]
        jobs, estimate = plan(islands)
        inside = [o for o in obstacles if not o.get("edge")]
        if (corridors and estimate >= MIN_ESTIMATE[density] and any(o["kind"] == "tree" for o in inside)
                and any(o.get("on_lane") for o in obstacles)):
            return dict(seed=seed, attempt=attempt, density=str(density), obstacles=obstacles,
                        islands=islands, corridors=corridors, plan_estimate=round(estimate, 4),
                        jobs=jobs)
    raise RuntimeError(f"no solvable layout for seed {seed}")


# ---------------------------------------------------------------- fuel templates


def templates(bundle_dir: Path, out: Path, per_species=3, seed=8573):
    """Extract Inicio weed specimens (scaled to understory height) and their
    flattened mulch residue from a simulation bundle into `out/templates.npz`."""
    bundle = json.loads((bundle_dir / "bundle.json").read_text())
    rng = np.random.default_rng(seed)
    arrays, meta = {}, []
    weeds = [i for i in bundle["instances"] if i["category"] == "weed"]
    for species in sorted({w["species"] for w in weeds}):
        for item in [w for w in weeds if w["species"] == species][:per_species]:
            origin = np.array(item["position_m"])
            parts = []
            for record in item["meshes"]:
                with np.load(bundle_dir / record["file"]) as a:
                    v, f = a["vertices"] - origin, a["faces"]
                if len(f):
                    parts.append((v, f, record))
            height = float(rng.uniform(0.26, 0.49))
            scale = height / max(v[:, 2].max() for v, _, _ in parts)
            key = f"t{len(meta)}"
            entry = dict(species=species, source=item["id"], height=height, parts=[])
            leaf = None
            for k, (v, f, record) in enumerate(parts):
                arrays[f"{key}_p{k}_v"] = (v * scale).astype(np.float32)
                arrays[f"{key}_p{k}_f"] = f.astype(np.int32)
                entry["parts"].append(dict(color=record["rgba"][:3], class_id=record["class_id"]))
                if record["class_id"] == 1 and leaf is None:
                    leaf = (v * scale, f)
            if leaf is None:
                continue
            # Patches of the plant's own leaf triangles laid flat around the root.
            v, f = leaf
            centers = v[f].mean(axis=1)
            fragments, faces = [], []
            for _ in range(12):
                anchor = centers[rng.integers(len(f))]
                selected = f[np.argsort(np.linalg.norm(centers - anchor, axis=1))[:12]]
                idx, local = np.unique(selected, return_inverse=True)
                patch = v[idx] - v[idx].mean(axis=0)
                _, _, axes = np.linalg.svd(patch, full_matrices=False)
                patch = patch @ axes.T
                patch *= min(2.5, 0.08 / max(np.ptp(patch[:, 0]), 0.001))
                patch[:, 2] *= 0.12
                a = rng.uniform(0, 2 * np.pi)
                patch[:, :2] = patch[:, :2] @ [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
                patch += rng.uniform([-0.10, -0.09, 0.012], [0.10, 0.09, 0.025])
                faces.extend(local.reshape(-1, 3) + len(fragments))
                fragments.extend(patch)
            arrays[f"{key}_residue_v"] = np.asarray(fragments, np.float32)
            arrays[f"{key}_residue_f"] = np.asarray(faces, np.int32)
            meta.append(entry)
    if not meta:
        raise ValueError(f"no weed specimens in {bundle_dir}")
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "templates.npz", **arrays)
    write(out / "templates.json", dict(templates=meta, source_bundle=str(bundle_dir.resolve()),
                                       provenance=bundle.get("provenance", {}).get("inicio_revision")))
    return out


# ---------------------------------------------------------------- scene


def terrain(seed):
    """Gentle forest-floor undulation (a few cm), on a 0.2 m grid."""
    from scipy.ndimage import gaussian_filter

    rng = np.random.default_rng([seed, 11])
    xs = np.arange(BOUNDS[0, 0], BOUNDS[1, 0] + 1e-6, 0.2)
    ys = np.arange(BOUNDS[0, 1], BOUNDS[1, 1] + 1e-6, 0.2)
    z = 0.045 * gaussian_filter(rng.normal(size=(len(ys), len(xs))), 7) / 0.04
    z += 0.006 * gaussian_filter(rng.normal(size=z.shape), 1)
    return xs, ys, np.clip(z, -0.08, 0.08)


def mesh(spec, name, v, f):
    spec.add_mesh(name=name, uservert=np.asarray(v).ravel(), userface=np.asarray(f).ravel(),
                  inertia=mj.mjtMeshInertia.mjMESH_INERTIA_SHELL, maxhullvert=32)
    return name


def decorative(body, name, color, **kw):
    return body.add_geom(name=name, type=mj.mjtGeom.mjGEOM_MESH, rgba=[*color, 1], group=2,
                         contype=0, conaffinity=0, mass=0, **kw)


def build(seed: int, template_dir: Path, out: Path) -> dict:
    from scipy.spatial import ConvexHull

    from build_two_fields import vegetation
    from forest_treatment import obstacle_footprints
    from scene_pipeline.agriculture import compile_environment
    from scene_pipeline.polyhaven import skybox

    layout = design(seed)
    rng = np.random.default_rng([seed, 23])
    out.mkdir(parents=True, exist_ok=False)
    xs, ys, z = terrain(seed)
    np.savez_compressed(out / "terrain_full.npz", elevation_m=z.astype(np.float32))
    bundle = dict(terrain=dict(file="terrain_full.npz", bounds_m=BOUNDS.tolist()), instances=[],
                  class_names={}, rows=[])
    env, _ = compile_environment(bundle, out)
    (out / "terrain_full.npz").unlink()
    np.savez_compressed(out / "terrain.npz", elevation_m=z.astype(np.float32), x_m=xs, y_m=ys)

    def ground(x, y):
        i = int(np.clip(np.searchsorted(xs, x) - 1, 0, len(xs) - 2))
        j = int(np.clip(np.searchsorted(ys, y) - 1, 0, len(ys) - 2))
        u, v = (x - xs[i]) / (xs[i + 1] - xs[i]), (y - ys[j]) / (ys[j + 1] - ys[j])
        return float((1 - u) * (1 - v) * z[j, i] + u * (1 - v) * z[j, i + 1] + (1 - u) * v * z[j + 1, i]
                     + u * v * z[j + 1, i + 1])

    terrain_geom = next(g for g in env.geoms if g.name == "terrain")
    floor = BytesIO()
    Image.open(ASSETS / "floor.jpg").save(floor, "PNG")
    env.assets["forest_floor.png"] = floor.getvalue()
    env.add_texture(name="litter", type=mj.mjtTexture.mjTEXTURE_2D, file="forest_floor.png")
    material = env.add_material(name="leaf_litter", texuniform=1, texrepeat=[0.58, 0.58], specular=0.04)
    material.textures[mj.mjtTextureRole.mjTEXROLE_RGB] = "litter"
    terrain_geom.material = "leaf_litter"
    terrain_geom.rgba = [1, 1, 1, 1]
    buf = BytesIO()
    Image.fromarray(skybox(np.asarray(Image.open(ASSETS / "sky.jpg")), size=384)).save(buf, "PNG")
    env.assets["forest_sky.png"] = buf.getvalue()
    env.add_texture(name="sky", type=mj.mjtTexture.mjTEXTURE_SKYBOX, file="forest_sky.png",
                    gridsize=[4, 3], gridlayout=".U..LFRB.D..")
    env.visual.map.zfar = 40
    w = env.worldbody

    template = vegetation(True, 8573)
    for m in template.meshes:
        mesh(env, "over_" + m.name, m.uservert, m.userface)
    stems = [(o["x"], o["y"]) for o in layout["obstacles"] if o["kind"] == "tree"]
    # Surrounding stand, well clear of the staging ends and corridors.
    for y in (-10.0, -8.6, 8.6, 10.0):
        for x in np.arange(-15.5, 16, 3.6):
            stems.append((x + rng.uniform(-0.6, 0.6), y + rng.uniform(-0.3, 0.3)))
    for x in (-15.6, 15.6):
        for y in (-6.0, -2.0, 2.0, 6.0):
            stems.append((x + rng.uniform(-0.3, 0.3), y + rng.uniform(-0.5, 0.5)))
    protected = []
    for i, (x, y) in enumerate(stems):
        root = "retained_tree_%02d" % i
        b = w.add_body(name=root, pos=[x, y, ground(x, y)], euler=[0, 0, rng.uniform(0, 2 * math.pi)])
        for g in template.geoms:
            name = root + "_" + g.name
            if g.type == mj.mjtGeom.mjGEOM_CAPSULE:
                b.add_geom(name=name, type=g.type, fromto=g.fromto, size=g.size, rgba=g.rgba, group=g.group,
                           contype=g.contype, conaffinity=g.conaffinity)
                if g.name == "trunk":
                    protected.append(name)
            else:
                decorative(b, name, g.rgba[:3], meshname="over_" + g.meshname)
    for i, o in enumerate(o for o in layout["obstacles"] if o["kind"] == "rock"):
        root = "retained_rock_%02d" % i
        r, v = o["r"], []
        for a in np.linspace(0, 2 * math.pi, 9, endpoint=False):
            for h, s in [(0.0, 0.83), (0.44, 1.0), (1.0, 0.48)]:
                # The layout's height `h` is the top of the rock above its base.
                v.append([r * s * math.cos(a) * rng.uniform(0.9, 1.1), r * s * math.sin(a) * rng.uniform(0.85, 1.1),
                          h * o["h"]])
        vv = np.array(v)
        w.add_geom(name=root, type=mj.mjtGeom.mjGEOM_MESH, meshname=mesh(env, root, vv, ConvexHull(vv).simplices),
                   pos=[o["x"], o["y"], ground(o["x"], o["y"]) - 0.015], rgba=[0.32, 0.30, 0.25, 1])
        protected.append(root)

    meta = json.loads((template_dir / "templates.json").read_text())["templates"]
    fuel_templates = []
    with np.load(template_dir / "templates.npz") as a:
        for t, entry in enumerate(meta):
            parts = []
            for k, part in enumerate(entry["parts"]):
                parts.append(dict(mesh=mesh(env, f"weed_{t}_{k}", a[f"t{t}_p{k}_v"], a[f"t{t}_p{k}_f"]), **part))
            residue = mesh(env, f"mulch_{t}", a[f"t{t}_residue_v"], a[f"t{t}_residue_f"])
            fuel_templates.append(dict(entry, parts=parts, residue=residue))
    islands = layout["islands"]
    fuels = []
    lo, hi = PLOT
    for x in np.arange(lo[0] + 0.16, hi[0], 0.41):
        for y in np.arange(lo[1] + 0.16, hi[1], 0.45):
            x1, y1 = np.array([x, y]) + rng.uniform(-0.13, 0.13, 2)
            if not (lo[0] < x1 < hi[0] and lo[1] < y1 < hi[1]):
                continue
            if any(math.dist((x1, y1), (cx, cy)) <= r + 0.04 for cx, cy, r in islands):
                continue
            ident = f"fuel_{len(fuels):03d}"
            z0 = ground(x1, y1)
            phase = rng.uniform(0, 2 * math.pi)
            quat = [math.cos(phase / 2), 0, 0, math.sin(phase / 2)]
            t = fuel_templates[rng.integers(len(fuel_templates))]
            b = w.add_body(name=ident, mocap=True, pos=[x1, y1, z0])
            for j, part in enumerate(t["parts"]):
                decorative(b, f"{ident}_part{j}_class{part['class_id']}", part["color"], meshname=part["mesh"], quat=quat)
            chips = w.add_body(name=ident + "_mulch", mocap=True, pos=[x1, y1, z0 - 30])
            decorative(chips, ident + "_residue", [0.36, 0.34, 0.16], meshname=t["residue"], quat=quat)
            fuels.append(dict(id=ident, kind=t["species"], source=t["source"], position_m=[float(x1), float(y1), z0],
                              height_m=t["height"]))
    model = env.compile()
    env.to_zip(str(out / "environment.mjz"))
    write(out / "obstacle_footprints.json", obstacle_footprints(model, protected))
    public = dict(name="Forest fuels treatment", bounds_m=PLOT.tolist(), operating_bounds_m=BOUNDS.tolist(),
                  spawn=SPAWN, cutter_width_m=1.48, buffer_m=BUFFER_M)
    write(out / "mission.json", public)
    write(out / "generation.json", dict(spawn=SPAWN, seed=seed))
    write(out / "forest.json", dict(fuels=fuels, protected_geoms=protected, islands=islands,
                                    terrain_bounds_m=BOUNDS.tolist(),
                                    source="Inicio L-Py weed meshes (templates); Alamin retained trees and rocks; "
                                           "procedural terrain; Poly Haven CC0 ground texture and panorama."))
    write(out / "layout.json", layout)
    return dict(seed=seed, fuels=len(fuels), geoms=model.ngeom, obstacles=len(layout["obstacles"]),
                density=layout["density"], plan_estimate=layout["plan_estimate"])


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("templates")
    a.add_argument("bundle", type=Path)
    a.add_argument("out", type=Path)
    b = sub.add_parser("build")
    b.add_argument("seed", type=int)
    b.add_argument("templates", type=Path)
    b.add_argument("out", type=Path)
    args = p.parse_args()
    if args.cmd == "templates":
        print(templates(args.bundle, args.out))
    else:
        print(json.dumps(build(args.seed, args.templates, args.out)))
