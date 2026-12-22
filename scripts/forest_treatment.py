"""Build and score the Inicio forest surface-fuel treatment plot.

The public mission.json contains survey bounds and startup pose. forest.json is
evaluation-only. Frames should render groups 0–2; the native depth camera sees
the same vegetation removal as the RGB camera.
"""

import argparse
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image

from build_two_fields import vegetation
from scene_pipeline.agriculture import compile_environment, terrain_data
from scene_pipeline.forest_cut import CutModel
from scene_pipeline.polyhaven import skybox

ASSETS = Path(__file__).resolve().parents[1] / "mujoco" / "forest_treatment"
LO = np.array([-4.0, -2.1])
HI = np.array([4.0, 2.1])
ISLANDS = [(0.85, 2.25, 0.82), (3.45, -2.94, 0.68)]
SEED = 8573


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def mesh(spec, name, v, f):
    spec.add_mesh(
        name=name,
        uservert=np.asarray(v).ravel(),
        userface=np.asarray(f).ravel(),
        inertia=mj.mjtMeshInertia.mjMESH_INERTIA_SHELL,
        maxhullvert=32,
    )
    return name


def decorative(body, name, shape, color, **kw):
    return body.add_geom(
        name=name,
        type=shape,
        rgba=[*color, 1],
        group=2,
        contype=0,
        conaffinity=0,
        mass=0,
        **kw,
    )


def obstacle_footprints(model, protected):
    """Project the solid obstacle geometry onto the terrain for evaluation maps."""
    from scipy.spatial import ConvexHull

    data = mj.MjData(model)
    mj.mj_forward(model, data)
    records = []
    for name in protected:
        geom = model.geom(name).id
        pos = data.geom_xpos[geom]
        rot = data.geom_xmat[geom].reshape(3, 3)
        if model.geom_type[geom] == mj.mjtGeom.mjGEOM_CAPSULE:
            low = pos - np.sign(rot[2, 2]) * model.geom_size[geom, 1] * rot[:, 2]
            records.append(
                dict(
                    name=name,
                    kind="trunk",
                    xy_m=low[:2].tolist(),
                    radius_m=float(model.geom_size[geom, 0]),
                )
            )
        else:
            index = model.geom_dataid[geom]
            first = model.mesh_vertadr[index]
            verts = (
                model.mesh_vert[first : first + model.mesh_vertnum[index]] @ rot.T + pos
            )
            poly = verts[ConvexHull(verts[:, :2]).vertices, :2]
            records.append(
                dict(
                    name=name,
                    kind="rock",
                    xy_m=poly.mean(axis=0).tolist(),
                    vertices_m=poly.tolist(),
                )
            )
    return records


def build(source, out, weed_source=None):
    bundle = read(source / "bundle.json")
    if bundle["input_config"] != read(ASSETS / "forest_inicio.json"):
        raise ValueError("Forest input does not match the native Inicio work order")
    z, bounds = terrain_data(bundle, source)
    env, _ = compile_environment(dict(bundle, instances=[]), source)
    terrain = next(g for g in env.geoms if g.name == "terrain")
    floor = BytesIO()
    Image.open(ASSETS / "floor.jpg").save(floor, "PNG")
    env.assets["forest_floor.png"] = floor.getvalue()
    env.add_texture(
        name="litter", type=mj.mjtTexture.mjTEXTURE_2D, file="forest_floor.png"
    )
    material = env.add_material(
        name="leaf_litter", texuniform=1, texrepeat=[0.58, 0.58], specular=0.04
    )
    material.textures[mj.mjtTextureRole.mjTEXROLE_RGB] = "litter"
    terrain.material = "leaf_litter"
    terrain.rgba = [1, 1, 1, 1]
    buf = BytesIO()
    Image.fromarray(skybox(np.asarray(Image.open(ASSETS / "sky.jpg")), size=384)).save(
        buf, "PNG"
    )
    env.assets["forest_sky.png"] = buf.getvalue()
    env.add_texture(
        name="sky",
        type=mj.mjtTexture.mjTEXTURE_SKYBOX,
        file="forest_sky.png",
        gridsize=[4, 3],
        gridlayout=".U..LFRB.D..",
    )
    env.visual.map.zfar = 40
    rng = np.random.default_rng(SEED)

    def ground(x, y):
        uv = (
            (np.array([x, y]) - bounds[0])
            / (bounds[1] - bounds[0])
            * [z.shape[1] - 1, z.shape[0] - 1]
        )
        ix, iy = np.clip(np.floor(uv).astype(int), 0, [z.shape[1] - 2, z.shape[0] - 2])
        fx, fy = uv - [ix, iy]
        return float(
            z[iy, ix] * (1 - fx) * (1 - fy)
            + z[iy, ix + 1] * fx * (1 - fy)
            + z[iy + 1, ix] * (1 - fx) * fy
            + z[iy + 1, ix + 1] * fx * fy
        )

    w = env.worldbody
    # Alamin's mature tree generator supplies the overstory; share the crowns
    # across individuals and keep each retained trunk as a solid obstacle.
    template = vegetation(True, SEED)
    for m in template.meshes:
        mesh(env, "over_" + m.name, m.uservert, m.userface)
    stems = [(0.85, 2.25), (-6.4, 4.7), (5.7, -5.2), (-7.8, -5.7), (7.7, 4.9)]
    for y in [-10, -7.4, 7.4, 10.0]:
        for x in np.arange(-13, 14, 3.7):
            stems.append((x + rng.uniform(-0.7, 0.7), y + rng.uniform(-0.6, 0.6)))
    for x in [-13, 13]:
        for y in [-4.3, -1, 2.8, 5.5]:
            stems.append((x + rng.uniform(-0.4, 0.4), y))
    protected = []
    for i, (x, y) in enumerate(stems):
        root = "retained_tree_%02d" % i
        b = w.add_body(
            name=root,
            pos=[x, y, ground(x, y)],
            euler=[0, 0, rng.uniform(0, 2 * math.pi)],
        )
        for g in template.geoms:
            name = root + "_" + g.name
            if g.type == mj.mjtGeom.mjGEOM_CAPSULE:
                b.add_geom(
                    name=name,
                    type=g.type,
                    fromto=g.fromto,
                    size=g.size,
                    rgba=g.rgba,
                    group=g.group,
                    contype=g.contype,
                    conaffinity=g.conaffinity,
                )
                if g.name == "trunk":
                    protected.append(name)
            else:
                decorative(b, name, g.type, g.rgba[:3], meshname="over_" + g.meshname)
    for i, (x, y, r) in enumerate(
        [(3.45, -2.94, 0.58), (-7.9, 5.2, 0.83), (6.9, 5.7, 0.64), (-9.1, -4.7, 0.56)]
    ):
        root = "retained_rock_%02d" % i
        # Irregular 3-D ellipsoid with a flat base; a real collider for the vehicle.
        v = []
        for a in np.linspace(0, 2 * math.pi, 9, endpoint=False):
            for h, s in [(0.0, 0.83), (0.44, 1.0), (1.0, 0.48)]:
                v.append(
                    [
                        r * s * math.cos(a) * rng.uniform(0.9, 1.1),
                        r * s * math.sin(a) * rng.uniform(0.85, 1.1),
                        h * r * 1.65 * rng.uniform(0.82, 1.08),
                    ]
                )
        from scipy.spatial import ConvexHull

        vv = np.array(v)
        f = ConvexHull(vv).simplices
        w.add_geom(
            name=root,
            type=mj.mjtGeom.mjGEOM_MESH,
            meshname=mesh(env, root, vv, f),
            pos=[x, y, ground(x, y) - 0.015],
            rgba=[0.32, 0.30, 0.25, 1],
        )
        protected.append(root)
    # Native grasses/forbs are instantiated from export metres, rooted around
    # the original keypoint. Use a small set of templates, preserving variation
    # from the L-Py host without duplicating meshes per stem.
    inputs = [(source, bundle)]
    if weed_source is not None:
        inputs.append((weed_source, read(weed_source / "bundle.json")))
    templates = []
    for folder, catalog in inputs:
        weeds = [item for item in catalog["instances"] if item["category"] == "weed"]
        for species in sorted({item["species"] for item in weeds}):
            for item in [i for i in weeds if i["species"] == species][:3]:
                origin = np.array(item["position_m"])
                parts = []
                for record in item["meshes"]:
                    with np.load(folder / record["file"]) as arrays:
                        v, f = arrays["vertices"] - origin, arrays["faces"]
                    if len(f):
                        parts.append((v, f, record))
                height = float(rng.uniform(0.26, 0.49))
                scale = height / max(v[:, 2].max() for v, _, _ in parts)
                parts_meta = []
                leaf_parts = []
                key = species + "_" + item["id"]
                for k, (v, f, record) in enumerate(parts):
                    name = mesh(env, f"weed_{key}_{k}", v * scale, f)
                    parts_meta.append(
                        dict(
                            mesh=name,
                            color=record["rgba"][:3],
                            class_id=record["class_id"],
                        )
                    )
                    if record["class_id"] == 1:
                        leaf_parts.append((v * scale, f))
                if not leaf_parts:
                    raise ValueError(f"No foliage in {key}")
                # Sample actual patches of leaf triangles, lay the fragments flat,
                # and cluster them around the root after the cutter passes.
                v, f = leaf_parts[0]
                centers = v[f].mean(axis=1)
                fragments, faces = [], []
                for j in range(12):
                    anchor = centers[rng.integers(len(f))]
                    selected = f[
                        np.argsort(np.linalg.norm(centers - anchor, axis=1))[:12]
                    ]
                    indices, indices_local = np.unique(selected, return_inverse=True)
                    patch = v[indices] - v[indices].mean(axis=0)
                    _, _, axes = np.linalg.svd(patch, full_matrices=False)
                    patch = patch @ axes.T
                    patch *= min(2.5, 0.08 / max(np.ptp(patch[:, 0]), 0.001))
                    patch[:, 2] *= 0.12
                    angle = rng.uniform(0, 2 * np.pi)
                    patch[:, :2] = patch[:, :2] @ [
                        [np.cos(angle), -np.sin(angle)],
                        [np.sin(angle), np.cos(angle)],
                    ]
                    patch += rng.uniform([-0.10, -0.09, 0.012], [0.10, 0.09, 0.025])
                    faces.extend(indices_local.reshape(-1, 3) + len(fragments))
                    fragments.extend(patch)
                residue = mesh(env, "mulch_" + key, fragments, faces)
                templates.append(
                    dict(
                        species=species,
                        source=key,
                        parts=parts_meta,
                        height=height,
                        residue=residue,
                    )
                )
    if not templates:
        raise ValueError("No native Inicio weeds in input bundles")
    fuels = []

    # Representative roster of mixed, mowable surface fuels sampled throughout
    # the polygon. Retain-zone exclusions carry through to the coverage grid.
    def eligible(xy):
        return all(math.dist(xy, (x, y)) > r + 0.04 for x, y, r in ISLANDS)

    points = []
    for x in np.arange(-3.84, 4, 0.41):
        for y in np.arange(-1.94, 2.1, 0.45):
            xy = np.array([x, y]) + rng.uniform(-0.13, 0.13, 2)
            if np.all(xy > LO) and np.all(xy < HI) and eligible(xy):
                points.append(xy)
    for i, (x, y) in enumerate(points):
        z0 = ground(x, y)
        ident = f"fuel_{i:03d}"
        b = w.add_body(name=ident, mocap=True, pos=[x, y, z0])
        phase = rng.uniform(0, 2 * math.pi)
        quat = [math.cos(phase / 2), 0, 0, math.sin(phase / 2)]
        t = templates[rng.integers(len(templates))]
        for j, part in enumerate(t["parts"]):
            decorative(
                b,
                f"{ident}_part{j}_class{part['class_id']}",
                mj.mjtGeom.mjGEOM_MESH,
                part["color"],
                meshname=part["mesh"],
                quat=quat,
            )
        chips = w.add_body(name=ident + "_mulch", mocap=True, pos=[x, y, z0 - 30])
        decorative(
            chips,
            ident + "_residue",
            mj.mjtGeom.mjGEOM_MESH,
            [0.36, 0.34, 0.16],
            meshname=t["residue"],
            quat=quat,
        )
        kind, source_id, height = t["species"], t["source"], t["height"]
        fuels.append(
            dict(
                id=ident,
                kind=kind,
                source=source_id,
                position_m=[float(x), float(y), z0],
                height_m=height,
            )
        )
    model = env.compile()
    out.mkdir(parents=True, exist_ok=False)
    env.to_zip(str(out / "environment.mjz"))
    write(out / "obstacle_footprints.json", obstacle_footprints(model, protected))
    np.savez_compressed(
        out / "terrain.npz",
        elevation_m=z[::4, ::4].astype(np.float32),
        x_m=np.linspace(bounds[0, 0], bounds[1, 0], z.shape[1])[::4],
        y_m=np.linspace(bounds[0, 1], bounds[1, 1], z.shape[0])[::4],
    )
    # Persist small original assets, hashes and generator metadata needed to
    # audit the native geometry independently of this simulation archive.
    public = dict(
        name="Forest fuels treatment",
        bounds_m=[LO.tolist(), HI.tolist()],
        operating_bounds_m=bounds.tolist(),
        spawn=dict(position_m=[-7.4, 0.0], yaw_rad=0.0),
        cutter_width_m=1.48,
        mission="Masticate the low understory and loose slash throughout the surveyed rectangle. Preserve mature trees and rocks. Keep the drum off outside the rectangle.",
    )
    write(out / "mission.json", public)
    write(out / "generation.json", dict(spawn=public["spawn"], seed=SEED))
    write(
        out / "forest.json",
        dict(
            fuels=fuels,
            protected_geoms=protected,
            islands=ISLANDS,
            terrain_bounds_m=bounds.tolist(),
            terrain_range_m=[float(z.min()), float(z.max())],
            source_sha256=hashlib.sha256(
                (source / "bundle.json").read_bytes()
            ).hexdigest(),
            weed_bundles=[
                dict(
                    path=str(folder.resolve()),
                    sha256=hashlib.sha256(
                        (folder / "bundle.json").read_bytes()
                    ).hexdigest(),
                )
                for folder, _ in inputs
            ],
            native_provenance=bundle["provenance"],
            source_templates=templates,
            cut_assumption="An active rotating cutter must intersect a low vertical root/stem surrogate. Each cut changes the standing plant into a mulch patch.",
            source="Inicio L-Py weed meshes and leaf fragments on Inicio terrain; Alamin retained trees and rocks; Poly Haven CC0 ground texture and panorama.",
        ),
    )
    print(
        json.dumps(
            dict(
                fuels=len(fuels),
                geoms=model.ngeom,
                templates=len(templates),
                terrain_bounds=bounds.tolist(),
            )
        ),
        flush=True,
    )


class Treatment(CutModel):
    """Physical drum pose/rotation determine geometric cuts and plot coverage. The cut
    geometry and the score are scene_pipeline.forest_cut.CutModel (shared with the Isaac
    task); this class feeds it the MuJoCo drum pose and contacts and swaps the visuals."""

    def __init__(self, model, data, field_path, prefix="element/"):
        self.model = model
        self.data = data
        field_path = Path(field_path)
        f = read(field_path / "forest.json")
        self.public = read(field_path / "mission.json")
        g = model.geom(prefix + "cutter")
        with np.load(field_path / "terrain.npz") as a:
            terrain, x, y = a["elevation_m"], a["x_m"], a["y_m"]
        super().__init__(f["fuels"], f["islands"], self.public["bounds_m"], terrain, x, y, g.size[0], g.size[1])
        self.site = model.site(prefix + "cutter_center").id
        self.joint = int(model.joint(prefix + "drum").dofadr[0])
        self.plant_ids = np.array(
            [model.body_mocapid[model.body(n).id] for n in self.ids]
        )
        self.chip_ids = np.array(
            [model.body_mocapid[model.body(n + "_mulch").id] for n in self.ids]
        )
        self.protected = {model.geom(n).id: n for n in f["protected_geoms"]}
        self.robot = {
            i
            for i in range(model.ngeom)
            if (model.geom(i).name or "").startswith(prefix)
        }
        self._target = data

    def on_cut(self, index, t):
        self._target.mocap_pos[self.plant_ids[index]] = self.roots[index] - [0, 0, 30]
        self._target.mocap_pos[self.chip_ids[index]] = self.roots[index]

    def update(self, data, active=True):
        # Scoring contact intersections are never published into control inputs.
        for c in data.contact:
            a, b = map(int, c.geom)
            if (a in self.robot and b in self.protected) or (
                b in self.robot and a in self.protected
            ):
                if c.dist <= 0:
                    self.strike(self.protected[b if b in self.protected else a], float(data.time))
        self._target = data
        self.sweep(float(data.time), data.site_xpos[self.site],
                   data.site_xmat[self.site].reshape(3, 3)[:, 1],
                   bool(active) and abs(data.qvel[self.joint]) >= self.min_speed)

    def apply_cleared(self, ids, data=None):
        """Set the absolute cut mask on the supplied MjData for a replay frame."""
        if data is None:
            data = self.data
        cleared = set(ids)
        bad = cleared - self.index.keys()
        if bad:
            raise ValueError(f"Unknown fuel IDs: {sorted(bad)}")
        mask = np.array([n in cleared for n in self.ids])
        data.mocap_pos[self.plant_ids] = self.roots
        data.mocap_pos[self.chip_ids] = self.roots
        data.mocap_pos[self.plant_ids[mask], 2] -= 30
        data.mocap_pos[self.chip_ids[~mask], 2] -= 30
        self.cleared = cleared
        mj.mj_kinematics(self.model, data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--weed-source", type=Path)
    args = parser.parse_args()
    build(args.source, args.output, args.weed_source)
