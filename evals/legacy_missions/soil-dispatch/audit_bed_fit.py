"""Check the loaded soil against the rendered steel, independently of Newton's collider."""

import json
from pathlib import Path

import mujoco as mj
import numpy as np
from pxr import Usd, UsdGeom
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import distance_transform_edt


def steel_surface(mesh, bed_position, bed_rotation):
    # Rasterize the uppermost upward-facing triangle at each XY sample, in
    # bed coordinates. The model can contain both inner and outer steel faces.
    mat = np.asarray(mesh.ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
    vertices = np.asarray(mesh.GetPointsAttr().Get()) @ mat[:3, :3] + mat[3, :3]
    vertices = (vertices - bed_position) @ bed_rotation
    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
    xs = np.arange(-1.16, 5.181, 0.025)
    ys = np.arange(-1.64, 1.641, 0.025)
    height = np.full((len(xs), len(ys)), np.nan)
    for polygon in np.split(indices, np.cumsum(counts)[:-1]):
        for i in range(2, len(polygon)):
            tri = vertices[polygon[[0, i - 1, i]]]
            u, v = tri[1:] - tri[0]
            nz = np.cross(u, v)[2]
            if nz < 0.001:
                continue
            a, b = np.searchsorted(xs, [min(tri[:, 0]), max(tri[:, 0])])
            c, d = np.searchsorted(ys, [min(tri[:, 1]), max(tri[:, 1])])
            x = xs[a:b, None] - tri[0, 0]
            y = ys[None, c:d] - tri[0, 1]
            alpha = (x * v[1] - y * v[0]) / nz
            beta = (y * u[0] - x * u[1]) / nz
            valid = (alpha >= 0) & (beta >= 0) & (alpha + beta <= 1)
            z = tri[0, 2] + alpha * u[2] + beta * v[2]
            height[a:b, c:d] = np.fmax(height[a:b, c:d], np.where(valid, z, np.nan))
    nearest = distance_transform_edt(
        ~np.isfinite(height), return_indices=True, return_distances=False
    )
    sample = RegularGridInterpolator((xs, ys), height[tuple(nearest)])

    def outside(pts):
        xy = pts[:, :2].clip([xs[0], ys[0]], [xs[-1], ys[-1]])
        beyond = (abs(pts[:, 1]) > 1.68) | (pts[:, 0] > 5.19) | (pts[:, 0] < -1.22)
        return beyond | (pts[:, 2] < sample(xy) - 0.025)

    return outside


def audit(run):
    stage = Usd.Stage.Open(str(run / "site.usdc"))
    chassis = next(p for p in stage.Traverse() if p.GetName() == "Rivera").GetParent()
    mesh = next(
        UsdGeom.Mesh(p)
        for p in Usd.PrimRange(chassis)
        if p.IsA(UsdGeom.Mesh) and p.GetParent().GetName() == "ADT_Bed"
    )
    transform = np.asarray(
        UsdGeom.Xformable(chassis).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    )
    rotation = transform[:3, :3].T
    model = mj.MjModel.from_xml_path(str(run / "scene/dispatch.xml"))
    data = mj.MjData(model)
    bed = model.body("bed_body").id
    origin = transform[3, :3] + rotation @ model.body_pos[bed]
    outside = steel_surface(mesh, origin, rotation)
    local = (
        np.asarray(
            UsdGeom.Mesh(stage.GetPrimAtPath("/World/Dirt")).GetPointsAttr().Get()
        )
        - origin
    ) @ rotation
    # At spawn the excavation mound is separate from the preloaded bed.
    region = np.all((local > [-1.6, -2.3, -0.8]) & (local < [7.5, 2.3, 2.6]), axis=1)
    with np.load(run / "scene/mixed-seeds.npz") as seeds:
        preload = ~seeds["mound"]
        mass = seeds["mass"]
    with np.load(run / "playback.npz") as replay:
        q = replay["qpos"]
        time = (replay["steps"] + 1) * float(replay["dt"])
    with np.load(run / "soil-playback.npz") as replay:
        world = replay["pos"]
    assert len(world) == len(q)
    hoist = model.joint("hoist").qposadr[0]
    end = next((k for k, state in enumerate(q) if abs(state[hoist]) > 0.01), len(q))
    events = json.loads((run / "events.json").read_text())
    pickup_time = next((e["time"] for e in events if e["op"] == "request_load" and
                        "complete" in str(e.get("result", "")).lower()), np.inf)
    lo, hi = np.asarray(json.loads((run / "vehicle.json").read_text())["bed_bounds_m"])
    scooped = np.zeros_like(preload)
    pickup_index = np.searchsorted(time, pickup_time)
    worst_cargo_under = 0.0
    worst = 0.0
    worst_under = 0.0
    initial_outside = None
    for frame in range(end):
        data.qpos[:] = q[frame]
        mj.mj_kinematics(model, data)
        local_particles = (world[frame] - data.xpos[bed]) @ data.xmat[bed].reshape(3, 3)
        exterior = outside(local_particles)
        if frame == pickup_index:
            scooped = ~preload & np.all((local_particles > lo) & (local_particles < hi), axis=1)
        outside_kg = float(mass[exterior & preload].sum())
        if frame == 0:
            initial_outside = outside_kg
        worst = max(worst, outside_kg)
        x, y = local_particles[:, :2].T
        footprint = (x >= -1.16) & (x <= 5.18) & (abs(y) <= 1.64)
        worst_under = max(worst_under, float(mass[exterior & footprint & preload].sum()))
        if frame >= pickup_index:
            worst_cargo_under = max(worst_cargo_under, float(mass[exterior & footprint & (preload | scooped)].sum()))
    return dict(
        haul_cargo_samples=max(0, int(end - pickup_index)),
        worst_haul_dirt_mass_under_steel_kg=round(worst_cargo_under, 3) if pickup_index < end else None,
        initial_cargo_vertices=int(region.sum()),
        initial_vertices_outside=int(outside(local[region]).sum()),
        vertical_tolerance_m=0.025,
        pre_tip_samples=end,
        initial_preloaded_dirt_mass_outside_kg=round(initial_outside, 3) if end else None,
        worst_preloaded_dirt_mass_under_steel_kg=round(worst_under, 3),
        worst_preloaded_dirt_mass_outside_kg=round(worst, 3),
    )


if __name__ == "__main__":
    result = audit(Path.cwd())
    Path("bed-fit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)
