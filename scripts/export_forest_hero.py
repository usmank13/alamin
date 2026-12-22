"""Export a forest replay for Alamin's Blender hero renderer."""

import argparse
import json
import math
from pathlib import Path

import mujoco as mj
import numpy as np
import trimesh
from forest_hero import readlines
from forest_treatment import Treatment
from replay_video import export_scene


def meshes(model, scene, root):
    with np.load(root / "arrays.npz") as a:
        arrays = dict(a)
    shapes = {}
    next_id = model.nmesh
    for g in scene["geoms"]:
        kind, size = g["kind"], np.asarray(g["size"])
        if kind == 7:
            continue
        key = (kind, *size, g.get("material"))
        if key in shapes:
            g["kind"], g["mesh"] = 7, shapes[key]
            continue
        mesh_id = next_id
        next_id += 1
        if kind == 1:
            rows, cols = int(model.hfield_nrow[0]), int(model.hfield_ncol[0])
            sx, sy, sz, _ = model.hfield_size[0]
            g["repeat"] = (2 * np.array([sx, sy]) * g["repeat"]).tolist()
            x, y = np.meshgrid(np.linspace(-sx, sx, cols), np.linspace(-sy, sy, rows))
            v = np.stack(
                [x.ravel(), y.ravel(), model.hfield_data[: rows * cols] * sz], axis=1
            )
            i = np.arange(rows * cols).reshape(rows, cols)[:-1, :-1].ravel()
            f = np.vstack(
                [
                    np.column_stack((i, i + 1, i + cols + 1)),
                    np.column_stack((i, i + cols + 1, i + cols)),
                ]
            )
            arrays[f"uv{mesh_id}"] = np.column_stack(
                ((v[:, 0] / sx + 1) / 2, (v[:, 1] / sy + 1) / 2)
            )
            arrays[f"fuv{mesh_id}"] = f
        else:
            if kind == 6:
                shape = trimesh.creation.box(extents=2 * size)
            elif kind == 5:
                shape = trimesh.creation.cylinder(
                    radius=size[0], height=2 * size[1], sections=24
                )
            elif kind == 3:
                shape = trimesh.creation.capsule(
                    height=2 * size[1], radius=size[0], count=[8, 12]
                )
            elif kind in (2, 4):
                shape = trimesh.creation.icosphere(subdivisions=2)
                shape.apply_scale(size if kind == 4 else size[0])
            else:
                raise ValueError(g)
            v, f = shape.vertices, shape.faces
        arrays[f"v{mesh_id}"], arrays[f"f{mesh_id}"] = v, f
        g["kind"], g["mesh"] = 7, mesh_id
        shapes[key] = mesh_id
    np.savez_compressed(root / "arrays.npz", **arrays)


def follow_camera(motion, trees, times):
    """Track the tool and chassis with a fixed world orientation and distance."""
    xy = np.asarray([row["xy"] for row in motion])
    drum = np.asarray([row["drum_xy"] for row in motion])
    focus = 0.76 * xy + 0.24 * drum
    radius = max(1, round(0.8 / np.median(np.diff(times)))) if len(times) > 1 else 1
    weights = np.hanning(2 * radius + 1)
    padded = np.pad(focus, ((radius, radius), (0, 0)), mode="edge")
    focus = np.column_stack(
        [np.convolve(col, weights / weights.sum(), "valid") for col in padded.T]
    )
    azimuth, elevation = np.radians([75, -36])
    forward = np.array(
        [
            math.cos(elevation) * math.cos(azimuth),
            math.cos(elevation) * math.sin(azimuth),
            math.sin(elevation),
        ]
    )
    up = np.array(
        [
            -math.sin(elevation) * math.cos(azimuth),
            -math.sin(elevation) * math.sin(azimuth),
            math.cos(elevation),
        ]
    )
    eye = np.column_stack((focus, np.full(len(times), 0.73))) - 8.6 * forward
    cameras = np.column_stack(
        (eye, np.tile(forward, (len(times), 1)), np.tile(up, (len(times), 1)))
    )
    # Keep the exterior foreground consistent throughout the shot.
    sightline = 8.6 * forward[:2]
    hidden = []
    for body, trunk in trees.items():
        offset = trunk - eye[:, :2]
        fraction = offset @ sightline / (sightline @ sightline)
        distance = np.linalg.norm(offset - fraction[:, None] * sightline, axis=1)
        if np.any((fraction > -0.22) & (fraction < 0.85) & (distance < 2.35)):
            hidden.append(body)
    return cameras, [json.dumps(hidden)] * len(times)


def export(run, field, root):
    model = mj.MjSpec.from_zip(str(run / "scene.mjz")).compile()
    d = mj.MjData(model)
    tr = Treatment(model, d, field)
    trace = np.load(run / "trajectory.npz")
    motion = readlines(run / "motion.jsonl")
    export_scene(model, d, model.body_rootid[model.body("element/chassis").id], root)
    scene = json.loads((root / "scene.json").read_text())
    scene["fovy"] = 40
    trees = {}
    for i, b in enumerate(scene["bodies"]):
        if b["name"].startswith("retained_tree_"):
            b["name"] = "oak_" + str(i)
            trees[i] = np.array(b["pos"][:2])
        if model.body_mocapid[i] >= 0:
            b["moving"] = True
    meshes(model, scene, root)
    (root / "scene.json").write_text(json.dumps(scene))
    cuts = [
        e
        for e in json.loads((run / "treatment_events.json").read_text())
        if e["type"] == "cut"
    ]
    front = model.camera("element/nav_front").id
    names = ("tool_head", "nav_left", "nav_rear", "nav_right")
    cameras_extra = [model.camera("element/" + name).id for name in names]
    extra_poses = []
    front_poses = []
    poses = []
    cameras, ghost = follow_camera(motion, trees, trace["t"])
    # At 3x playback each measured 10 Hz pose contributes about one video frame.
    for idx, t in enumerate(trace["t"]):
        d.qpos[:] = trace["qpos"][idx]
        tr.apply_cleared([e["id"] for e in cuts if e["t"] <= t], d)
        mj.mj_forward(model, d)
        front_poses.append(np.r_[d.cam_xpos[front], d.cam_xmat[front]])
        extra_poses.append(np.column_stack((d.cam_xpos[cameras_extra], d.cam_xmat[cameras_extra])))
        poses.append(np.hstack((d.xpos, d.xquat)).astype("f"))
    np.savez_compressed(
        root / "track.npz",
        poses=poses,
        camera=cameras,
        ghosted=ghost,
        nav=front_poses,
        camera_names=names,
        camera_fovy=model.cam_fovy[cameras_extra],
        camera_poses=extra_poses,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("run", "field", "root"):
        p.add_argument(arg, type=Path)
    a = p.parse_args()
    export(a.run, a.field, a.root)
