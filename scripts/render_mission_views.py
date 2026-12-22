"""Re-render a recorded mission's onboard or exterior RGB-D cameras in SITE_19."""

import argparse
import json
from pathlib import Path
import mujoco as mj
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from scene_pipeline.sensor_archive import Labels, SensorArchive, load_module

W, H = 640, 480
FOREST_TO_SITE = {0: 0, 1: 9, 5: 9, 4: 18, 10: 9, 11: 16, 12: 16, 13: 2, 255: 255}


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def render(args):
    run = args.run
    forest = args.kind == "forest"
    ext = args.exterior
    poses = rows((args.exterior_maps if ext else run / "sensors") / "frames.jsonl")
    if forest:
        from forest_treatment import Treatment

        m = mj.MjSpec.from_zip(str(run / "scene.mjz")).compile()
        d = mj.MjData(m)
        treatment = Treatment(m, d, args.field)
        cuts = [
            (e["t"], e["id"])
            for e in json.loads((run / "treatment_events.json").read_text())
            if e["type"] == "cut"
        ]
        track = np.load(run / "trajectory.npz")
        tt = track["t"]
        q = track["qpos"]
        native = Labels(m, "forest", args.inicio)
        robot_geoms = m.body_rootid[m.geom_bodyid] == m.body("element/chassis").id
        if ext:
            from export_forest_hero import follow_camera

            trees = {
                b: m.body_pos[b, :2]
                for b in range(m.nbody)
                if m.body(b).name.startswith("retained_tree_")
            }
            _, hide = follow_camera(rows(run / "motion.jsonl"), trees, tt)
            m.geom_group[np.isin(m.geom_bodyid, json.loads(hide[0]))] = 3
    else:
        m = mj.MjModel.from_xml_path(str(args.field / "truck.xml"))
        d = mj.MjData(m)
        track = np.load(args.body_poses)
        tt = track["t"]
        states = track["xyz_quat_wxyz"]
        native = Labels(
            m, "construction", args.inicio, np.load(args.field / "terrain.npz")["cls"]
        )
        local_rot = Rotation.from_quat(m.geom_quat[:, [1, 2, 3, 0]]).as_matrix()
    mj.mj_forward(m, d)
    folder = args.output
    opt = mj.MjvOption()
    opt.geomgroup[3:] = 0
    m.vis.global_.offwidth = max(W, m.vis.global_.offwidth)
    m.vis.global_.offheight = max(H, m.vis.global_.offheight)
    m.vis.quality.offsamples = 0
    if ext:
        cam = {"exterior": 0}
        old = json.loads((args.exterior_maps / "manifest.json").read_text())
        m.cam_fovy[0] = np.rad2deg(
            2 * np.arctan(old["height"] / (2 * poses[0]["K"][1][1]))
        )
        fps = old["fps"]
    else:
        cam = {
            name: m.camera(("element/" if forest else "") + name).id
            for name in poses[0]["poses"]
        }
        fps = json.loads((run / "sensors/manifest.json").read_text())["fps"]
    archive = SensorArchive(folder, m, cam, W, H, fps, native)
    with mj.Renderer(m, H, W, max_geom=30000) as renderer:
        for i, row in enumerate(poses):
            t = row["t"]
            if forest:
                a = min(max(np.searchsorted(tt, t, side="right") - 1, 0), len(tt) - 2)
                d.qpos[:] = q[a]
                v = np.zeros(m.nv)
                mj.mj_differentiatePos(m, v, tt[a + 1] - tt[a], q[a], q[a + 1])
                mj.mj_integratePos(m, d.qpos, v, t - tt[a])
                treatment.apply_cleared(
                    [name for stamp, name in cuts if stamp <= t + 1e-7], d
                )
                mj.mj_forward(m, d)
                if not ext:
                    name = next(iter(cam))
                    c = cam[name]
                    p = row["poses"][name]
                    delta = np.array(p["rotation"]) @ d.cam_xmat[c].reshape(3, 3).T
                    d.geom_xpos[robot_geoms] = (
                        d.geom_xpos[robot_geoms] - d.cam_xpos[c]
                    ) @ delta.T + p["xyz"]
                    d.geom_xmat[robot_geoms] = (
                        delta @ d.geom_xmat[robot_geoms].reshape(-1, 3, 3)
                    ).reshape(-1, 9)
            else:
                if abs(tt[i] - t) > 1e-7:
                    raise ValueError("Track time mismatch")
                state = states[i]
                r = Rotation.from_quat(state[:, [4, 5, 6, 3]]).as_matrix()
                d.xpos[:] = state[:, :3]
                d.xmat[:] = r.reshape(-1, 9)
                d.xquat[:] = state[:, 3:]
                gr = r[m.geom_bodyid]
                d.geom_xpos[:] = state[m.geom_bodyid, :3] + np.einsum(
                    "nij,nj->ni", gr, m.geom_pos
                )
                d.geom_xmat[:] = (gr @ local_rot).reshape(-1, 9)
            for name, c in cam.items():
                p = row if ext else row["poses"][name]
                d.cam_xpos[c] = p["xyz"]
                d.cam_xmat[c] = np.ravel(p["rotation"])
            d.time = t
            archive.write(d, renderer, opt)
    archive.close()
    if forest:
        # Preserve the fine masks while making common SITE_19 IDs the primary maps.
        site = load_module(args.inicio / "src/site/site_classes.py").SITE_19
        pal = np.zeros((256, 3), np.uint8)
        for idx, (_, color) in site.items():
            pal[idx] = color
        pal[255] = [255, 0, 160]
        lut = np.full(256, 255, np.uint8)
        for a, b in FOREST_TO_SITE.items():
            lut[a] = b
        for name in cam:
            source = folder / name / "semantic"
            detail = folder / name / "semantic-forest"
            source.rename(detail)
            source.mkdir()
            for path in sorted(detail.glob("*.png")):
                with Image.open(path) as im:
                    out = Image.fromarray(lut[np.asarray(im)], mode="P")
                out.putpalette(pal.tobytes())
                out.save(source / path.name, compress_level=1)
        archive.meta.update(
            forest_detail_classes=native.classes,
            forest_to_site=FOREST_TO_SITE,
            classes={**site, 255: ("unmapped", (255, 0, 160))},
            profile="construction",
            source=str(args.inicio / "src/site/site_classes.py"),
        )
        archive.metadata()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=["forest", "truck"])
    for key in ["run", "field", "output", "inicio"]:
        p.add_argument(key, type=Path)
    p.add_argument("--exterior", action="store_true")
    p.add_argument("--exterior-maps", type=Path)
    p.add_argument("--body-poses", type=Path)
    render(p.parse_args())
