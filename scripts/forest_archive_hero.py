"""Build the established HUD using recorded sensor RGB and an independent clean chase view."""

import argparse
import bisect
import json
import math
import subprocess
from pathlib import Path
import mujoco as mj
import numpy as np
from PIL import Image
from export_forest_hero import follow_camera
from forest_hero import main as compose, readlines
from forest_film_panel import TILES
from forest_treatment import Treatment
from scene_pipeline.sensor_archive import Labels
from scene_pipeline.exterior_maps import ExteriorMaps


def assemble(run, work, maps_only=False):
    work.mkdir(parents=True, exist_ok=True)
    frames = work / "frames"
    frames.mkdir(exist_ok=True)
    trace = np.load(run / "trajectory.npz")
    times = trace["t"]
    m = mj.MjSpec.from_zip(str(run / "scene.mjz")).compile()
    d = mj.MjData(m)
    field = Path(json.loads((run / "mission_config.json").read_text())["field"])
    fuel = Treatment(m, d, field)
    events = [
        (e["t"], e["id"])
        for e in json.loads((run / "treatment_events.json").read_text())
        if e["type"] == "cut"
    ]
    trees = {
        b: m.body_pos[b, :2]
        for b in range(m.nbody)
        if m.body(b).name.startswith("retained_tree_")
    }
    cameras, hidden = follow_camera(readlines(run / "motion.jsonl"), trees, times)
    opt = mj.MjvOption()
    opt.geomgroup[3:] = 0
    m.geom_group[np.isin(m.geom_bodyid, json.loads(hidden[0]))] = 3
    # Exterior visibility is independent from all five physical-camera recordings.
    w, h = 960, 760
    m.vis.global_.offwidth = max(w, m.vis.global_.offwidth)
    m.vis.global_.offheight = max(h, m.vis.global_.offheight)
    path = run / "exterior-maps"
    manifest = path / "manifest.json"
    maps = None
    if manifest.exists():
        metadata = json.loads(manifest.read_text())
        stamps = [row["t"] for row in readlines(path / "frames.jsonl")]
        if not metadata["complete"] or not np.array_equal(stamps, times):
            raise ValueError(f"Incomplete or mismatched exterior maps in {path}")
        if maps_only:
            return
    else:
        maps = ExteriorMaps(
            path,
            m,
            Labels(m, "forest", Path.home() / "construction-sim/inicio-site"),
            w,
            h,
            10,
        )
    writer = (
        None
        if maps_only
        else subprocess.Popen(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{w}x{h}",
                "-r",
                "10",
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-threads",
                "2",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(run / "exterior.mp4"),
            ],
            stdin=subprocess.PIPE,
        )
    )
    with mj.Renderer(m, h, w, max_geom=30000) as render:
        cam = mj.MjvCamera()
        cam.azimuth = 75
        cam.elevation = -36
        cam.distance = 8.6
        for i, (t, pose) in enumerate(zip(times, trace["qpos"])):
            d.qpos[:] = pose
            fuel.apply_cleared(
                [ident for stamp, ident in events if stamp <= t + 1e-7], d
            )
            mj.mj_forward(m, d)
            cam.lookat[:] = cameras[i, :3] + cam.distance * cameras[i, 3:6]
            render.update_scene(d, cam, scene_option=opt)
            if maps is not None:
                maps.write(d, cam, t, opt)
            if maps_only:
                continue
            rgb = render.render()
            writer.stdin.write(rgb.tobytes())
            Image.fromarray(rgb).resize((1360, 1080), Image.Resampling.LANCZOS).save(
                frames / f"{i:06d}.jpg", quality=89
            )
    if maps is not None:
        maps.close()
    if maps_only:
        return
    writer.stdin.close()
    if writer.wait():
        raise RuntimeError("Exterior encoder failed")
    sensors = run / "sensors"
    stamps = np.array([r["t"] for r in readlines(sensors / "frames.jsonl")])
    for camera in TILES:
        folder = work / ("nav" if camera == "nav_front" else camera)
        folder.mkdir(exist_ok=True)
        source = work / ("raw_" + camera)
        source.mkdir(exist_ok=True)
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-threads",
                "1",
                "-i",
                str(sensors / camera / "rgb.mp4"),
                "-q:v",
                "2",
                "-threads",
                "1",
                "-start_number",
                "0",
                str(source / "%06d.jpg"),
            ],
            check=True,
        )
        for i, t in enumerate(times):
            sample = max(0, bisect.bisect_right(stamps, t + 1e-7) - 1)
            p = folder / f"{i:06d}.jpg"
            if not p.exists():
                p.hardlink_to(source / f"{sample:06d}.jpg")
    compose(run, run / "masticator-hero.mp4", frames)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("--maps-only", action="store_true")
    a = p.parse_args()
    assemble(a.run.resolve(), a.work.resolve(), a.maps_only)
