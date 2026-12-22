#!/usr/bin/env python3
"""Time the camera renders of a staged Isaac scene under different render settings.

No stack: opens a run's scene manifest (a `stack/scene.json`, with the rig the stack
streams), steps the physics between captures as the run loop does, and times
`capture()` for the cameras asked for. Writes one RGB image and the depth statistics
per camera, so a setting that changes what the depth grid would see shows up.

    ISAAC_PYTHON scripts/transit_render_bench.py OUT --scene RUN/stack/scene.json
        [--render '{"app": {"renderer": "MinimalRendering"}, "settings": {...}}']
        [--cameras nav_front,nav_rear] [--captures 60] [--fps 10]
"""

import argparse
import json
from pathlib import Path
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--render", default="{}")
    parser.add_argument("--cameras", default="")
    parser.add_argument("--captures", type=int, default=60)
    parser.add_argument("--fps", type=float, default=10.0)
    args = parser.parse_args()
    render = json.loads(args.render)
    args.out.mkdir(parents=True, exist_ok=True)
    config = json.loads(args.scene.read_text())
    config["stage"] = str((args.scene.parent / config["stage"]).resolve())
    if args.cameras:
        keep = args.cameras.split(",")
        config["rig"]["cameras"] = [c for c in config["rig"]["cameras"] if c["name"] in keep]
    manifest = args.out / "scene.json"
    manifest.write_text(json.dumps(config))

    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "multi_gpu": False, "fast_shutdown": False,
                         "renderer": "RaytracedLighting", "disable_viewport_updates": True,
                         **(render.get("app") or {})})
    import carb
    import numpy as np

    for key, value in (render.get("settings") or {}).items():
        carb.settings.get_settings().set(key, value)
    from sim_harness.runtime import open_runtime

    with open_runtime(manifest, motors=True) as (runtime, joints, dt):
        for key, value in (render.get("settings") or {}).items():  # a stage open resets some
            carb.settings.get_settings().set(key, value)
        if render.get("fabric_on_capture"):
            runtime.world.fabric_each_step = False
        names = [c.name for c in runtime.rig.cameras]
        steps = max(1, round(1 / (args.fps * dt)))
        times, physics = [], []
        frames = {}
        for k in range(args.captures + 10):
            t0 = time.perf_counter()
            runtime.step(steps)
            t1 = time.perf_counter()
            got = runtime.capture(rt_subframes=1)
            t2 = time.perf_counter()
            frames.update(got)
            if k >= 10:  # after the shaders have compiled
                times.append((t2 - t1, len(got)))
                physics.append((t1 - t0) / steps)
        by_count = {}
        for seconds, count in times:
            by_count.setdefault(count, []).append(seconds * 1000)
        result = dict(render=render, cameras=names, timestep_s=dt,
                      capture_ms={str(k): dict(mean=round(float(np.mean(v)), 1), p50=round(float(np.median(v)), 1),
                                               p90=round(float(np.percentile(v, 90)), 1), n=len(v))
                                  for k, v in by_count.items()},
                      physics_step_ms=round(1000 * float(np.mean(physics)), 3), depth={})
        from PIL import Image

        for name, f in frames.items():
            d = f.depth_m
            ok = np.isfinite(d)
            result["depth"][name] = dict(finite=round(float(ok.mean()), 4),
                                         p05=round(float(np.percentile(d[ok], 5)), 3) if ok.any() else None,
                                         p50=round(float(np.median(d[ok])), 3) if ok.any() else None,
                                         p95=round(float(np.percentile(d[ok], 95)), 3) if ok.any() else None)
            Image.fromarray(f.rgb).save(args.out / f"{name}.png")
            np.save(args.out / f"{name}-depth.npy", d.astype(np.float32))
        (args.out / "bench.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2), flush=True)
    import os
    os._exit(0)  # Kit's shutdown can crash after the results are written


if __name__ == "__main__":
    main()
