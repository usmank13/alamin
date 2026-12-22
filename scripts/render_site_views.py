#!/usr/bin/env python3
"""Render what the Gen 3's front nav camera would show from given poses on a site or
quarry stage (scripts/build_site_yard.py), with the stack's renderer settings. No stack,
no robot motion: a world-mounted copy of the camera (the stack's nav_front: 640 x 480,
fx 433.3, 0.48 m ahead of the chassis centre, 0.86 m up, tilted as mounted) at each pose.

    ISAAC_PYTHON scripts/render_site_views.py STAGE_DIR OUT --view NAME:X,Y,YAW_DEG ...

Poses are in the yard frame (the suite's own; yard.json `frame` says how the stage is
placed); YAW_DEG is the rover's heading. Writes OUT/NAME.png per view.
"""

import argparse
import json
import math
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

RENDER = {"app": {"renderer": "MinimalRendering", "minimal_shading_mode": 2},
          "settings": {"/rtx/sceneDb/ambientLightIntensity": 0.35}}
CHASSIS_Z = 0.872  # the chassis centre at rest on level ground (articulation.jsonl)
NAV_FRONT = dict(width=640, height=480, fx=433.3333333333333, fy=433.3333333333333, cx=319.5, cy=239.5,
                 position=[0.475909, 0.0, -0.008373],
                 quaternion_wxyz=[0.3877018935933929, -0.5913435902283015, 0.5913435902283015, -0.38770189359339297])


def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return [w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2]


def camera(name, x, y, yaw):
    """The nav_front camera of a rover standing at stage (x, y) heading `yaw`, in the world."""
    px, py, pz = NAV_FRONT["position"]
    c, s = math.cos(yaw), math.sin(yaw)
    turn = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
    return dict(name=name, parent=None, modalities=["rgb"],
                position=[x + c * px - s * py, y + s * px + c * py, CHASSIS_Z + pz],
                quaternion_wxyz=qmul(turn, NAV_FRONT["quaternion_wxyz"]),
                **{k: NAV_FRONT[k] for k in ("width", "height", "fx", "fy", "cx", "cy")})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage_dir", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--view", action="append", required=True, help="NAME:X,Y,YAW_DEG in the yard frame")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sx, sy, a = json.loads((args.stage_dir / "yard.json").read_text())["frame"]["spawn_yard"]
    cams = []
    for view in args.view:
        name, pose = view.split(":")
        x, y, yaw = (float(v) for v in pose.split(","))
        c, s = math.cos(-a), math.sin(-a)
        cams.append(camera(name, c * (x - sx) - s * (y - sy), s * (x - sx) + c * (y - sy), math.radians(yaw) - a))
    config = json.loads((args.stage_dir / "isaac.json").read_text())
    config["rig"]["cameras"] = cams
    manifest = args.out / "scene.json"
    manifest.write_text(json.dumps(config))

    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "multi_gpu": False, "fast_shutdown": False,
                         "disable_viewport_updates": True, **RENDER["app"]})
    import carb

    from sim_harness.runtime import open_runtime

    with open_runtime(manifest, motors=True) as (runtime, joints, dt):
        for key, value in RENDER["settings"].items():
            carb.settings.get_settings().set(key, value)
        frames = {}
        for _ in range(12):  # past the shaders' first frames
            runtime.step(10)
            frames.update(runtime.capture(rt_subframes=2))
        from PIL import Image

        for name, f in frames.items():
            Image.fromarray(f.rgb).save(args.out / f"{name}.png")
            print(args.out / f"{name}.png", flush=True)
    import os
    os._exit(0)  # Kit's shutdown can crash after the images are written


if __name__ == "__main__":
    main()
