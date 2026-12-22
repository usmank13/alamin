"""Render before and after vegetation from the same viewpoint using the archived cut state."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw
from forest_treatment import Treatment


def render(run, field):
    model = mj.MjSpec.from_zip(str(run / "scene.mjz")).compile()
    model.vis.global_.offwidth = max(960, model.vis.global_.offwidth)
    model.vis.global_.offheight = max(480, model.vis.global_.offheight)
    data = mj.MjData(model)
    treatment = Treatment(model, data, field)
    trace = np.load(run / "trajectory.npz")
    events = json.loads((run / "treatment_events.json").read_text())
    cleared = [e["id"] for e in events if e["type"] == "cut"]
    camera = mj.MjvCamera()
    camera.lookat[:] = [0, 0, 0.17]
    camera.distance = 9.8
    camera.azimuth = 95
    camera.elevation = -66
    opt = mj.MjvOption()
    opt.geomgroup[3:] = 0
    img = Image.new("RGB", (960, 1020), (20, 32, 26))
    draw = ImageDraw.Draw(img)
    with mj.Renderer(model, 480, 960, max_geom=30000) as renderer:
        for i, (index, ids, title) in enumerate(
            [(0, [], "Before treatment"), (-1, cleared, "After treatment")]
        ):
            data.qpos[:] = trace["qpos"][index]
            treatment.apply_cleared(ids, data)
            mj.mj_forward(model, data)
            renderer.update_scene(data, camera, scene_option=opt)
            y = i * 510
            img.paste(Image.fromarray(renderer.render()), (0, y + 30))
            draw.text((10, y + 8), title, fill="white")
    img.save(run / "before-after.jpg", quality=94)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("field", type=Path)
    args = p.parse_args()
    render(args.run, args.field)
