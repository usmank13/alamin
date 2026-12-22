"""Write semantic and optical-axis depth PNGs from the currently framed free camera."""

import json
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image


class ExteriorMaps:
    def __init__(self, root, model, labels, width, height, fps):
        self.root = Path(root)
        self.root.mkdir()
        for layer in ("semantic", "depth"):
            (self.root / layer).mkdir()
        # Multisample color resolves can mix neighboring numeric geometry IDs.
        samples = model.vis.quality.offsamples
        try:
            model.vis.quality.offsamples = 0
            self.renderer = mj.Renderer(model, height, width, max_geom=30000)
        finally:
            model.vis.quality.offsamples = samples
        self.labels = labels
        self.palette = np.zeros((256, 3), np.uint8)
        for i, (_, rgb) in labels.classes.items():
            self.palette[i] = rgb
        self.frames = (self.root / "frames.jsonl").open("w")
        self.count = 0
        self.meta = dict(
            width=width,
            height=height,
            fps=fps,
            classes=labels.classes,
            depth="uint16 PNG; optical-axis millimeters; 0 = no return or beyond 65.535 m",
            semantic="indexed PNG; pixel value is the class ID",
            pose="world_from_camera rotation; +X right, +Y up, -Z forward",
        )
        self.metadata(False)

    def metadata(self, complete):
        (self.root / "manifest.json").write_text(
            json.dumps(dict(self.meta, frames=self.count, complete=complete), indent=2)
        )

    def write(self, data, cam, time_s, options=None):
        renderer = self.renderer
        renderer.update_scene(data, cam, scene_option=options)
        gl = mj.mjv_averageCamera(*renderer.scene.camera)
        h, w = self.meta["height"], self.meta["width"]
        assert (
            not gl.orthographic
            and abs(gl.frustum_center) < 1e-6
            and abs(gl.frustum_top + gl.frustum_bottom) < 1e-6
        )
        f = h * gl.frustum_near / (gl.frustum_top - gl.frustum_bottom)
        k = np.array([[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1.0]])
        right = np.cross(gl.forward, gl.up)
        rot = np.column_stack((right / np.linalg.norm(right), gl.up, -gl.forward))
        renderer.enable_depth_rendering()
        try:
            depth = renderer.render().copy()
        finally:
            renderer.disable_depth_rendering()
        renderer.enable_segmentation_rendering()
        try:
            seg = renderer.render()
        finally:
            renderer.disable_segmentation_rendering()
        mask, hit = self.labels.mask(seg, depth, k, gl.pos, rot)
        valid = hit & np.isfinite(depth) & (depth > 0) & (depth <= 65.535)
        mm = np.zeros((h, w), np.uint16)
        mm[valid] = np.clip(np.rint(depth[valid] * 1000), 1, 65535).astype(np.uint16)
        name = f"{self.count:06d}.png"
        Image.fromarray(mm).save(self.root / "depth" / name, compress_level=2)
        im = Image.fromarray(mask, mode="P")
        im.putpalette(self.palette.tobytes())
        im.save(self.root / "semantic" / name, compress_level=2)
        self.frames.write(
            json.dumps(
                dict(
                    frame=self.count,
                    t=float(time_s),
                    K=k.tolist(),
                    xyz=gl.pos.tolist(),
                    rotation=rot.tolist(),
                )
            )
            + "\n"
        )
        self.count += 1

    def close(self):
        self.renderer.close()
        self.frames.close()
        self.metadata(True)
