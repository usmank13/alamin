"""Synchronized MuJoCo optical-camera archives for Alamin missions."""

import importlib.util
import json
import subprocess
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image


def load_module(path):
    spec = importlib.util.spec_from_file_location("sensor_palette", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Labels:
    def __init__(self, model, profile, inicio, terrain=None):
        self.ground = None
        self.terrain = terrain
        self.lookup = np.full(model.ngeom, 255, np.uint8)
        self.profile = profile
        if profile == "construction":
            self.source = inicio / "src/site/site_classes.py"
            self.classes = dict(load_module(self.source).SITE_19)
        elif profile == "forest":
            self.source = inicio / "src/const/viz_colors.py"
            rgb = load_module(self.source).SEG_COLORS_RGB
            self.classes = {
                i: (n, rgb[i])
                for i, n in [
                    (0, "background"),
                    (1, "weed_foliage"),
                    (5, "weed_stem"),
                    (4, "ego_vehicle"),
                ]
            }
            self.classes.update(
                {
                    10: ("retained_tree", (38, 115, 55)),
                    11: ("rock", (168, 168, 154)),
                    12: ("leaf_mulch", (172, 113, 61)),
                    13: ("forest_floor", (109, 81, 60)),
                }
            )
        else:
            raise ValueError(profile)
        self.classes[255] = ("unmapped", (255, 0, 160))
        for i in range(model.ngeom):
            name = model.geom(i).name or ""
            if profile == "forest":
                if name.startswith("fuel_") and "_class" in name:
                    value = int(name.rsplit("_class", 1)[1])
                elif name.startswith("fuel_") and name.endswith("_residue"):
                    value = 12
                elif name.startswith("retained_tree"):
                    value = 10
                elif name.startswith("retained_rock"):
                    value = 11
                elif name == "terrain":
                    value = 13
                elif name.startswith("element/") or model.body(
                    model.geom_bodyid[i]
                ).name.startswith("element/"):
                    value = 4
                else:
                    continue
            else:
                if name == "terrain" or name.startswith("padmark"):
                    value = 2
                    if name == "terrain":
                        self.ground = i
                elif name.startswith("loading_excavator"):
                    value = 11
                elif name.startswith("cone_"):
                    value = 13
                elif name.startswith(("barrier_", "fence_")):
                    value = 14
                elif name.startswith(("pipes_", "rebar_", "pallets_")):
                    value = 15
                elif name.startswith("soil"):
                    value = 6
                elif model.body_rootid[model.geom_bodyid[i]] == model.body("truck").id:
                    value = 18
                else:
                    continue
            self.lookup[i] = value

    def mask(self, seg, depth, K, pos, rotation):
        ids = seg[:, :, 0]
        hit = (seg[:, :, 1] == int(mj.mjtObj.mjOBJ_GEOM)) & (ids >= 0)
        result = np.zeros(ids.shape, np.uint8)
        result[hit] = self.lookup[ids[hit]]
        if self.ground is not None:
            y, x = np.where(hit & (ids == self.ground))
            f, cx, cy = K[0, 0], K[0, 2], K[1, 2]
            xyz = (
                np.column_stack(((x - cx) / f, (cy - y) / f, -np.ones(len(x))))
                * depth[y, x, None]
            )
            xy = (xyz @ rotation.T + pos)[:, :2]
            # Registration of the Inicio raster in haul_site.py: 80 by 56 m.
            ij = np.rint((xy + [40, 28]) / 0.2).astype(int)
            h, w = self.terrain.shape
            result[y, x] = self.terrain[
                ij[:, 1].clip(0, h - 1), ij[:, 0].clip(0, w - 1)
            ]
        return result, hit


class SensorArchive:
    def __init__(self, root, model, cameras, width, height, fps, labels):
        self.root = Path(root)
        self.root.mkdir()
        self.model = model
        self.cameras = cameras
        self.labels = labels
        self.palette = np.zeros((256, 3), np.uint8)
        for idx, (_, rgb) in labels.classes.items():
            self.palette[idx] = rgb
        self.last = None
        self.count = 0
        self.streams = {}
        self.K = {}
        self.index = (self.root / "frames.jsonl").open("w")
        for name, c in cameras.items():
            base = self.root / name
            for layer in ("depth", "semantic"):
                (base / layer).mkdir(parents=True)
            f = height / 2 / np.tan(np.deg2rad(model.cam_fovy[c]) / 2)
            self.K[name] = np.array(
                [[f, 0, (width - 1) / 2], [0, f, (height - 1) / 2], [0, 0, 1]]
            )
            self.streams[name] = subprocess.Popen(
                [
                    "ffmpeg",
                    "-loglevel",
                    "error",
                    "-f",
                    "rawvideo",
                    "-pixel_format",
                    "rgb24",
                    "-video_size",
                    f"{width}x{height}",
                    "-framerate",
                    str(fps),
                    "-i",
                    "-",
                    "-c:v",
                    "libx264",
                    "-threads",
                    "1",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(base / "rgb.mp4"),
                ],
                stdin=subprocess.PIPE,
            )
        self.meta = dict(
            profile=labels.profile,
            source=str(labels.source),
            classes=labels.classes,
            width=width,
            height=height,
            fps=fps,
            K={k: v.tolist() for k, v in self.K.items()},
            pose="world_from_MuJoCo_camera; +X right, +Y up, -Z forward",
            depth="optical-axis millimeters, uint16 PNG; 0=no return or beyond 65.535 m",
            semantic="indexed PNG, palette index is class ID",
            complete=False,
        )
        self.metadata()

    def metadata(self):
        (self.root / "manifest.json").write_text(
            json.dumps(dict(self.meta, frames=self.count), indent=2)
        )

    def write(self, d, renderer, options=None, colors=None, depths=None):
        t = float(d.time)
        if self.last == t:
            return
        poses = {}
        for j, (name, c) in enumerate(self.cameras.items()):
            renderer.update_scene(d, camera=c, scene_option=options)
            rgb = colors[j] if colors is not None else renderer.render().copy()
            if depths is None:
                renderer.enable_depth_rendering()
                try:
                    dep = renderer.render().copy()
                finally:
                    renderer.disable_depth_rendering()
            else:
                dep = depths[j]
            renderer.enable_segmentation_rendering()
            try:
                seg = renderer.render().copy()
            finally:
                renderer.disable_segmentation_rendering()
            pos = d.cam_xpos[c]
            rot = d.cam_xmat[c].reshape(3, 3)
            mask, hit = self.labels.mask(seg, dep, self.K[name], pos, rot)
            valid = hit & np.isfinite(dep) & (dep > 0) & (dep <= 65.535)
            mm = np.zeros(dep.shape, np.uint16)
            mm[valid] = np.rint(dep[valid] * 1000).clip(1, 65535).astype(np.uint16)
            filename = f"{self.count:06d}.png"
            base = self.root / name
            Image.fromarray(mm).save(base / "depth" / filename, compress_level=1)
            im = Image.fromarray(mask, mode="P")
            im.putpalette(self.palette.tobytes())
            im.save(base / "semantic" / filename, compress_level=1)
            self.streams[name].stdin.write(rgb.tobytes())
            poses[name] = dict(xyz=pos.tolist(), rotation=rot.tolist())
        self.index.write(json.dumps(dict(frame=self.count, t=t, poses=poses)) + "\n")
        self.count += 1
        self.last = t

    def close(self):
        for p in self.streams.values():
            p.stdin.close()
        codes = [p.wait() for p in self.streams.values()]
        self.index.close()
        if any(codes):
            raise RuntimeError(f"RGB encoders exited with {codes}")
        self.meta["complete"] = True
        self.metadata()
