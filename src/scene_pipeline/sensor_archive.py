"""Synchronized optical-camera archives and the legacy MuJoCo capture adapter."""

import importlib.util
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

from sim_harness.camera_rig import CameraFrame, CameraRig, CameraSpec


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
        import mujoco as mj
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


def _folder(name):
    # Preserve recognizable camera folders while allowing arbitrary logical names.
    if name not in (".", "..", "manifest.json", "frames.jsonl") and all(
        c.isascii() and (c.isalnum() or c in "._-") for c in name
    ):
        return name
    return "~" + name.encode("utf-8").hex()


class RigArchive:
    """Write synchronized, calibrated CameraFrames from either simulator."""
    def __init__(self, root, rig, fps, *, classes=None, profile="custom", source=""):
        if not rig.cameras or not np.isfinite(fps) or fps <= 0:
            raise ValueError("An archive requires a nonempty rig and positive fps")
        self.rig = rig
        self.root = Path(root)
        if classes is None:
            # A deterministic grayscale palette for untaxonomized class IDs.
            classes = {i: (str(i), (i, i, i)) for i in range(256)}
        self.palette = np.zeros((256, 3), np.uint8)
        for idx, (_, rgb) in classes.items():
            if not 0 <= idx <= 255:
                raise ValueError("Indexed PNG semantic classes must be in [0, 255]")
            self.palette[idx] = rgb
        self.last = None
        self.count = 0
        self.streams = {}
        self.failed = False
        self.K = {c.name: c.K for c in rig.cameras}
        cameras = {c.name: dict(folder=_folder(c.name), width=c.width, height=c.height,
                                modalities=list(c.modalities)) for c in rig.cameras}
        self.meta = dict(profile=profile, source=str(source), classes=classes, fps=fps,
                         K={k: v.tolist() for k, v in self.K.items()}, cameras=cameras,
                         pose="world_from_graphics_camera; +X right, +Y up, -Z forward",
                         depth="optical-axis millimeters, uint16 PNG; 0=no return or beyond 65.535 m",
                         semantic="indexed PNG, palette index is class ID", complete=False)
        sizes = {(c.width, c.height) for c in rig.cameras}
        if len(sizes) == 1:
            self.meta["width"], self.meta["height"] = sizes.pop()
        self.root.mkdir()
        self.index = (self.root / "frames.jsonl").open("w")
        try:
            for c in rig.cameras:
                base = self.root / cameras[c.name]["folder"]
                base.mkdir()
                for layer in c.modalities:
                    if layer != "rgb":
                        (base / layer).mkdir()
                        continue
                    # yuv420p requires even dimensions; keep calibrated odd sizes intact.
                    pixel_format = "yuv444p" if c.width % 2 or c.height % 2 else "yuv420p"
                    self.streams[c.name] = subprocess.Popen([
                        "ffmpeg", "-loglevel", "error", "-f", "rawvideo", "-pixel_format",
                        "rgb24", "-video_size", f"{c.width}x{c.height}", "-framerate",
                        str(fps), "-i", "-", "-c:v", "libx264", "-threads", "1",
                        "-pix_fmt", pixel_format, "-movflags", "+faststart", str(base / "rgb.mp4"),
                    ], stdin=subprocess.PIPE)
            self.metadata()
        except BaseException:
            self.failed = True
            self.close()
            raise

    def metadata(self):
        (self.root / "manifest.json").write_text(json.dumps(dict(self.meta, frames=self.count), indent=2))

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.failed |= exc_type is not None
        self.close()

    def write_frames(self, frames):
        if self.failed or self.index.closed:
            raise RuntimeError("Archive writer is closed or failed")
        if set(frames) != set(self.K):
            raise ValueError("Capture names must match the archive rig")
        t = float(next(iter(frames.values())).time_s)
        if not np.isfinite(t) or (self.last is not None and t < self.last):
            raise ValueError("Camera timestamps must be finite and monotonic")
        for c in self.rig.cameras:
            frame = frames[c.name]
            if frame.time_s != t or not np.allclose(frame.K, c.K):
                raise ValueError(f"Mismatched calibration or time for {c.name}")
            if frame.world_from_optical.shape != (4, 4) or not np.isfinite(frame.world_from_optical).all():
                raise ValueError(f"Invalid optical frame for {c.name}")
            hw = (c.height, c.width)
            if "rgb" in c.modalities and (frame.rgb is None or frame.rgb.shape != (*hw, 3)
                                          or frame.rgb.dtype != np.uint8):
                raise ValueError(f"Expected uint8 RGB for {c.name}")
            if "depth" in c.modalities and (frame.depth_m is None or frame.depth_m.shape != hw):
                raise ValueError(f"Expected optical-axis depth for {c.name}")
            if "semantic" in c.modalities:
                mask = frame.semantic_ids
                if (mask is None or mask.shape != hw or mask.dtype.kind not in "iu"
                        or mask.min() < 0 or mask.max() > 255):
                    raise ValueError(f"Expected indexed semantic mask for {c.name}")
        if self.last == t:
            return
        poses = {}
        filename = f"{self.count:06d}.png"
        try:
            for c in self.rig.cameras:
                frame = frames[c.name]
                base = self.root / self.meta["cameras"][c.name]["folder"]
                if "rgb" in c.modalities:
                    self.streams[c.name].stdin.write(frame.rgb.tobytes())
                if "depth" in c.modalities:
                    depth = frame.depth_m
                    valid = np.isfinite(depth) & (depth > 0) & (depth <= 65.535)
                    mm = np.zeros(depth.shape, np.uint16)
                    mm[valid] = np.rint(depth[valid] * 1000).clip(1, 65535).astype(np.uint16)
                    Image.fromarray(mm).save(base / "depth" / filename, compress_level=1)
                if "semantic" in c.modalities:
                    im = Image.fromarray(frame.semantic_ids.astype(np.uint8))
                    im.putpalette(self.palette.tobytes())
                    im.save(base / "semantic" / filename, compress_level=1)
                pose = frame.world_from_optical
                poses[c.name] = dict(xyz=pose[:3, 3].tolist(),
                                     rotation=(pose[:3, :3] * [1, -1, -1]).tolist())
            self.index.write(json.dumps(dict(frame=self.count, t=t, poses=poses)) + "\n")
        except BaseException:
            self.failed = True
            raise
        self.last = t
        self.count += 1

    def close(self):
        if self.index.closed:
            return
        for proc in self.streams.values():
            try:
                proc.stdin.close()
            except BrokenPipeError:
                self.failed = True
        codes = [proc.wait() for proc in self.streams.values()]
        self.index.close()
        self.meta["complete"] = not self.failed and not any(codes)
        self.metadata()
        if any(codes):
            raise RuntimeError(f"RGB encoders exited with {codes}")


class SensorArchive(RigArchive):
    """Compatibility adapter for existing MuJoCo recording entry points."""
    def __init__(self, root, model, cameras, width, height, fps, labels):
        rig = []
        for name, camera in cameras.items():
            f = height / 2 / np.tan(np.deg2rad(model.cam_fovy[camera]) / 2)
            rig.append(CameraSpec(name, width, height, f, f, (width - 1) / 2, (height - 1) / 2,
                                  modalities=("rgb", "depth", "semantic")))
        super().__init__(root, CameraRig(rig), fps, classes=labels.classes,
                         profile=labels.profile, source=labels.source)
        self.meta["pose"] = "world_from_MuJoCo_camera; +X right, +Y up, -Z forward"
        self.metadata()
        self.model = model
        self.cameras = cameras
        self.labels = labels
    def write(self, d, renderer, options=None, colors=None, depths=None):
        t = float(d.time)
        if self.last == t:
            return
        frames = {}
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
            pose = np.eye(4)
            pose[:3, :3] = rot * [1, -1, -1]
            pose[:3, 3] = pos
            frames[name] = CameraFrame(t, self.K[name], pose, rgb, np.where(hit, dep, np.nan), mask)
        self.write_frames(frames)


def read_camera_frame(root, name, index):
    """Read one named camera and restore optical pose and metric depth."""
    root = Path(root)
    meta = json.loads((root / "manifest.json").read_text())
    if name not in meta["K"]:
        raise KeyError(name)
    if type(index) is not int or not 0 <= index < meta["frames"]:
        raise IndexError(index)
    if "cameras" in meta:
        camera = meta["cameras"][name]
    else:
        camera = dict(width=meta["width"], height=meta["height"],
                      modalities=("rgb", "depth", "semantic"))
    path = root / _folder(name)
    with (root / "frames.jsonl").open() as stream:
        row = next(json.loads(line) for i, line in enumerate(stream) if i == index)
    pose = np.eye(4)
    pose[:3, :3] = np.asarray(row["poses"][name]["rotation"]) * [1, -1, -1]
    pose[:3, 3] = row["poses"][name]["xyz"]
    frame = CameraFrame(row["t"], np.asarray(meta["K"][name]), pose)
    filename = f"{index:06d}.png"
    if "rgb" in camera["modalities"]:
        result = subprocess.check_output([
            "ffmpeg", "-loglevel", "error", "-i", str(path / "rgb.mp4"),
            "-vf", f"select=eq(n\\,{index})", "-frames:v", "1", "-f", "rawvideo",
            "-pix_fmt", "rgb24", "-threads", "1", "-",
        ])
        frame.rgb = np.frombuffer(result, np.uint8).reshape(camera["height"], camera["width"], 3).copy()
    if "depth" in camera["modalities"]:
        with Image.open(path / "depth" / filename) as image:
            frame.depth_m = np.asarray(image).astype(np.float32) / 1000.
        frame.depth_m[frame.depth_m == 0] = np.nan
    if "semantic" in camera["modalities"]:
        with Image.open(path / "semantic" / filename) as image:
            frame.semantic_ids = np.asarray(image).copy()
    return frame
