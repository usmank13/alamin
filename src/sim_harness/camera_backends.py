"""Sensor adapters for live MuJoCo and Isaac worlds; each imports only its own engine."""
import xml.etree.ElementTree as ET

import numpy as np

from .camera_rig import CameraFrame, PinholeProjection


def add_mujoco_cameras(mjcf_root, rig, parents=None):
    """Attach rig optics to an MJCF tree before compilation. Return the tree."""
    parents = parents or {}
    world = mjcf_root.find("worldbody")
    if world is None:
        world = ET.SubElement(mjcf_root, "worldbody")
    bodies = {b.get("name"): b for b in world.iter("body")}
    used = {c.get("name") for c in world.iter("camera")}
    for c in rig.cameras:
        if c.name in used:
            raise ValueError(f"Duplicate MJCF camera {c.name}")
        mount = world if c.parent is None else bodies[parents.get(c.parent, c.parent)]
        p = PinholeProjection(c)
        fovy = np.degrees(2 * np.arctan(p.height / (2 * p.focal)))
        ET.SubElement(mount, "camera", name=c.name, pos=" ".join(map(str, c.position)),
                      quat=" ".join(map(str, c.graphics_quaternion)), fovy=str(fovy))
    return mjcf_root


def _steps(n):
    if type(n) is not int or n < 0:
        raise ValueError("Step count must be a nonnegative integer")
    return range(n)


class MujocoCameraAdapter:
    def __init__(self, model, data, rig, *, class_ids=None, camera_names=None, double_sided=False):
        import mujoco
        self.mj = mujoco
        self.double_sided = double_sided
        self.model = model
        self.data = data
        self.rig = rig
        self.projections = {s.name: PinholeProjection(s) for s in rig.cameras}
        names = camera_names or {}
        self.ids = {s.name: model.camera(names.get(s.name, s.name)).id for s in rig.cameras}
        self.classes = np.full(model.ngeom, 255, dtype=np.uint16)
        for name, value in (class_ids or {}).items():
            self.classes[model.geom(name).id] = value
        self.renderers = {}
        for p in self.projections.values():
            model.vis.global_.offwidth = max(model.vis.global_.offwidth, p.width)
            model.vis.global_.offheight = max(model.vis.global_.offheight, p.height)

    def step(self, n=1):
        steps = _steps(n)
        if len(steps):
            self.mj.mj_step(self.model, self.data, nstep=len(steps))

    def capture(self):
        # mj_step integrates qpos after its kinematics pass. Refresh the camera
        # transforms for the current state without advancing simulation time.
        self.mj.mj_kinematics(self.model, self.data)
        self.mj.mj_comPos(self.model, self.data)
        self.mj.mj_camlight(self.model, self.data)
        frames = {}
        for c in self.rig.cameras:
            idx = self.ids[c.name]
            p = self.projections[c.name]
            size = (p.height, p.width)
            if size not in self.renderers:
                self.renderers[size] = self.mj.Renderer(self.model, *size, max_geom=max(10000, self.model.ngeom + 32))
            r = self.renderers[size]
            r.update_scene(self.data, camera=idx)
            if self.double_sided:
                # Fitted blades are thin sheets, matching USD's doubleSided meshes.
                r.scene.flags[self.mj.mjtRndFlag.mjRND_CULL_FACE] = 0
            pose = np.eye(4)
            pose[:3, :3] = self.data.cam_xmat[idx].reshape(3, 3) * [1, -1, -1]
            pose[:3, 3] = self.data.cam_xpos[idx]
            frame = CameraFrame(float(self.data.time), c.K, pose)
            if "rgb" in c.modalities:
                frame.rgb = p.sample(r.render())
            if "depth" in c.modalities:
                r.enable_depth_rendering()
                try:
                    frame.depth_m = p.sample(r.render())
                finally:
                    r.disable_depth_rendering()
            if "depth" in c.modalities or "semantic" in c.modalities:
                r.enable_segmentation_rendering()
                try:
                    seg = p.sample(r.render())
                finally:
                    r.disable_segmentation_rendering()
                if frame.depth_m is not None:
                    frame.depth_m[seg[:, :, 0] < 0] = np.nan
            if "semantic" in c.modalities:
                hit = seg[:, :, 1] == int(self.mj.mjtObj.mjOBJ_GEOM)
                frame.semantic_ids = np.zeros(hit.shape, dtype=np.uint16)
                frame.semantic_ids[hit] = self.classes[seg[:, :, 0][hit]]
            frames[c.name] = frame
        return frames

    def close(self):
        for renderer in self.renderers.values():
            renderer.close()
        self.renderers.clear()


def _usd_camera_path(c, parents):
    parent = "" if c.parent is None else (parents or {}).get(c.parent, c.parent).rstrip("/")
    if c.parent is not None and not parent.startswith("/"):
        raise ValueError(f"Expected absolute USD path for camera mount {c.parent}")
    # Hex-encoding admits arbitrary user-facing names as legal USD identifiers.
    return parent + "/AlaminCamera_" + c.name.encode("utf-8").hex()


def add_usd_cameras(stage, rig, parents=None):
    """Author or reuse rig cameras in an OpenUSD stage; no Isaac runtime needed."""
    from pxr import UsdGeom
    if not np.isclose(UsdGeom.GetStageMetersPerUnit(stage), 1):
        raise ValueError("USD camera authoring requires a metre-based stage")
    cameras = {}
    for c in rig.cameras:
        path = _usd_camera_path(c, parents)
        cameras[c.name] = _author_usd_camera(stage, c, path)
    return cameras


def _author_usd_camera(stage, c, path):
    from pxr import Gf, UsdGeom
    parent_path = path.rsplit("/", 1)[0]
    if parent_path and not stage.GetPrimAtPath(parent_path).IsValid():
        raise ValueError(f"Missing USD camera mount {parent_path}")
    prim = stage.GetPrimAtPath(path)
    if prim and (not prim.IsA(UsdGeom.Camera) or prim.GetCustomDataByKey("alaminCameraName") != c.name):
        raise ValueError(f"Camera path already in use: {path}")
    camera = UsdGeom.Camera.Define(stage, path)
    camera.GetPrim().SetCustomDataByKey("alaminCameraName", c.name)
    # Set one local transform, replacing any earlier camera calibration.
    transform = Gf.Matrix4d(1.)
    w, x, y, z = c.graphics_quaternion
    transform.SetRotate(Gf.Quatd(w, Gf.Vec3d(x, y, z)))
    transform.SetTranslateOnly(Gf.Vec3d(*c.position))
    camera.MakeMatrixXform().Set(transform)
    p = PinholeProjection(c)
    aperture = 20.0
    camera.GetHorizontalApertureAttr().Set(aperture)
    camera.GetVerticalApertureAttr().Set(aperture * p.height / p.width)
    camera.GetFocalLengthAttr().Set(aperture * p.focal / p.width)
    camera.GetClippingRangeAttr().Set(Gf.Vec2f(.01, 10000.))
    return camera


class IsaacCameraAdapter:
    """Create rig cameras in an active Isaac Sim World with metre stage units."""
    def __init__(self, world, rig, *, parents=None, class_ids=None):
        import omni.replicator.core as rep
        import omni.usd
        from pxr import UsdGeom

        self.world = world
        self.rig = rig
        self.rep = rep
        self.stage = omni.usd.get_context().get_stage()
        if not np.isclose(UsdGeom.GetStageMetersPerUnit(self.stage), 1):
            raise ValueError("Isaac camera adapter requires a metre-based stage")
        self.class_ids = class_ids or {}
        self.channels = {}
        self.owned_paths = []
        self.products = []
        self.annotations = []
        self.timing = None  # sim_harness.runtime.Timing, when the run loop keeps one
        annotators = {"rgb": "rgb", "depth": "distance_to_image_plane", "semantic": "semantic_segmentation"}
        try:
            for c in rig.cameras:
                path = _usd_camera_path(c, parents)
                exists = bool(self.stage.GetPrimAtPath(path))
                camera = _author_usd_camera(self.stage, c, path)
                if not exists:
                    self.owned_paths.append(path)
                p = PinholeProjection(c)
                product = rep.create.render_product(path, (p.width, p.height))
                self.products.append(product)
                channels = {}
                for mode in c.modalities:
                    a = rep.AnnotatorRegistry.get_annotator(annotators[mode])
                    a.attach(product)
                    self.annotations.append((a, product))
                    channels[mode] = a
                self.channels[c.name] = (camera, p, channels)
        except Exception:
            self.close()
            raise

    def step(self, n=1):
        for _ in _steps(n):
            self.world.step(render=False)

    def capture(self, *, rt_subframes=2):
        from pxr import Usd, UsdGeom
        if hasattr(self.world, "sync"):
            self.world.sync()
        # New render products may return empty buffers while RTX compiles its
        # first frame. Render at the same simulation time until every view is ready.
        packets = {}
        if self.channels:
            for _ in range(8):
                self.rep.orchestrator.step(rt_subframes=rt_subframes, pause_timeline=False, delta_time=0.)
                if self.timing:
                    self.timing.lap('camera_render')
                packets = {name: {mode: a.get_data() for mode, a in channels.items()}
                           for name, (_, _, channels) in self.channels.items()}
                if self.timing:
                    self.timing.lap('camera_readback')
                missing = []
                for name, (_, p, _) in self.channels.items():
                    for mode, packet in packets[name].items():
                        array = packet.get("data") if isinstance(packet, dict) else packet
                        if np.shape(array)[:2] != (p.height, p.width):
                            missing.append((name, mode))
                if not missing:
                    break
            else:
                raise RuntimeError(f"Isaac camera outputs did not become ready: {missing}")
        stamp = float(self.world.current_time)
        cache = UsdGeom.XformCache(Usd.TimeCode.Default())
        frames = {}
        for c in self.rig.cameras:
            camera, p, _ = self.channels[c.name]
            channels = packets[c.name]
            if hasattr(self.world, "camera_pose"):
                pose = self.world.camera_pose(camera)
            else:
                pose = np.asarray(cache.GetLocalToWorldTransform(camera.GetPrim())).T.copy()
            pose[:3, :3] *= [1, -1, -1]
            frame = CameraFrame(stamp, c.K, pose)
            if "rgb" in channels:
                # One copy: a native projection's sample() is itself a copy of the whole RGBA.
                rgba = channels["rgb"]
                frame.rgb = (np.ascontiguousarray(rgba[:, :, :3]) if p.native and rgba.shape[:2] == (p.height, p.width)
                             else p.sample(rgba)[:, :, :3].copy())
            if "depth" in channels:
                frame.depth_m = p.sample(channels["depth"])
                # No return: zero, negative or infinite (NaN stays NaN).
                np.putmask(frame.depth_m, ~(frame.depth_m > 0) | np.isinf(frame.depth_m), np.nan)
            if "semantic" in channels:
                result = channels["semantic"]
                raw = p.sample(result["data"])
                frame.semantic_ids = np.full(raw.shape, 255, dtype=np.uint16)
                for idx, labels in result["info"]["idToLabels"].items():
                    label = labels["class"]
                    value = 0 if label == "BACKGROUND" else self.class_ids.get(label, 255)
                    frame.semantic_ids[raw == int(idx)] = value
            frames[c.name] = frame
        return frames

    def close(self):
        for a, product in reversed(self.annotations):
            a.detach(product)
        for product in reversed(self.products):
            product.destroy()
        for path in reversed(self.owned_paths):
            self.stage.RemovePrim(path)
        self.annotations.clear()
        self.products.clear()
        self.owned_paths.clear()
        self.channels.clear()
