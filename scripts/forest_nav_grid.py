"""Camera-only adapter for the production OctoNetNav depth grid used by Rhizome."""

from hashlib import sha256
import os
from pathlib import Path
import sys
import time

import numpy as np

REVISION = "6d5beb1e858eeea50277e8c61ccffffe4385882e"
GRID_PARAMS = dict(
    input_w=320,
    input_h=240,
    deproject_scale=2,
    window_m=10.24,
    voxel_xy_m=0.08,
    voxel_z_m=0.04,
    z_range_m=3.2,
    depth_max_m=6.5,
    max_range_m=6.5,
    min_depth_m=0.18,
    decel_mps2=1.5,
    latency_s=0.3,
    stop_margin_m=0.65,
    stop_distance_max_m=2.4,
    min_observations=3,
    min_violation_cells=2,
    max_height_m=2.5,
)
SOURCE_FILES = (
    "variants/nav/edge.py",
    "postprocess/grid/nav_envelope.py",
    "postprocess/grid/nav_elevation.py",
    "postprocess/grid/grid_accumulator.py",
    "postprocess/grid/grid_deproject.py",
)


class ForestNavGrid:
    """Keep one stateful depth grid per vehicle/mission. Distances in metres.

    Coordinates passed to update map camera CV basis and robot basis into odometry.
    MuJoCo camera R_odom_cv = cam_xmat @ diag([1,-1,-1]). A calibrated
    multi-camera batch updates the same grid once per capture, in time order.
    """

    def __init__(
        self, profile, *, device=None, clearance_height_m=0.75, lateral_standoff_m=0.0
    ):
        # A torch install outside the interpreter's own environment (appended, so
        # the environment's packages keep priority), e.g. a venv that has torchvision.
        extra = os.environ.get("FOREST_TORCH_SITE")
        if extra and extra not in sys.path:
            sys.path.append(extra)
        import torch

        root = Path(
            os.environ.get(
                "FOREST_NAV_SOURCE",
                Path.home() / "construction-sim/deps/nav-grid-6d5beb1e",
            )
        ).resolve()
        if not (root / "aigen/models/octonet/variants/nav/edge.py").is_file():
            raise FileNotFoundError(
                f"Install ml-aigen-tools {REVISION} at {root} or set FOREST_NAV_SOURCE"
            )
        sys.path.insert(0, str(root))
        from aigen.models.octonet.variants.nav.edge import OctoNetNavEdgePostProcessor
        import inspect

        if (
            not Path(inspect.getfile(OctoNetNavEdgePostProcessor))
            .resolve()
            .is_relative_to(root)
        ):
            raise ImportError(
                "Loaded nav grid does not belong to configured FOREST_NAV_SOURCE"
            )
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        bounds = np.asarray(profile["footprint_xy_m"], dtype=float)
        self.bounds = bounds
        self._maps = {}
        self.center = np.r_[(bounds[0] + bounds[1]) * 0.5, 0.0]
        half_length, half_width = (bounds[1] - bounds[0]) * 0.5
        self.threshold = float(clearance_height_m)
        rhizome_root = Path(
            os.environ.get("RHIZOME_ROOT", Path.home() / "construction-sim/rhizome")
        )
        sys.path.insert(0, str(rhizome_root / "src"))
        from nav_model.nav_obstacle import zones_from_dimensions

        wheels = profile["wheels"]
        track_width = float(profile["track_width_m"])
        wheel_width = max(w["half_width_m"] for w in wheels) * 2
        zones, half_length = zones_from_dimensions(
            track_width,
            2 * half_width,
            2 * half_length,
            float(np.ptp([w["center_m"][0] for w in wheels])),
            max(w["radius_m"] for w in wheels),
            max_height_m=self.threshold,
            belly_clearance_m=self.threshold,
            belly_half_width_m=(track_width - wheel_width) / 2,
            wheel_width_m=wheel_width,
            wheel_margin_m=0.0,
        )
        standoff = float(lateral_standoff_m)
        if not np.isfinite(standoff) or standoff < 0:
            raise ValueError("Lateral standoff must be finite and nonnegative")
        # Expand only the travel guards; sensor self-exclusion and chassis
        # kinematics must continue to use the real carrier dimensions.
        zones[0][0] -= standoff
        zones[-1][1] += standoff
        self.ground = float(profile["root_ground_height_m"])
        self.post = (
            OctoNetNavEdgePostProcessor(
                **GRID_PARAMS,
                zones=zones,
                body_half_length_m=float(half_length),
                robot_ground_z_m=-self.ground,
                self_exclusion_m=(
                    float(half_length) + 0.015,
                    float(half_width) + 0.015,
                    2.2,
                ),
            )
            .eval()
            .to(self.device)
        )
        self.provenance = dict(
            implementation="OctoNetNavEdgePostProcessor.ingest_ + decide_",
            source_revision=REVISION,
            rhizome_zone_builder_sha256=sha256(
                (rhizome_root / "src/nav_model/nav_obstacle.py").read_bytes()
            ).hexdigest(),
            zones=zones,
            lateral_standoff_m=standoff,
            source_files_sha256={
                n: sha256((root / "aigen/models/octonet" / n).read_bytes()).hexdigest()
                for n in SOURCE_FILES
            },
            backend=self.device,
            parameters=GRID_PARAMS,
            clearance_height_m=self.threshold,
            footprint_xy_m=bounds.tolist(),
            envelope_centre_robot_m=self.center.tolist(),
            sensor_inputs="Rendered metric depth, RGB, camera calibration and simulated chassis odometry. No row or semantic heads.",
            controls="Forward and reverse native swept-envelope decisions; fixed straight swept path unless supplied.",
        )
        self.frames = 0
        self._intr = None

    def update(
        self,
        rgb,
        depth_m,
        K,
        R_cam_odom,
        T_cam_odom,
        R_robot_odom,
        T_robot_odom,
        speed_mps=0.0,
        path_xy=None,
    ):
        import cv2

        start = time.perf_counter()
        torch = self.torch
        rgbs = np.asarray(rgb).reshape(-1, *np.asarray(rgb).shape[-3:])
        depths = np.asarray(depth_m, dtype=np.float32).reshape(
            -1, *np.asarray(depth_m).shape[-2:]
        )
        if depths.shape[1:] != rgbs.shape[1:3] or len(depths) != len(rgbs):
            raise ValueError("Expected aligned depth and RGB from the same capture")
        K = np.asarray(K).reshape(-1, 3, 3)
        if len(K) == 1:
            K = np.repeat(K, len(depths), axis=0)
        if len(K) != len(depths):
            raise ValueError("A camera matrix per view is required")
        hh, ww = depths.shape[1:]
        w, h = GRID_PARAMS["input_w"], GRID_PARAMS["input_h"]
        # Resample every pinhole view onto the widest common focal length;
        # pixels outside a narrower source lens have zero depth (unobserved).
        intr = (
            (w - 1) / 2,
            (h - 1) / 2,
            float(K[:, 0, 0].min() * w / ww),
            float(K[:, 1, 1].min() * h / hh),
        )
        remaps = []
        for k in K:
            key = (k.tobytes(), intr)
            if key not in self._maps:
                yy, xx = np.indices((h, w), dtype=np.float32)
                self._maps[key] = (
                    ((xx - intr[0]) * k[0, 0] / intr[2] + k[0, 2]).astype("float32"),
                    ((yy - intr[1]) * k[1, 1] / intr[3] + k[1, 2]).astype("float32"),
                )
            remaps.append(self._maps[key])
        if intr != self._intr:
            self.post.set_intrinsics_(*intr)
            self._intr = intr
        depths = np.stack(
            [cv2.remap(d, *maps, cv2.INTER_NEAREST) for d, maps in zip(depths, remaps)]
        )
        valid = (
            np.isfinite(depths)
            & (depths >= GRID_PARAMS["min_depth_m"])
            & (depths <= GRID_PARAMS["depth_max_m"])
        )
        depths = np.where(valid, depths / GRID_PARAMS["depth_max_m"], 0.0)
        color = np.stack(
            [cv2.remap(x, *maps, cv2.INTER_LINEAR) for x, maps in zip(rgbs, remaps)]
        )
        rot = np.asarray(R_robot_odom).reshape(3, 3)
        pos = np.asarray(T_robot_odom).reshape(3)
        grid_pos = pos + rot @ self.center
        cr = np.asarray(R_cam_odom).reshape(-1, 3, 3)
        cp = np.asarray(T_cam_odom).reshape(-1, 3)
        if not (len(cr) == len(cp) == len(depths)):
            raise ValueError("A pose per camera is required")

        def tensor(v):
            return torch.as_tensor(
                np.ascontiguousarray(v, dtype=np.float32), device=self.device
            )

        path = (
            np.zeros((8, 2)) if path_xy is None else np.asarray(path_xy).reshape(8, 2)
        )
        with torch.inference_mode():
            r, t = tensor(rot.T), tensor(-rot.T @ grid_pos)
            self.post.ingest_(
                tensor(depths[:, None]),
                tensor(cr),
                tensor(cp),
                r,
                t,
                tensor(color.transpose(0, 3, 1, 2)) / 255.0,
            )
            decision = self.post.decide_(r, t, tensor(path), tensor([speed_mps]))
            stop = decision.stop.tolist()
            near = decision.nearest_xyz.tolist()
            viol = decision.violations.tolist()
            heights = self.post.last_height
            supported = self.post.last_supported
            tall = supported & (heights > self.threshold)
            holes = self.post.last_ground_valid & (
                (self.post.last_ground_z - self.post.last_plane_z) < -0.25
            )
            hazardous = tall | holes
            rel = self.post.cell_xy[:, hazardous.reshape(-1)]
            origin = self.post.accumulator.origin
            cell_xy = rel.T.cpu().numpy() + np.array(origin[:2])
            # Agent-facing preview of detected cells beyond the stop sweep.
            robot_xy = (cell_xy - pos[:2]) @ rot[:2, :2]
            h0, h1 = self.bounds
            pad = GRID_PARAMS["voxel_xy_m"] * 0.5
            within = lambda pts: np.all((pts >= h0 - pad) & (pts <= h1 + pad), axis=1)
            outside = robot_xy[~within(robot_xy)]
            pivot = {}
            for label, sign in (("left", 1), ("right", -1)):
                pivot[label] = False
                for angle in np.deg2rad(np.arange(2, 32, 2)) * sign:
                    c, s = np.cos(angle), np.sin(angle)
                    if np.any(within(outside @ np.array([[c, -s], [s, c]]))):
                        pivot[label] = True
                        break
            nearest_by_sector = {}
            for name, a, b in (
                ("forward", -25, 25),
                ("left", 25, 100),
                ("right", -100, -25),
                ("rear", 100, 260),
            ):
                ang = np.rad2deg(np.arctan2(robot_xy[:, 1], robot_xy[:, 0]))
                if name == "rear":
                    ang = np.mod(ang, 360)
                chosen = robot_xy[(ang >= a) & (ang < b)]
                nearest_by_sector[name] = (
                    round(float(np.linalg.norm(chosen, axis=1).min()), 2)
                    if len(chosen)
                    else None
                )
            for i in range(2):
                if stop[i]:
                    near[i][:2] = (np.asarray(near[i][:2]) + self.center[:2]).tolist()
        self.frames += 1
        directions = cr[:, :, 2] @ rot[:, 0]
        # Opposite view or missing depth must be reported separately from a clear sweep.
        observes = [
            bool(np.any((directions * sign > 0.4) & (valid.mean(axis=(1, 2)) > 0.01)))
            for sign in (1, -1)
        ]
        return dict(
            blocked=bool(stop[0]),
            reverse_blocked=bool(stop[1]),
            forward_observed=observes[0],
            reverse_observed=observes[1],
            warm=self.frames >= 3,
            pivot_left_blocked=pivot["left"],
            pivot_right_blocked=pivot["right"],
            left_observed=bool(
                np.any(
                    ((cr[:, :, 2] @ rot[:, 1]) > 0.4) & (valid.mean(axis=(1, 2)) > 0.01)
                )
            ),
            right_observed=bool(
                np.any(
                    ((cr[:, :, 2] @ rot[:, 1]) < -0.4)
                    & (valid.mean(axis=(1, 2)) > 0.01)
                )
            ),
            clearance_m=float(decision.clearance_m[0]),
            reverse_clearance_m=float(decision.clearance_m[1]),
            violations=int(viol[0]),
            reverse_violations=int(viol[1]),
            nearest_xyz_robot=near[0],
            reverse_nearest_xyz_robot=near[1],
            nearest_tall_cell_by_sector_m=nearest_by_sector,
            supported_cells=int(supported.sum()),
            tall_cells=int(tall.sum()),
            frames=self.frames,
            wall_seconds=round(time.perf_counter() - start, 4),
        )

    def close(self):
        self.post = None
