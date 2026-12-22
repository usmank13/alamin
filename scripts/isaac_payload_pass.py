"""Reference controller for Gen 3 geometry and perception experiments.
Uses scripted drive, tracking and arm targets. Run native nodes to evaluate autonomy.
Usage: isaacsim/python.sh isaac_payload_pass.py RUNTIME.json FIELD_DIRECTORY OUTPUT_DIRECTORY
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial.transform import Rotation

from scene_pipeline.isaac_cut_evaluator import CutEvaluator


def observe(frame, optical_world, labels_image):
    """Estimate plant bases from the lowest visible classified points in each component."""
    hits = []
    for category, labels in [("crop", (2, 6)), ("weed", (1, 5))]:
        blobs, _ = ndimage.label(np.isin(labels_image, labels))
        for i, region in enumerate(ndimage.find_objects(blobs), 1):
            if region is None:
                continue
            v, u = np.where(blobs[region] == i)
            if len(v) < 3:
                continue
            v += region[0].start
            u += region[1].start
            z = frame.depth_m[v, u]
            ok = np.isfinite(z) & (z > 0.1) & (z < 1.0)
            if not ok.any():
                continue
            u, v, z = u[ok], v[ok], z[ok]
            points = np.column_stack(
                (
                    (u - frame.K[0, 2]) * z / frame.K[0, 0],
                    (v - frame.K[1, 2]) * z / frame.K[1, 1],
                    z,
                )
            )
            world = points @ optical_world[:3, :3].T + optical_world[:3, 3]
            low = world[world[:, 2] <= np.percentile(world[:, 2], 10) + 0.003]
            hits.append((category, np.median(low, axis=0)))
    return hits


def add_tracks(tracks, observations):
    for cat, p in observations:
        if cat not in tracks:
            tracks[cat] = []
        for i, q in enumerate(tracks[cat]):
            if np.linalg.norm(p[:2] - q[:2]) < 0.055:
                if p[2] < q[2]:
                    tracks[cat][i] = p
                break
        else:
            tracks[cat].append(p)


def setpoints(arms, tracks, xyz, rotation):
    crops = tracks.get("crop", [])
    result = []
    lanes = np.array([arm["position_chassis_m"][1] for arm in arms])
    for arm in arms:
        lane = arm["position_chassis_m"][1]
        R = rotation * Rotation.from_quat(
            arm["quaternion_chassis_wxyz"], scalar_first=True
        )
        origin = xyz + rotation.apply(arm["position_chassis_m"])
        edge = np.mean(arm["blade_edge_pitch_frame_m"], axis=0)
        candidates = []
        for p in tracks.get("weed", []):
            # Keep the entire 10 cm blade in its own lateral lane throughout the strike.
            lateral = rotation.inv().apply(p - xyz)[1]
            if any(
                (lateral - (lane + other) / 2) * np.sign(lane - other) < 0.055
                for other in lanes
                if other != lane
            ):
                continue
            if any(np.linalg.norm(q[:2] - p[:2]) < 0.12 for q in crops):
                continue
            # Use observed height with a small floor clearance in the current chassis frame.
            x, y, z = R.inv().apply(p - origin)
            down = -z - 0.026
            pitch = (
                np.arcsin(np.clip(down / np.hypot(edge[0], edge[2]), -0.98, 0.98))
                + np.arctan2(edge[2], edge[0])
                - 0.024
            )
            reach = edge[0] * np.cos(pitch) + edge[2] * np.sin(pitch)
            yaw = -np.arcsin(np.clip(y / reach, -1, 1))
            ahead = reach * np.cos(yaw) - x
            if abs(yaw) < 0.58 and -0.035 < ahead < 0.13 and 0.3 < pitch < 1.05:
                candidates.append((abs(ahead), yaw, pitch))
        result.extend(min(candidates)[1:] if candidates else (0.0, 0.0))
    return result


class LearnedMasks:
    """Run the Rhizome soybean-conditioned segmentation core on RGB and depth."""

    def __init__(self, package):
        import torch
        import yaml

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = torch.jit.load(
            str(package / "core.ts"), map_location=self.device
        ).eval()
        config = yaml.safe_load((package / "config.yml").read_text())
        species = config["inference"]["crop_species"]
        self.condition = torch.zeros((1, len(species)), device=self.device)
        self.condition[0, species.index("soybean")] = 1.0
        self.left = config["preprocess"]["left_crop_px"]
        self.depth_scale = 10000 / config["preprocess"]["depth_norm"]
        self.package = package
        self.posts = {}
        self.capture_times = {}
        self.thresholds = config["postprocess"]["class_thresholds"]

    def outputs(self, frame):
        import cv2

        rgb = cv2.resize(frame.rgb, (848, 480), interpolation=cv2.INTER_LINEAR)[
            :, self.left :
        ]
        depth = cv2.resize(frame.depth_m, (848, 480), interpolation=cv2.INTER_NEAREST)[
            :, self.left :
        ]
        t = self.torch
        with t.inference_mode():
            x = (
                t.from_numpy(np.ascontiguousarray(rgb))
                .to(self.device, t.float32)
                .permute(2, 0, 1)[None]
                / 255.0
            )
            z = (
                t.from_numpy(np.nan_to_num(depth, posinf=0.0, neginf=0.0)).to(
                    self.device, t.float32
                )[None, None]
                * self.depth_scale
            )
            return self.model(x, z, self.condition)

    def predict(self, frame):
        import cv2

        t = self.torch
        with t.inference_mode():
            logits = self.outputs(frame)[3]
            labels = logits.argmax(1)[0].to(t.uint8).cpu().numpy()
        full = np.zeros((480, 848), np.uint8)
        full[:, self.left :] = cv2.resize(
            labels, (848 - self.left, 480), interpolation=cv2.INTER_NEAREST
        )
        return cv2.resize(
            full, frame.depth_m.shape[::-1], interpolation=cv2.INTER_NEAREST
        )

    def keypoints(self, frame, camera, world_from_optical, world_from_arm):
        t = self.torch
        with t.inference_mode():
            if camera not in self.posts:
                post = t.jit.load(
                    str(self.package / "post.ts"), map_location=self.device
                ).eval()
                sy, sx = 480 / frame.depth_m.shape[0], 848 / frame.depth_m.shape[1]
                K = frame.K
                post.set_intrinsics_(
                    (K[0, 2] + 0.5) * sx - 0.5 - self.left,
                    (K[1, 2] + 0.5) * sy - 0.5,
                    K[0, 0] * sx,
                    K[1, 1] * sy,
                )
                post.set_class_thresholds_(self.thresholds)
                post.set_occlusion_mask_(
                    t.zeros((480, 848), device=self.device, dtype=t.bool)
                )
                self.posts[camera] = post
            post = self.posts[camera]
            last = self.capture_times.get(camera, frame.time_s)
            post.set_row_elapsed_s_(max(0.0, frame.time_s - last))
            self.capture_times[camera] = frame.time_s
            inv = np.linalg.inv(world_from_arm)
            transforms = [
                t.as_tensor(a, device=self.device, dtype=t.float32)
                for a in (
                    world_from_optical[:3, :3],
                    world_from_optical[:3, 3],
                    inv[:3, :3],
                    inv[:3, 3],
                )
            ]
            pred = post(*self.outputs(frame)[:4], *transforms)
            points = (
                pred.kpt_3d.cpu().numpy().T @ world_from_arm[:3, :3].T
                + world_from_arm[:3, 3]
            )
            cls = pred.cls.cpu().numpy()
            return [
                ("weed" if c == 0 else "crop", point)
                for c, point in zip(cls, points)
                if c in (0, 1)
            ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("runtime", "field", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--seconds", type=float, default=26)
    parser.add_argument(
        "--model", type=Path, help="Rhizome soybean grid package with core.ts"
    )
    parser.add_argument(
        "--mask-only",
        action="store_true",
        help="Use pixel components instead of the deployed keypoint postprocessor",
    )
    args = parser.parse_args()
    if not np.isfinite(args.seconds) or args.seconds < 0.1:
        parser.error("--seconds must be finite and at least 0.1")
    if args.mask_only and not args.model:
        parser.error("--mask-only requires --model")
    args.out.mkdir(exist_ok=False, parents=True)
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "multi_gpu": False, "fast_shutdown": True})
    try:
        import omni.usd
        from isaacsim.core.utils.types import ArticulationAction
        from sim_harness.runtime import open_runtime
        from scene_pipeline.sensor_archive import RigArchive

        cfg = json.loads(args.runtime.read_text())
        profile = json.loads((args.field / "robot_profile.json").read_text())
        arms = profile["arms"]
        with open_runtime(args.runtime, motors=True) as (runtime, joints, dt):
            art = joints.articulation
            control = art.get_articulation_controller()
            wheel_indices = np.array(
                [joints.index("element/" + w["id"]) for w in profile["wheels"]]
            )
            arm_indices = np.array(
                [
                    joints.index("element/" + a[key])
                    for a in arms
                    for key in ("yaw_joint", "pitch_joint")
                ]
            )
            judge = CutEvaluator(
                json.loads((args.field / "bundle/bundle.json").read_text()),
                arms,
                art,
                omni.usd.get_context().get_stage(),
            )
            tracks = {}
            log = []
            learned = LearnedMasks(args.model) if args.model else None
            specs = {c.name: c for c in runtime.rig.cameras}
            with RigArchive(
                args.out / "sensors",
                runtime.rig,
                5,
                classes={int(k): v for k, v in cfg["palette"].items()},
                profile="agriculture",
                source=cfg["stage"],
            ) as archive:
                for frame in range(int(args.seconds * 10)):
                    t = frame / 10
                    packets = runtime.capture()
                    if frame % 2 == 0:
                        archive.write_frames(packets)
                    xyz, q = art.get_world_pose()
                    orientation = Rotation.from_quat(q, scalar_first=True)
                    base = np.eye(4)
                    base[:3, :3] = orientation.as_matrix()
                    base[:3, 3] = xyz
                    for a in arms:
                        cam = a["camera"]
                        s = specs[cam]
                        ext = np.eye(4)
                        ext[:3, :3] = Rotation.from_quat(
                            s.quaternion_wxyz, scalar_first=True
                        ).as_matrix()
                        ext[:3, 3] = s.position
                        if learned and not args.mask_only:
                            arm_pose = np.eye(4)
                            arm_pose[:3, :3] = Rotation.from_quat(
                                a["quaternion_chassis_wxyz"], scalar_first=True
                            ).as_matrix()
                            arm_pose[:3, 3] = a["position_chassis_m"]
                            detections = learned.keypoints(
                                packets[cam], cam, base @ ext, base @ arm_pose
                            )
                        else:
                            labels = (
                                learned.predict(packets[cam])
                                if learned
                                else packets[cam].semantic_ids
                            )
                            detections = observe(packets[cam], base @ ext, labels)
                        add_tracks(tracks, detections)
                    goals = setpoints(arms, tracks, xyz, orientation)
                    speed = 0.32 * min(
                        1, max(0, t - 0.6), max(0, args.seconds - 0.5 - t)
                    )
                    control.apply_action(
                        ArticulationAction(
                            joint_velocities=np.array(
                                [
                                    speed * w["drive_sign"] / w["radius_m"]
                                    for w in profile["wheels"]
                                ]
                            ),
                            joint_indices=wheel_indices,
                        )
                    )
                    control.apply_action(
                        ArticulationAction(
                            joint_positions=np.array(goals), joint_indices=arm_indices
                        )
                    )
                    for tick in range(round(t / dt), round((t + 0.1) / dt)):
                        runtime.step()
                        if tick % 4 == 0:
                            judge.step(tick * dt)
                    log.append(
                        dict(
                            time=t,
                            xyz=xyz.tolist(),
                            goals=goals,
                            actual=art.get_joint_positions(
                                joint_indices=arm_indices
                            ).tolist(),
                        )
                    )
                    if frame % 25 == 0:
                        print(
                            "PASS",
                            t,
                            xyz.tolist(),
                            {k: len(v) for k, v in tracks.items()},
                            len(judge.events),
                            flush=True,
                        )
            report = dict(
                native_node_run=False,
                displacement_m=float(
                    np.linalg.norm(np.subtract(log[-1]["xyz"][:2], log[0]["xyz"][:2]))
                ),
                events=list(judge.events.values()),
                arm_ids=[a["id"] for a in arms],
                perception=(
                    "Rhizome camera segmentation core on RGB-D"
                    if learned
                    else "RTX semantic IDs and depth"
                ),
                postprocessor=(
                    "Rhizome grid keypoints"
                    if learned and not args.mask_only
                    else "pixel components"
                ),
                odometry="simulator base pose",
                control="reference drive and payload IK",
                scoring="4 mm stem radius, base to 45 mm; measured swept blade edge, geometric removal",
            )
            (args.out / "result.json").write_text(json.dumps(report, indent=2))
            (args.out / "motion.json").write_text(json.dumps(log))
            print("RESULT", report, flush=True)
    finally:
        app.close()


if __name__ == "__main__":
    main()
