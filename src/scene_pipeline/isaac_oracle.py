"""Timestamp-matched plant root observations for the native Isaac waypoint test."""

import json
import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


class PlantObservations:
    def __init__(self, directory, bundle, arms, rig, depth_m):
        self.directory = directory
        self.directory.mkdir()
        self.plants = [
            p for p in bundle["instances"] if p["category"] in ("crop", "weed")
        ]
        self.positions = np.array([p["position_m"] for p in self.plants])
        self.cameras = {c.name: c for c in rig.cameras}
        self.arms = arms
        self.near, self.far = depth_m

    def capture(self, timestamp, pose, removed):
        xyz, quat = pose
        body = (
            Rotation.from_quat(quat, scalar_first=True)
            .inv()
            .apply(self.positions - xyz)
        )
        views = {}
        for arm in self.arms:
            c = self.cameras[arm["camera"]]
            if c.parent != "chassis":
                raise ValueError(
                    "Ground-truth crop camera needs a chassis-relative mount"
                )
            optical = (
                Rotation.from_quat(c.quaternion_wxyz, scalar_first=True)
                .inv()
                .apply(body - c.position)
            )
            x, y, z = optical.T
            # Multiply the pinhole inequality by positive depth to avoid dividing by zero.
            u = c.fx * x + c.cx * z
            v = c.fy * y + c.cy * z
            indices = np.flatnonzero(
                (z > max(0, self.near))
                & (z <= self.far)
                & (u >= 0)
                & (u < c.width * z)
                & (v >= 0)
                & (v < c.height * z)
            )
            arm_rotation = Rotation.from_quat(
                arm["quaternion_chassis_wxyz"], scalar_first=True
            )
            points = arm_rotation.inv().apply(body[indices] - arm["position_chassis_m"])
            views[c.name] = [
                dict(
                    id=self.plants[i]["id"],
                    category=self.plants[i]["category"],
                    xyz=p.tolist(),
                )
                for i, p in zip(indices, points)
                if self.plants[i]["id"] not in removed
            ]
        # Writers queue camera frames only after this file is complete.
        (self.directory / f"{timestamp}.json").write_text(json.dumps(views))


def crop_node():
    from crop_inference_engine.crop_ie import CropInferenceEngine
    from crop_inference_engine.msg.publisher import CropMessageBuilder
    from pyzome import core

    node = CropInferenceEngine()
    slot = node.id
    camera = f"crop_{slot}_{os.environ['AIGEN_HOST_DEVICE_INDEX']}"
    directory = Path(os.environ["ALAMIN_WEEDING_RUN"]) / "ground-truth"

    class RootBuilder(CropMessageBuilder):
        def build_detections(
            self, prediction, cap_time_ns, rx_time_ns, inference_latency_s, **kwargs
        ):
            msg = super().build_detections(
                prediction, cap_time_ns, rx_time_ns, inference_latency_s, **kwargs
            )
            roots = json.loads((directory / f"{cap_time_ns}.json").read_text())[camera]
            detections = []
            for root in roots:
                p = dict(zip(("x", "y", "z"), root["xyz"]), frame=f"arm_{slot}")
                detections.append(
                    core.Detection(
                        dict(
                            class_label=root["category"].upper(),
                            score=1.0,
                            track_id=-1,
                            keypoint=dict(kp=p, size=0.02, vis=1.0, z_g=0.0),
                            rect=dict(center=p, lx=0.02, ly=0.02),
                        )
                    )
                )
            msg.detections = detections
            return msg

    node.publisher.builder = RootBuilder()
    node.Run()


if __name__ == "__main__":
    crop_node()
