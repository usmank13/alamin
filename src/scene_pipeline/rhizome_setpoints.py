"""Rhizome-side actuator commands and encoder feedback for the Isaac weeding bench."""

import json
import os
import socket
import time

import numpy as np
from scipy.spatial.transform import Rotation


# With drive_control in the loop: the simulator's wheel sample, once per 10 ms of simulated
# time. Odometry ticks on it (the robot's 10 ms timer, on the simulator's clock).
WHEEL_SAMPLE_TOPIC = "/sim/wheels"


def serve(directory, profile, description, drive_control=False):
    """`drive_control`: rhizome's drive_control runs and owns the wheels through
    `scene_pipeline.isaac_drive_bus`. Then /drive is passed to the simulator for its
    trace only, /motors/velocity is drive_control's to publish, and each payload's
    process reports arm_control_N/health for the arms it moves: healthy while the
    simulator's arm feedback is fresh, since nothing else stands where arm_control does."""
    from pyzome import core

    device = int(os.environ["AIGEN_HOST_DEVICE_INDEX"])
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    sock.setblocking(False)
    endpoint = directory / f"feedback-{device}.sock"
    sock.bind(str(endpoint))

    class Actuators(core.BaseNode):
        def command(self, name, values):
            pkt = dict(name=name, time=time.monotonic(), value=values)
            sock.sendto(json.dumps(pkt).encode(), str(directory / "setpoints.sock"))

        def __init__(self):
            super().__init__(core.NodeConfig("sim_actuators"))
            self.arms = []
            self.samples = 0
            if device == 0:
                self.Subscribe(
                    "/drive", None, lambda m: self.command("drive", [m.lin, m.ang])
                )
            for a in profile["arms"]:
                _, slot, payload = a["id"].split("_")
                if int(payload) != device:
                    continue
                self.arms.append((slot, a))
                self.Subscribe(
                    "/arm/" + slot,
                    None,
                    lambda m, n=a["id"]: self.command(
                        n, [m.yaw.position_ref, m.pitch.position_ref]
                    ),
                )
            self.AddTimer("feedback", core.milliseconds(10), self.feedback)

        def feedback(self):
            sample = None
            while True:
                try:
                    sample = json.loads(sock.recv(8192))
                    if device == 0 and time.monotonic() - sample["time"] <= 0.25:
                        self.Publish(
                            WHEEL_SAMPLE_TOPIC if drive_control else "/motors/velocity",
                            core.DriveMotorMsg(sample["wheels"]),
                        )
                except BlockingIOError:
                    break
            if sample is None or time.monotonic() - sample["time"] > 0.25:
                return
            self.samples += 1
            for slot, a in self.arms:
                if drive_control and self.samples % 5 == 0:
                    self.Publish(
                        f"arm_control_{slot}/health",
                        core.NodeHealth(dict(invariant_failures=[], stale_topics=[])),
                    )
                pos, vel = sample["arms"][a["id"]]
                for kind, values in [("angle", pos), ("velocity", vel)]:
                    self.Publish(
                        "/motors/arm/" + kind + "/" + slot,
                        core.ArmMotorMsg(dict(zip(("yaw", "pitch"), values))),
                    )
                origin = np.array(a["position_chassis_m"])
                rot = (
                    Rotation.from_quat(a["quaternion_chassis_wxyz"], scalar_first=True)
                    * Rotation.from_euler("Z", -pos[0])
                    * Rotation.from_euler("Y", pos[1])
                )
                edge = np.array(a["blade_edge_pitch_frame_m"])
                length = description["payloads"][str(device)]["arm_" + slot]["config"][
                    "tube"
                ]["length"]

                def point(p):
                    return dict(zip(("x", "y", "z"), p), frame="robot")

                self.Publish("/arm/origin/" + slot, core.PointMsg(point(origin)))
                tips = (
                    rot.apply(edge[[edge[:, 1].argmin(), edge[:, 1].argmax()]]) + origin
                )
                self.Publish(
                    "/arm/pose/" + slot,
                    core.ArmPose(
                        dict(
                            tube_tip=point(origin + rot.apply([length, 0, 0])),
                            tool_edges=[point(p) for p in tips],
                        )
                    ),
                )

        def Tick(self):
            pass

    try:
        Actuators().Run()
    finally:
        sock.close()
        endpoint.unlink(missing_ok=True)
