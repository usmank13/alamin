"""Apply selected Rhizome drive and arm commands to PhysX articulation drives."""

import json
import math
import os
import socket
import time

import numpy as np


class IsaacSetpoints:
    def __init__(self, joints, profile, directory, physics=None):
        self.art = joints.articulation
        self.profile = profile
        self.directory = directory
        self.wheels = profile["wheels"]
        self.arms = profile["arms"]
        self.wheel_ids = np.array(
            [joints.index("element/" + w["id"]) for w in self.wheels]
        )
        self.arm_ids = np.array(
            [
                joints.index("element/" + a[k])
                for a in self.arms
                for k in ("yaw_joint", "pitch_joint")
            ],
            dtype=int,
        )
        self.signs = np.array([a["motor_to_joint_sign"] for a in self.arms])
        if not self.arms:  # a machine without arms (the forest carrier)
            self.signs = np.zeros((0, 2))
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        self.sock.setblocking(False)
        self.path = directory / "setpoints.sock"
        self.sock.bind(str(self.path))
        self.stride = round(0.01 / joints.timestep)
        if self.stride < 1 or not np.isclose(self.stride * joints.timestep, 0.01):
            raise ValueError(
                "Gen 3 encoder bridge needs an integral 100 Hz sample period"
            )
        self.tick = -1
        # The wheel motors' own velocity loop (scene_pipeline.wheel_drive), stepped every
        # physics step, in place of the simulator's proportional velocity drive.
        self.loop = self.port = None
        drive = (physics or {}).get("wheel_drive")
        # +1 for a left wheel, -1 for a right one: a drive motor's own sign (rhizome's
        # right motors turn backwards to go forward) against the wheel driving forward.
        self.sides = np.array([1.0 if w["center_m"][1] > 0 else -1.0 for w in self.wheels])
        # `commands: motor`: drive_control is in the loop. Each wheel's reference and
        # feed-forward torque are the ones it sends its drive motors (scene_pipeline.
        # isaac_drive_bus, "wheels" packets), not worked out here from /drive; the loop's
        # gains are the ones it configures ("wheel_loop"), and it resets the integrators
        # ("unwind"). A /drive packet is then only written to the trace.
        self.bus = isinstance(drive, dict) and drive.get("commands") == "motor"
        self.feed = None
        self.torque = np.zeros(len(self.wheels))
        # Each wheel's radius against the largest (1 for the Gen 3; a track's smaller middle
        # station turns faster for the same ground speed).
        radii = np.array([w["radius_m"] for w in self.wheels], dtype=float)
        self.gearing = (radii / radii.max()).tolist()
        self.left = [i for i, s in enumerate(self.sides) if s > 0]
        self.right = [i for i, s in enumerate(self.sides) if s < 0]
        if isinstance(drive, dict) and drive.get("model") == "velocity_pi":
            from .wheel_drive import VelocityLoop

            self.loop = VelocityLoop(self.sides, **drive)
            self.radius = float(drive.get("effective_radius_m") or self.wheels[0]["radius_m"])
            self.track = float(drive.get("trackwidth_m") or 2 * abs(self.wheels[0]["center_m"][1]))
            self.art.view.set_dof_gains(0.0, 0.0, dof_indices=self.wheel_ids)
            self.port = self.art.port()
        elif drive:
            raise ValueError(f"Unknown wheel drive {drive!r}")
        self.drive_signs = np.array([w["drive_sign"] for w in self.wheels], dtype=float)
        self.rates, self.angular = np.zeros(len(self.wheels)), 0.0
        self.timestep = joints.timestep
        self.commands = {}
        self.hold = {}
        self.trace = (directory.parent / "articulation.jsonl").open("w", buffering=1)
        # Odometry noise for the stack only: the wheel speeds reported to the motors'
        # feedback (what odometry integrates) read this fraction high. Scoring reads
        # the articulation's own pose, which this never touches.
        self.wheel_scale = 1.0 + float(os.environ.get("ALAMIN_ODOM_DRIFT_PER_M", "0") or 0)

    def before_step(self):

        now = time.monotonic()
        self.tick += 1
        if self.tick % self.stride:
            self.step_wheels()
            return
        while True:
            try:
                msg = json.loads(self.sock.recv(4096))
            except BlockingIOError:
                break
            if self.bus and msg["name"] == "unwind":
                self.loop.reset()
            elif self.bus and msg["name"] == "wheel_loop":
                self.loop.configure(**msg["value"])
                (self.directory.parent / "wheel-loop.json").write_text(json.dumps(msg) + "\n")
            else:
                self.commands[msg["name"]] = msg
        # Read the clock after the packets: one sent while they were being read is not
        # from the future.
        now = time.monotonic()

        def target(name, default):
            msg = self.commands.get(name)
            if msg and 0 <= now - msg["time"] < 0.4 and np.isfinite(msg["value"]).all():
                return msg["value"]
            return default

        v, w = target("drive", [0.0, 0.0])
        speeds = [
            (v - w * wheel["center_m"][1]) * wheel["drive_sign"] / wheel["radius_m"]
            for wheel in self.wheels
        ]
        feed = forward = None
        if self.bus:
            # The motors' watchdog: references older than this are dropped (zero speed).
            # (Plain floats: this runs in the simulator's loop, 100 times a simulated second.)
            refs = self.commands.get("wheels")
            pairs = None
            if refs is not None and 0 <= now - refs["time"] < 0.25:
                pairs = [refs["value"].get(wheel["id"], (0.0, 0.0)) for wheel in self.wheels]
                if not all(math.isfinite(x) for pair in pairs for x in pair):
                    pairs = None
            pairs = pairs or [(0.0, 0.0)] * len(self.wheels)
            forward = [p[0] * s for p, s in zip(pairs, self.sides.tolist())]  # rad/s, positive driving forward
            speeds = np.array(forward) * self.drive_signs
            feed = np.array([p[1] * s for p, s in zip(pairs, self.sides.tolist())])
        port = self.port
        if port is not None:
            # One read for the arms and, with drive_control in the loop, the wheels' angles.
            angles = port.positions(np.concatenate([self.arm_ids, self.wheel_ids]) if self.bus else self.arm_ids)
            pos = angles[:len(self.arm_ids)].reshape(-1, 2) * self.signs
            vel = port.velocities(self.arm_ids).reshape(-1, 2) * self.signs
        else:
            pos = (
                self.art.get_joint_positions(joint_indices=self.arm_ids).reshape(-1, 2)
                * self.signs
            )
            vel = (
                self.art.get_joint_velocities(joint_indices=self.arm_ids).reshape(-1, 2)
                * self.signs
            )
        goals = []
        for arm, measured in zip(self.arms, pos):
            name = arm["id"]
            value = target(name, None)
            if value is None:
                value = self.hold.setdefault(name, measured.copy())
            else:
                self.hold.pop(name, None)
            goals.append(value)
        goals = np.asarray(goals, dtype=float).reshape(-1, 2)
        self.rates, self.angular, self.feed = np.asarray(speeds, dtype=float), float(w), feed
        if self.loop is not None:
            port.set_position_targets(self.arm_ids, (goals * self.signs).ravel())
            self.step_wheels()
        elif hasattr(self.art, "set_targets"):
            self.art.set_targets(self.wheel_ids, speeds, self.arm_ids, (goals * self.signs).ravel())
        else:
            from isaacsim.core.utils.types import ArticulationAction
            ctrl = self.art.get_articulation_controller()
            ctrl.apply_action(
                ArticulationAction(
                    joint_indices=self.wheel_ids, joint_velocities=np.array(speeds)
                )
            )
            ctrl.apply_action(
                ArticulationAction(
                    joint_indices=self.arm_ids, joint_positions=(goals * self.signs).ravel()
                )
            )
        rates = (port.velocities(self.wheel_ids) if port is not None
                 else self.art.get_joint_velocities(joint_indices=self.wheel_ids))
        wheels = {
            a["id"]: float(rate * a["drive_sign"] * (1 if a["center_m"][1] > 0 else -1) * self.wheel_scale)
            for a, rate in zip(self.wheels, rates)
        }
        extra = {}
        if self.bus:
            # What a drive motor reports besides its speed, in the motor's own sign.
            turned = angles[len(self.arm_ids):] * self.drive_signs * self.sides * self.wheel_scale
            extra = dict(wheel_angles={a["id"]: float(p) for a, p in zip(self.wheels, turned)},
                         wheel_torques={a["id"]: float(t) for a, t in zip(self.wheels, self.torque * self.sides)})
        xyz, quat = port.root_pose() if port is not None else self.art.get_world_pose()
        simulation_s = self.tick * 0.01 / self.stride
        sample = dict(
            time=now,
            wheels=wheels,
            # The machine's own pose, for a task whose machine has a positioning system
            # (scene_pipeline.positioning, `positioning: simulated`). Nothing else reads it.
            chassis=dict(sim_s=simulation_s, xyz=[float(v) for v in xyz], quat_wxyz=[float(v) for v in quat]),
            **extra,
            arms={
                a["id"]: [p.tolist(), s.tolist()]
                for a, p, s in zip(self.arms, pos, vel)
            },
        )
        data = json.dumps(sample).encode()
        for d in (0, 1, 2) + (("bus",) if self.bus else ()):
            try:
                self.sock.sendto(data, str(self.directory / f"feedback-{d}.sock"))
            except (FileNotFoundError, ConnectionRefusedError, BlockingIOError):
                pass
        self.trace.write(
            json.dumps(
                dict(
                    time=now,
                    # Epoch time, to place a sample against the agent's transcript.
                    wall=time.time(),
                    simulation_s=simulation_s,
                    xyz=xyz.tolist(),
                    quat_wxyz=[float(v) for v in quat],
                    drive=[v, w],
                    # Measured wheel speeds, rad/s driving forward (unscaled by any odometry noise).
                    wheel_rates=(np.asarray(rates) * self.drive_signs).tolist(),
                    # With drive_control in the loop: what it sent the wheels (rad/s, forward)
                    # and the body speed and yaw rate that is, after its clips and ramps.
                    **(dict(wheel_refs=forward,
                            ramped=[sum(f * g for f, g in zip(forward, self.gearing)) / len(forward) * self.radius,
                                    (sum(forward[i] * self.gearing[i] for i in self.right) / len(self.right)
                                     - sum(forward[i] * self.gearing[i] for i in self.left) / len(self.left))
                                    * self.radius / self.track]) if self.bus else {}),
                    targets=goals.tolist(),
                    angles=pos.tolist(),
                )
            )
            + "\n"
        )

    def step_wheels(self):
        if self.loop is None:
            return
        measured = self.port.velocities(self.wheel_ids) * self.drive_signs
        torque = self.loop.step(self.rates * self.drive_signs, measured, self.angular, self.timestep,
                                feed_forward=self.feed)
        self.torque = torque
        self.port.set_efforts(self.wheel_ids, torque * self.drive_signs)

    def close(self):
        self.sock.close()
        self.path.unlink(missing_ok=True)
        self.trace.close()
