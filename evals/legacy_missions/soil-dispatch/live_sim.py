"""Fresh tool-driven truck simulation. Images and instruments are returned to the agent."""

import os
import sys
from sim_harness.vehicles import resolve
import json
import math
from pathlib import Path
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation as R
from haul_mission import Haul, VIEWS, wrap, rot
import dispatch as core


class SoilTruck(Haul):
    backend = "mujoco"
    def __init__(self, out):
        self.out = out
        self.f = core.field
        self.m = core.m
        self.d = core.d
        self.vehicle = resolve(os.getenv("ALAMIN_VEHICLE","haul_tipper"), self.backend)
        desc = self.vehicle.definition
        self.vehicle.apply_mjcf_cameras(self.m)
        self.wheelbase = desc["drive"]["wheelbase_m"]
        self.terrain_samples=np.array(desc["drive"]["terrain_samples_m"])
        self.body = self.m.body(desc["links"]["chassis"]).id
        self.bed = self.m.body(desc["links"]["bed"]).id
        self.tail = self.m.body(desc["links"]["tailgate"]).id
        self.hoist = self.m.joint(desc["actuators"]["bed"]).qposadr[0]
        self.gate = self.m.joint(desc["actuators"]["tailgate"]).qposadr[0]
        self.cam = [self.m.camera(n).id for n in VIEWS]
        self.rs = self.create_renderer()
        self.xy = np.array(self.f["spawn"][:2])
        self.yaw = self.f["spawn"][2]
        self.speed = 0.0
        self.steps = 0
        self.command_id = 0
        self.surveyed = {}
        self.guard_stops = 0
        self.weigh = []
        self.events = []
        self.n = 0
        self.tipped = False
        self.load_start = None
        self.pickup = None
        self.before_tip = None
        self.max_hoist = 0
        self.max_gate = 0
        self.distance = 0.0
        self.reverse_m = 0.0
        self.moved_raised = False
        self.track = []
        self.states = []
        self.mp = []
        self.mq = []
        self.indices = []
        self.grain = np.zeros(
            self.m.nbody, dtype=bool
        )  # body-indexed membership for force measurements
        self.grain[core.soil] = True
        self.start_xyz, self.start_rot = self.chassis_pose()
        self.pause(0.4)

    def create_renderer(self):
        return mj.Renderer(self.m, 144, 192, max_geom=12000)

    def chassis_pose(self):
        frame = rot(self.yaw)
        f, b, l, r = core.height(
            self.xy + self.terrain_samples @ frame.T
        )
        self.pitch = -math.atan2(f - b, self.terrain_samples[0,0]-self.terrain_samples[1,0])
        self.roll = math.atan2(l - r, self.terrain_samples[2,1]-self.terrain_samples[3,1])
        return np.r_[self.xy, (f + b + l + r) / 4], R.from_euler(
            "ZYX", [self.yaw, self.pitch, self.roll]
        )

    def load_cell(self):
        geoms = self.d.contact.geom
        bodies = self.m.geom_bodyid[geoms]
        bed = np.isin(bodies, [self.bed, self.tail])
        grain = self.grain[bodies]
        sign = (bed[:, 0] & grain[:, 1]).astype(int) - (grain[:, 0] & bed[:, 1]).astype(
            int
        )
        total = 0.0
        w = np.zeros(6)
        for i in np.flatnonzero(sign):
            mj.mj_contactForce(self.m, self.d, i, w)
            total += sign[i] * (self.d.contact[i].frame.reshape(3, 3).T @ w[:3])[2]
        self.weigh.append(total / 9.81)
        self.weigh = self.weigh[-10:]

    def step(self, velocity=0.0, steer=0.0):
        d = self.d
        dt = core.dt
        p, r = self.start_xyz, self.start_rot
        beta = math.atan(0.5 * math.tan(steer))
        self.xy += (
            velocity
            * dt
            * np.array([math.cos(self.yaw + beta), math.sin(self.yaw + beta)])
        )
        self.yaw = wrap(
            self.yaw + velocity * math.cos(beta) * math.tan(steer) * dt / self.wheelbase
        )
        pn, rn = self.chassis_pose()
        self.start_xyz, self.start_rot = pn, rn
        self.distance += abs(velocity) * dt
        self.reverse_m += max(-velocity, 0) * dt
        self.moved_raised |= bool(velocity and abs(d.qpos[self.hoist]) > 0.12)
        d.qpos[core.qa : core.qa + 7] = [*p, *core.quat(r)]
        d.qvel[core.va : core.va + 6] = [
            *((pn - p) / dt),
            *((r.inv() * rn).as_rotvec() / dt),
        ]
        core.set_excavator(-1 if self.load_start is None else d.time - self.load_start)
        mj.mj_step(self.m, d)
        self.speed = velocity
        i = self.steps
        self.steps += 1
        if i % 10 == 0 or i % 25 == 0:
            self.states.append(d.qpos.astype("f4"))
            self.mp.append(d.mocap_pos.copy())
            self.mq.append(d.mocap_quat.copy())
            self.indices.append(i)
        if i % 25 == 0:
            self.load_cell()
            self.track.append(
                [
                    float(d.time),
                    *self.xy.tolist(),
                    float(d.qpos[self.hoist]),
                    float(d.qpos[self.gate]),
                    core.weighed(core.in_bed()),
                ]
            )
        self.max_hoist = max(self.max_hoist, float(d.qpos[self.hoist]))
        self.max_gate = max(self.max_gate, float(d.qpos[self.gate]))

    def load(self):
        if self.load_start is not None:
            return "One scoop has already been issued"
        if np.linalg.norm(self.xy - self.f["load"]) > 1:
            return "Loader radio: reposition at marked pickup"
        outlet = (np.array(self.f["bucket"][:2]) - self.xy) @ rot(self.yaw)
        if abs(outlet[1]) > 1.15 or not -3.6 < outlet[0] < 1.1:
            return "Loader radio: rear body is outside bucket reach"
        self.load_start = self.d.time
        self.pause(20)
        self.pickup = core.in_bed()
        self.n = 1
        return "Loader radio: scoop cycle complete"

    def set_hoist(self, action):
        if action == "raise" and self.before_tip is None:
            self.before_tip = core.in_bed()
        return super().set_hoist(action)

    def finish(self):
        self.pause(1.0)
        p = self.d.xpos[core.soil]
        bed = core.in_bed()
        pad = (
            (np.abs(p[:, :2] - self.f["pad"]) <= self.f["pad_half"]).all(1)
            & (p[:, 2] - core.height(p[:, :2]) < 2)
            & ~bed
        )
        pickup = self.pickup if self.pickup is not None else np.zeros_like(bed)
        at_tip = self.before_tip if self.before_tip is not None else np.zeros_like(bed)
        cargo = ~core.mound | pickup
        w = core.weighed
        result = dict(
            controller="Fresh Rhizome SdkConversation, Sonnet, planner + haul-spot",
            duration_s=float(self.d.time),
            initial_preload_kg=w(~core.mound),
            scooped_into_bed_kg=w(pickup & core.mound),
            pickup_total_kg=w(pickup),
            arrived_at_pad_kg=w(at_tip & cargo),
            on_pad_kg=w(pad & cargo),
            on_pad_from_scoop_kg=w(pad & cargo & core.mound),
            on_pad_from_preload_kg=w(pad & ~core.mound),
            remaining_in_bed_kg=w(bed & cargo),
            off_pad_and_out_of_bed_kg=w(~pad & ~bed & cargo),
            park_error_m=float(np.linalg.norm(self.xy - self.f["park"])),
            max_hoist_deg=math.degrees(self.max_hoist),
            max_gate_deg=math.degrees(self.max_gate),
            final_hoist_deg=math.degrees(self.d.qpos[self.hoist]),
            travel_m=self.distance,
            reverse_m=self.reverse_m,
            guard_stops=self.guard_stops,
            travel_with_raised_bed=self.moved_raised,
            warnings=self.d.warning.number.tolist(),
        )
        for name, obj in (
            ("result.json", result),
            ("metrics.json", self.track),
            ("events.json", self.events),
            (
                "replay-events.json",
                [dict(source=e, replay_end_s=e["time"]) for e in self.events],
            ),
        ):
            core.write(self.out / name, obj)
        np.savez_compressed(
            self.out / "playback.npz",
            steps=self.indices,
            qpos=self.states,
            mocap_pos=self.mp,
            mocap_quat=self.mq,
            dt=core.dt,
        )
        self.rs.close()
        return result


if __name__ == "__main__":
    sim = SoilTruck(Path(sys.argv[1]))
    print(json.dumps({"ready": True}), flush=True)
    for line in sys.stdin:
        req = json.loads(line)
        op = req.pop("op")
        try:
            ans = sim.command(op, req)
        except (KeyError, ValueError) as e:
            ans = {"error": str(e)}
        print(json.dumps(ans, allow_nan=False), flush=True)
        if op == "finish":
            break
