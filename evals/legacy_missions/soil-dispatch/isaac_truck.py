"""Rhizome haul embodiment running Newton XPBD and implicit MPM in Isaac Kit."""

import math
from pathlib import Path
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation
import newton
from mixed_sim import MixedTruck, Earth, core
from live_sim import SoilTruck, wrap
from haul_mission import rot
from isaac_truck_views import TruckViews


class IsaacTruck(MixedTruck):
    backend = "isaac"

    def __init__(
        self, out, app, *, rock_contact=None, coupling_stride=2, soft_start=False, soil_material=None,
        soil_solver=None, sleep=False, settle_s=3.0
    ):
        # Eval profile (docs/eval_config_overrides.md, "Dump truck"): with `sleep` the soil
        # and rocks are stepped only while loading, tipping and settling; otherwise they
        # hold still, the load riding rigidly with the bed. `soil_solver` coarsens the MPM.
        self.sleep_enabled = sleep
        self.settle_s = settle_s
        self.asleep = False
        self.carried = None
        # Judge-side: where the truck's body went (the checks of haul_mission.Haul.audit).
        self.trench_samples = 0
        self.fixture_hits = set()
        self.rock_contact = rock_contact
        self.spin_bounded, self.spin_peak = 0, 0.0
        self.coupling_stride = coupling_stride
        self.soft_start = soft_start
        self.acceleration = 0.0
        self.app = app
        self.recording = False
        self.snapshots = []
        self.dirt_pickup = self.dirt_before = None
        self.rolling_speed = 0.0
        core.set_excavator(-1)
        mj.mj_forward(core.m, core.d)
        self.earth = Earth(rigid_model=True, rock_contact=rock_contact, soil_material=soil_material,
                           solver=soil_solver)
        self.substeps = 2 if rock_contact else 1
        self.physics_subdivisions = 2 if self.earth.profile and coupling_stride == 1 else 1
        # The chassis integrates at 4 ms whatever the material's step, so the truck's motion
        # for a given command does not depend on the material profile.
        self.chassis_substeps = 2 // self.physics_subdivisions
        model = self.earth.rigid_model
        self.solver = newton.solvers.SolverXPBD(
            model, iterations=12, angular_damping=0.8 if rock_contact else 0.0
        )
        self.now, self.next = model.state(), model.state()
        self.pipeline = newton.CollisionPipeline(model)
        self.contacts = self.pipeline.contacts()
        self.rock_qa = core.m.jnt_qposadr[core.m.body_jntadr[core.soil]]
        self.rock_va = core.m.jnt_dofadr[core.m.body_jntadr[core.soil]]
        self._renderer = None
        SoilTruck.__init__(self, out)
        self.pause(3.6)
        self.steps = 0
        self.d.time = 0.0
        self.doze()
        if app is not None:
            core.write(out / "vehicle.json", self.vehicle.definition)
            self.rs = TruckViews(self)
            self.recording = True
            self.rs.record()
            from pxr import UsdUtils

            layer = self.rs.stage.Flatten()
            UsdUtils.ModifyAssetPaths(
                layer,
                lambda path: (
                    "textures/" + Path(path).name
                    if path.startswith(str(out / "textures") + "/")
                    else path
                ),
            )
            layer.Export(str(out / "site.usdc"))

    def create_renderer(self):
        return None

    def step(self, velocity=0.0, steer=0.0):
        # Integrate both sides of the soil/rigid coupling at the smaller step.
        # Keep the control, sensor and archive clocks at their nominal cadence.
        for _ in range(self.physics_subdivisions):
            self._advance(velocity, steer, core.dt / self.physics_subdivisions)
        self.steps += 1
        self._sample()

    def _advance(self, velocity, steer, dt):
        whole = dt
        dt = whole / self.chassis_substeps
        for _ in range(self.chassis_substeps):
            accel = 2.8 if abs(velocity) < abs(self.rolling_speed) else 1.2
            change = float(np.clip(velocity - self.rolling_speed, -accel * dt, accel * dt))
            if self.soft_start and velocity != 0.0:
                target = np.clip((velocity - self.rolling_speed) / 0.35, -1.25, 0.65)
                self.acceleration += np.clip(
                    target - self.acceleration, -1.8 * dt, 1.8 * dt
                )
                change = self.acceleration * dt
            else:
                self.acceleration = 0.0
            self.rolling_speed += change
            v = self.rolling_speed
            beta = math.atan(0.5 * math.tan(steer))
            self.xy += (
                dt * v * np.array([math.cos(self.yaw + beta), math.sin(self.yaw + beta)])
            )
            self.yaw = wrap(
                self.yaw + dt * v * math.cos(beta) * math.tan(steer) / self.wheelbase
            )
            self.distance += abs(v) * dt
            self.reverse_m += max(-v, 0) * dt
        dt = whole
        p, r = self.chassis_pose()
        d = self.d
        d.qpos[core.qa : core.qa + 7] = [*p, *core.quat(r)]
        d.qpos[self.hoist] = d.ctrl[0]
        d.qpos[self.gate] = d.ctrl[1]
        linkage = self.vehicle.definition["hoist_linkage"]
        base = np.array(linkage["chassis_pin_m"])
        pivot = core.m.body_pos[self.bed]
        top = np.array(linkage["bed_pin_m"])
        rest = pivot + top - base
        delta = (
            pivot
            + Rotation.from_rotvec(
                d.ctrl[0]
                * core.m.jnt_axis[
                    core.m.joint(self.vehicle.definition["actuators"]["bed"]).id
                ]
            ).apply(top)
            - base
        )
        d.joint(linkage["tilt_joint"]).qpos[:] = math.atan2(
            delta[2], delta[0]
        ) - math.atan2(rest[2], rest[0])
        for name in linkage["slide_joints"]:
            d.joint(name).qpos[:] = (
                np.linalg.norm(delta) - np.linalg.norm(rest)
            ) / len(linkage["slide_joints"])
        core.set_excavator(-1 if self.load_start is None else d.time - self.load_start)
        self.kinematics()
        if self.asleep:
            self._carry()
        else:
            self._granular(dt)
        d.time += dt
        self.speed = v
        self.moved_raised |= bool(abs(v) > 0.001 and abs(d.ctrl[0]) > 0.12)
        self.max_hoist = max(self.max_hoist, float(d.ctrl[0]))
        self.max_gate = max(self.max_gate, float(d.ctrl[1]))

    # -- sleeping material -----------------------------------------------------------------
    def doze(self):
        """Stop stepping the soil and rocks. What lies in the bed is fixed to it."""
        if not self.sleep_enabled or self.asleep:
            return
        d, earth = self.d, self.earth
        origin, frame = d.xpos[self.bed].copy(), d.xmat[self.bed].reshape(3, 3).copy()
        dirt = np.flatnonzero(earth.in_bed())
        rocks = np.flatnonzero(core.in_bed())
        ids = core.soil[rocks]
        self.carried = dict(
            dirt=dirt, dirt_local=(earth.pos[dirt] - origin) @ frame,
            rocks=rocks, rock_local=(d.xpos[ids] - origin) @ frame,
            rock_rot=Rotation.from_matrix(frame).inv() * Rotation.from_quat(d.xquat[ids], scalar_first=True))
        d.xfrc_applied[earth.bodies] = 0
        d.qvel[self.rock_va[:, None] + np.arange(6)] = 0
        self.asleep = True

    def _carry(self):
        d, c = self.d, self.carried
        origin, frame = d.xpos[self.bed], d.xmat[self.bed].reshape(3, 3)
        self.earth.pos[c["dirt"]] = c["dirt_local"] @ frame.T + origin
        if len(c["rocks"]):
            quat = (Rotation.from_matrix(frame) * c["rock_rot"]).as_quat(scalar_first=True)
            d.qpos[self.rock_qa[c["rocks"], None] + np.arange(7)] = np.column_stack(
                (c["rock_local"] @ frame.T + origin, quat))
            self.kinematics()

    def wake(self):
        """Resume stepping from the carried state, at rest."""
        if not self.asleep:
            return
        d, earth = self.d, self.earth
        self._carry()
        earth.state.particle_q.assign(earth.pos.astype("f4"))
        earth.state.particle_qd.zero_()
        n = earth.nrock
        pose = self.now.body_q.numpy()
        pose[:n, :3] = d.xpos[core.soil]
        pose[:n, 3:] = np.roll(d.xquat[core.soil], -1, axis=1)
        self.now.body_q.assign(pose)
        self.now.body_qd.zero_()
        prescribed = earth.bodies[n:]
        earth.last_rot = Rotation.from_matrix(d.xmat[prescribed].reshape(-1, 3, 3))
        earth.last_com = d.xpos[prescribed] + earth.last_rot.apply(earth.prescribed_com)
        self.asleep = False

    def load(self):
        self.wake()
        try:
            return super().load()
        finally:
            self.doze()

    def set_hoist(self, action):
        self.wake()
        try:
            result = super().set_hoist(action)
            if self.sleep_enabled and result == "Hoist cycle complete":
                self.pause(self.settle_s)
            return result
        finally:
            self.doze()

    def _granular(self, dt):
        d = self.d
        if self.steps % self.coupling_stride == 0:
            self.earth.update(self.coupling_stride * dt)
        n = self.earth.nrock
        bodies = self.earth.bodies
        pose = self.now.body_q.numpy()
        pose[n:, :3] = d.xpos[bodies[n:]]
        pose[n:, 3:] = np.roll(d.xquat[bodies[n:]], -1, axis=1)
        self.now.body_q.assign(pose)
        vel = self.now.body_qd.numpy()
        vel[n:] = self.earth.state.body_qd.numpy()[n:]
        self.now.body_qd.assign(vel)
        for _ in range(self.substeps):
            self._bound_spin(n)
            self.now.body_f.assign(d.xfrc_applied[bodies].astype("f4"))
            self.pipeline.collide(self.now, self.contacts)
            self.solver.step(
                self.now, self.next, None, self.contacts, dt / self.substeps
            )
            self.now, self.next = self.next, self.now
        rocks = self.now.body_q.numpy()[:n]
        speed = self.now.body_qd.numpy()[:n]
        if not (np.isfinite(rocks).all() and np.isfinite(speed).all()):
            raise RuntimeError("Nonfinite rigid rock state")
        d.qpos[self.rock_qa[:, None] + np.arange(7)] = np.column_stack(
            (rocks[:, :3], np.roll(rocks[:, 3:], 1, axis=1))
        )
        d.qvel[self.rock_va[:, None] + np.arange(6)] = np.column_stack(
            (speed[:, :3], Rotation.from_quat(rocks[:, 3:]).inv().apply(speed[:, 3:]))
        )
        self.kinematics()

    # Newton's rigid integrator takes the gyroscopic term explicitly: a rock spun to a few
    # hundred rad/s (soil wrenches while the bucket squeezes it into the mound) then spins
    # up on its own to inf within ~20 steps of 4 ms, and its velocity, as an MPM collider,
    # makes the soil non-finite. Each XPBD step starts with rock spin bounded here; how
    # often it bit is in the result.
    spin_limit = 50.0  # rad/s

    def _bound_spin(self, n):
        qd = self.now.body_qd.numpy()
        w = np.linalg.norm(qd[:n, 3:], axis=1)
        fast = np.flatnonzero(~(w <= self.spin_limit))
        if not len(fast):
            return
        self.spin_bounded += len(fast)
        self.spin_peak = max(self.spin_peak, float(np.nan_to_num(w[fast], nan=np.inf).max()))
        with np.errstate(invalid="ignore"):
            qd[fast, 3:] = np.where(np.isfinite(w[fast])[:, None],
                                    qd[fast, 3:] * (self.spin_limit / w[fast])[:, None], 0.0)
        self.now.body_qd.assign(qd)

    def _audit(self):
        """The truck's footprint over the excavation, and against the site's fixtures."""
        R = rot(self.yaw)
        cells = np.array([[xx, yy] for xx in np.linspace(-4.7, 4.9, 12) for yy in (-1.8, 0, 1.8)])
        raster = np.clip((self.xy + cells @ R.T + [40, 28]) / 0.2, [0, 0], [399.999, 279.999])
        ix, iy = np.rint(raster).astype(int).T
        if (core.terrain["cls"][iy, ix] == 7).any():
            self.trench_samples += 1
        for i, (kind, x, y, r) in enumerate(self.f["fixtures"]):
            delta = (np.array([x, y]) - self.xy) @ R
            outside = np.maximum([abs(delta[0] - 0.1) - 4.8, abs(delta[1]) - 1.8], 0)
            if np.linalg.norm(outside) < r:
                self.fixture_hits.add((i, kind))

    def _sample(self):
        d = self.d
        if self.steps % 25 == 0:
            self._audit()
            # A virtual scale combines soil reaction and the weight of supported rocks.
            self.weigh.append(
                max(0.0, self.earth.bed_load) + core.weighed(core.in_bed())
            )
            self.weigh = self.weigh[-10:]
        if self.recording and (self.steps % 10 == 0 or self.steps % 25 == 0):
            self.indices.append(self.steps - 1)
            self.states.append(d.qpos.astype("f4"))
            self.mp.append(d.mocap_pos.copy())
            self.mq.append(d.mocap_quat.copy())
            self.snapshots.append(self.earth.pos.copy())
        if self.recording and self.steps % 25 == 0:
            self.track.append(
                [
                    d.time,
                    *self.xy,
                    float(d.ctrl[0]),
                    float(d.ctrl[1]),
                    core.weighed(core.in_bed())
                    + float(self.earth.mass[self.earth.in_bed()].sum()),
                ]
            )
            self.rs.record()

    def kinematics(self):
        for f in (mj.mj_kinematics, mj.mj_comPos, mj.mj_comVel, mj.mj_camlight):
            f(self.m, self.d)

    def capture(self, n, depth=False):
        from PIL import Image

        frame = self.rs.capture()[n]
        image = frame.depth_m if depth else frame.rgb
        if depth:
            image = np.nan_to_num(image, nan=10000.0)
        return np.asarray(
            Image.fromarray(image).resize(
                (192, 144),
                Image.Resampling.NEAREST if depth else Image.Resampling.BILINEAR,
            )
        )

    def finish(self):
        result = super().finish()
        result.update(
            runtime="Isaac Sim 6.1 Kit",
            renderer="Isaac RTX via Alamin IsaacCameraAdapter",
            rigid_solver="Newton XPBD",
            soil_solver="Newton implicit MPM",
            truck_actuation="kinematic bicycle chassis and commanded bed/gate angles",
            asset_kinematics="MJCF link transforms only",
        )
        result["soil_model"]["step_s"] = self.coupling_stride * core.dt / self.physics_subdivisions
        result["soil_model"]["asleep_in_transit"] = self.sleep_enabled
        result["vehicle_trench_samples"] = self.trench_samples
        result["fixture_overlaps"] = sorted(self.fixture_hits)
        result["rock_contact"] = dict(
            material=self.rock_contact,
            substeps=self.substeps,
            coupling_step_s=self.coupling_stride * core.dt / self.physics_subdivisions,
            jerk_limited_start=self.soft_start,
            spin_limit_rad_s=self.spin_limit,
            spin_bounded_steps=self.spin_bounded,  # rock XPBD steps entered above the limit
            spin_peak_rad_s=round(self.spin_peak, 1),
        )
        result["rock_spin_bounded"] = self.spin_bounded
        core.write(self.out / "result.json", result)
        return result
