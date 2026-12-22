"""Live Newton granular earth coupled to the existing rigid truck mission."""

import os
import sys
from pathlib import Path

# Keep the simulator RPC channel free of CUDA and native-library startup messages.
if __name__ == "__main__":
    wire = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
import json
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation
from live_sim import SoilTruck, core

kit = Path(os.environ.get("ISAAC_ROOT", Path.home() / "isaacsim-6.1/verified"))
sys.path.extend(
    [
        str(next((kit / "extscache").glob("omni.warp.core-*/"))),
        str(kit / "exts/isaacsim.pip.newton/pip_prebundle"),
    ]
)
import warp as wp
import newton
from newton.solvers import SolverImplicitMPM


def bed_shell(model):
    """Closed steel tray with the MJCF interior faces and grid-resolved backing."""
    boxes = []
    for name in ("bed_floor", "bed_side-1", "bed_side1", "headboard"):
        g = model.geom(name).id
        center, half = model.geom_pos[g], model.geom_size[g]
        lo, hi = (center-half).copy(), (center+half).copy()
        if name == "bed_floor":
            lo[2] -= .35
        else:
            lo[2] = -.35
            if name == "headboard":
                hi[0] += .28
            elif center[1] < 0:
                lo[1] -= .28
            else:
                hi[1] += .28
        boxes.append((lo, hi))
    axes = [np.unique(np.array(boxes)[:,:,i]) for i in range(3)]
    centers = np.stack(np.meshgrid(*[(a[1:]+a[:-1])/2 for a in axes],indexing="ij"),axis=-1)
    occupied = np.logical_or.reduce([np.all((centers>lo)&(centers<hi),axis=-1) for lo,hi in boxes])
    vertices, faces, mapping = [], [], {}
    for coord in np.argwhere(occupied):
        for axis in range(3):
            for side in (-1,1):
                adjacent = coord.copy()
                adjacent[axis] += side
                if np.all((adjacent>=0)&(adjacent<occupied.shape)) and occupied[tuple(adjacent)]:
                    continue
                corners=[]
                for u,v in [(0,0),(1,0),(1,1),(0,1)]:
                    idx=coord.copy()
                    idx[axis]+=int(side>0)
                    idx[(axis+1)%3]+=u
                    idx[(axis+2)%3]+=v
                    key=tuple(idx)
                    if key not in mapping:
                        mapping[key]=len(vertices)
                        vertices.append([axes[k][idx[k]] for k in range(3)])
                    corners.append(mapping[key])
                if side<0: corners.reverse()
                faces.extend([corners[0],corners[1],corners[2],corners[0],corners[2],corners[3]])
    return newton.Mesh(np.array(vertices),np.array(faces))


class Earth:
    def __init__(self, *, rigid_model=False, rock_contact=None, soil_material=None, solver=None):
        self.solver_config = dict(voxel_size=0.14, max_iterations=35)
        self.solver_config.update(solver or {})
        self.material = dict(friction=.68, yield_stress_pa=500., bed_friction=.65)
        self.material.update(soil_material or {})
        wp.set_device("cuda:0")
        seed = np.load("scene/mixed-seeds.npz")
        self.mass, self.mound = seed["mass"], seed["mound"]
        self.pos = seed["pos"]
        self.profile = None
        if "bed_interior" in core.vehicle.definition:
            from bed_profile import BedProfile
            self.profile = BedProfile(core.vehicle.definition["bed_interior"])
            origin = core.d.xpos[core.bed].copy()
            rotation = core.d.xmat[core.bed].reshape(3,3).copy()
            self.pos[~self.mound] = self.profile.preload(self.pos[~self.mound], origin, rotation)
            rock_ids = core.soil[~core.mound]
            xyz = self.profile.preload(core.d.xpos[rock_ids], origin, rotation)
            addresses = core.m.jnt_qposadr[core.m.body_jntadr[rock_ids]]
            core.d.qpos[addresses[:,None]+np.arange(3)] = xyz
            mj.mj_forward(core.m,core.d)
        self.visual = np.arange(len(self.pos)) + core.m.geom("soil_mpm_0").id
        assert core.m.geom(int(self.visual[-1])).name == f"soil_mpm_{len(self.pos)-1}"
        b = newton.ModelBuilder()
        SolverImplicitMPM.register_custom_attributes(b)
        # Upward-facing triangles follow the same Inicio elevation samples.
        ys, xs = np.mgrid[-16:19:0.4, -38:35:0.4]
        xy = np.stack([xs, ys], axis=-1).reshape(-1, 2)
        pts = np.column_stack([xy, core.height(xy)])
        ids = np.arange(len(pts)).reshape(xs.shape)
        a, c = ids[:-1, :-1].ravel(), ids[1:, 1:].ravel()
        tri = np.vstack([np.stack([a, a + 1, c], 1), np.stack([a, c, c - 1], 1)])
        cfg = newton.ModelBuilder.ShapeConfig(mu=0.65)
        b.add_shape_mesh(-1, mesh=newton.Mesh(pts, tri.ravel()), cfg=cfg)
        self.bodies = np.r_[
            core.soil,
            [
                core.bed,
                core.m.body("tailgate").id,
                core.m.body("loading_excavator_bucket").id,
            ],
        ]
        # Use the same inverse mass and rotational inertia in the granular contact solve
        # as in the rigid step. Otherwise a light rock acts like a moving infinite mass.
        self.nrock = len(core.soil)
        self.inertia_inv = []
        for index, idx in enumerate(self.bodies):
            pose = wp.transform(core.d.xpos[idx], np.roll(core.d.xquat[idx], -1))
            if index < self.nrock:
                orient = Rotation.from_quat(np.roll(core.m.body_iquat[idx], -1)).as_matrix()
                inertia = orient @ np.diag(core.m.body_inertia[idx]) @ orient.T
                self.inertia_inv.append(np.linalg.inv(inertia))
                body = b.add_body(xform=pose, mass=float(core.m.body_mass[idx]),
                                  com=core.m.body_ipos[idx], inertia=wp.mat33(inertia),
                                  lock_inertia=True)
            else:
                body = b.add_body(xform=pose, is_kinematic=True)
            shape_cfg = cfg
            if rigid_model and rock_contact and index < self.nrock:
                shape_cfg = newton.ModelBuilder.ShapeConfig(**rock_contact)
            if idx == core.bed:
                if self.profile:
                    v, f = self.profile.shell()
                    shell = newton.Mesh(v, f.ravel())
                else:
                    shell = bed_shell(core.m)
                b.add_shape_mesh(body,mesh=shell,cfg=newton.ModelBuilder.ShapeConfig(mu=self.material["bed_friction"]))
                continue
            for g in np.flatnonzero(core.m.geom_bodyid == idx):
                if not core.m.geom_contype[g]:
                    continue
                x = wp.transform(core.m.geom_pos[g], np.roll(core.m.geom_quat[g], -1))
                if core.m.geom_type[g] == mj.mjtGeom.mjGEOM_BOX:
                    hx, hy, hz = core.m.geom_size[g]
                    b.add_shape_box(body, xform=x, hx=hx, hy=hy, hz=hz, cfg=shape_cfg)
                elif core.m.geom(g).name.startswith("scoop_cheek"):
                    mi = core.m.geom_dataid[g]
                    va, fa = core.m.mesh_vertadr[mi], core.m.mesh_faceadr[mi]
                    verts = core.m.mesh_vert[va : va + core.m.mesh_vertnum[mi]]
                    faces = core.m.mesh_face[fa : fa + core.m.mesh_facenum[mi]]
                    b.add_shape_mesh(
                        body, xform=x, mesh=newton.Mesh(verts, faces.ravel()), cfg=cfg
                    )
        if rigid_model:
            self.rigid_model = b.finalize()
        b.add_particles(
            self.pos,
            np.zeros_like(self.pos),
            self.mass,
            (self.mass / 1650) ** (1 / 3) * 0.5,
        )
        model = b.finalize()
        # The settled preload is compacted. Freshly excavated soil keeps the
        # original loose material through scooping, hauling and discharge.
        model.mpm.friction.assign(np.where(self.mound, .68, self.material["friction"]).astype("f4"))
        model.mpm.yield_stress.assign(np.where(self.mound, 500., self.material["yield_stress_pa"]).astype("f4"))
        self.solver = SolverImplicitMPM(
            model,
            SolverImplicitMPM.Config(
                transfer_scheme="pic",
                **self.solver_config,
                collider_velocity_mode="forward",
            ),
        )
        self.state = model.state()
        self.prescribed_com = model.body_com.numpy()[self.nrock:]
        self.mapping = self.solver.collider_body_index.numpy()
        self.bed_load = 0.0
        self.inertia_inv = np.array(self.inertia_inv)
        prescribed = self.bodies[self.nrock:]
        self.last_com = core.d.xpos[prescribed] + np.einsum("nij,nj->ni",core.d.xmat[prescribed].reshape(-1,3,3),self.prescribed_com)
        self.last_rot = Rotation.from_matrix(core.d.xmat[prescribed].reshape(-1,3,3))

    def update(self, dt):
        d = core.d
        self.state.body_q.assign(
            np.column_stack(
                (d.xpos[self.bodies], np.roll(d.xquat[self.bodies], -1, axis=1))
            ).astype("f4")
        )
        # Remove the last soil impulse from free-rock velocities before solving the
        # implicit reaction again, following Newton's partitioned coupling example.
        velocity = np.empty((len(self.bodies), 6))
        for i, body_id in enumerate(self.bodies):
            mj.mj_objectVelocity(core.m,d,mj.mjtObj.mjOBJ_BODY,body_id,velocity[i],0)
        prescribed = self.bodies[self.nrock:]
        rotation = Rotation.from_matrix(d.xmat[prescribed].reshape(-1,3,3))
        velocity[self.nrock:,:3] = (rotation * self.last_rot.inv()).as_rotvec() / dt
        com = d.xpos[prescribed] + rotation.apply(self.prescribed_com)
        velocity[self.nrock:,3:] = (com-self.last_com)/dt
        self.last_rot, self.last_com = rotation, com.copy()
        rocks = self.bodies[:self.nrock]
        last_force = d.xfrc_applied[rocks]
        velocity[:self.nrock,3:] -= dt * last_force[:,:3] / core.m.body_mass[rocks,None]
        rot = d.xmat[rocks].reshape(-1,3,3)
        inv_i_world = rot @ self.inertia_inv @ rot.transpose(0,2,1)
        velocity[:self.nrock,:3] -= dt * (inv_i_world @ last_force[:,3:,None])[:,:,0]
        self.state.body_qd.assign(np.column_stack((velocity[:,3:],velocity[:,:3])).astype("f4"))
        self.solver.step(self.state, self.state, None, None, dt)
        self.solver.project_outside(self.state, self.state, dt)
        self.pos = self.state.particle_q.numpy()
        if not np.isfinite(self.pos).all():
            raise ValueError("Nonfinite Newton soil state")
        imp, point, cid = self.solver.collect_collider_impulses(self.state)
        cid = cid.numpy()
        valid = (cid >= 0) & (cid < len(self.mapping))
        valid[valid] &= self.mapping[cid[valid]] >= 0
        bodies = self.bodies[self.mapping[cid[valid]]]
        force = imp.numpy()[valid] / dt
        d.xfrc_applied[self.bodies] = 0
        np.add.at(d.xfrc_applied[:, :3], bodies, force)
        np.add.at(
            d.xfrc_applied[:, 3:],
            bodies,
            np.cross(point.numpy()[valid] - d.xipos[bodies], force),
        )
        self.bed_load = float(-force[np.isin(bodies, self.bodies[-3:-1]), 2].sum() / 9.81)

    def in_bed(self):
        return core.bed_contains(self.pos)


class MixedTruck(SoilTruck):
    def __init__(self, out):
        core.set_excavator(-1)
        mj.mj_forward(core.m, core.d)
        self.rolling_speed = 0.0
        self.earth = Earth()
        self.snapshots = []
        self.dirt_pickup = self.dirt_before = None
        super().__init__(out)
        self.pause(4.0)
        for stream in (
            self.track,
            self.states,
            self.mp,
            self.mq,
            self.indices,
            self.snapshots,
        ):
            stream.clear()
        self.steps = 0
        self.d.time = 0.0

    def step(self, velocity=0.0, steer=0.0):
        # The chassis uses the same steering controller with a finite acceleration ramp.
        acceleration = 2.8 if abs(velocity) < abs(self.rolling_speed) else 1.2
        self.rolling_speed += np.clip(
            velocity - self.rolling_speed,
            -acceleration * core.dt,
            acceleration * core.dt,
        )
        if self.steps % 2 == 0:
            self.earth.update(2 * core.dt)
        super().step(self.rolling_speed, steer)
        i = self.steps - 1
        if i % 10 == 0 or i % 25 == 0:
            self.snapshots.append(self.earth.pos.copy())
        if i % 25 == 0:
            self.track[-1][-1] += float(self.earth.mass[self.earth.in_bed()].sum())

    def drive(self, x, y, gear):
        result = super().drive(x, y, gear)
        while abs(self.rolling_speed) > 1e-5:
            self.step()
        return result

    def load_cell(self):
        super().load_cell()
        self.weigh[-1] += self.earth.bed_load

    def capture(self, n, depth=False):
        self.d.geom_xpos[self.earth.visual] = self.earth.pos
        return super().capture(n, depth)

    def load(self):
        r = super().load()
        if self.pickup is not None and self.dirt_pickup is None:
            self.dirt_pickup = self.earth.in_bed()
        return r

    def set_hoist(self, action):
        if action == "raise" and self.dirt_before is None:
            self.dirt_before = self.earth.in_bed()
        return super().set_hoist(action)

    def finish(self):
        r = super().finish()
        earth = self.earth
        bed = earth.in_bed()
        pad = (
            (np.abs(earth.pos[:, :2] - self.f["pad"]) <= self.f["pad_half"]).all(1)
            & (abs(earth.pos[:, 2] - core.height(earth.pos[:, :2])) < 2)
            & ~bed
        )
        pickup = (
            self.dirt_pickup if self.dirt_pickup is not None else np.zeros_like(bed)
        )
        before = (
            self.dirt_before if self.dirt_before is not None else np.zeros_like(bed)
        )
        cargo = ~earth.mound | pickup
        masks = dict(
            initial_preload_kg=~earth.mound,
            scooped_into_bed_kg=pickup & earth.mound,
            pickup_total_kg=pickup,
            arrived_at_pad_kg=before & cargo,
            on_pad_kg=pad & cargo,
            on_pad_from_scoop_kg=pad & cargo & earth.mound,
            on_pad_from_preload_kg=pad & ~earth.mound,
            remaining_in_bed_kg=bed & cargo,
            off_pad_and_out_of_bed_kg=~bed & ~pad & cargo,
        )
        dirt = {k: round(float(earth.mass[v].sum()), 2) for k, v in masks.items()}
        r["materials"] = {"rock": {k: r[k] for k in dirt}, "dirt": dirt}
        for k, v in dirt.items():
            r[k] = round(r[k] + v, 2)
        r["soil_model"] = dict(
            solver="Newton 1.5 Implicit MPM",
            density_kg_m3=1650,
            friction=earth.material["friction"],
            bed_friction=earth.material["bed_friction"],
            mound_friction=.68, mound_yield_stress_pa=500.,
            voxel_m=earth.solver_config["voxel_size"],
            max_iterations=earth.solver_config["max_iterations"],
            transfer="PIC",
            bed_collider=("Rivera flared tray with rear ramp and sloped headboard" if earth.profile else "watertight rectangular tray"),
            rock_coupling="finite rigid mass and inertia with velocity correction",
            yield_stress_pa=earth.material["yield_stress_pa"],
            step_s=0.016,
            particles=len(earth.mass),
            rocks=len(core.soil),
            outside_site_kg=float(
                earth.mass[
                    (abs(earth.pos[:, 0]) > 40)
                    | (abs(earth.pos[:, 1]) > 28)
                    | (earth.pos[:, 2] < -5)
                ].sum()
            ),
        )
        core.write(self.out / "result.json", r)
        np.savez_compressed(self.out / "soil-playback.npz", pos=self.snapshots)
        return r


def encode_scalar(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


if __name__ == "__main__":
    sim = MixedTruck(Path(sys.argv[1]))
    print(json.dumps({"ready": True}), file=wire)
    for line in sys.stdin:
        req = json.loads(line)
        op = req.pop("op")
        ans = sim.command(op, req)
        print(json.dumps(ans, allow_nan=False, default=encode_scalar), file=wire)
        if op == "finish":
            break
