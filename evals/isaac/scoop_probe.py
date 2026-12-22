"""Diagnostic: the dump truck's scoop phase alone, with the soil solve instrumented.

Boots the truck simulator as haul_boot.py does (eval material profile by default),
with no cameras, drives the scripted reference's first leg to the loader (depth guard
off: nothing stands on that leg), wakes the material and runs `load` (20 simulated s).
Every soil solve logs the particle and collider extremes; the first non-finite
particle is reported with what it lay near. Writes probe.json in the output dir.

    python.sh evals/isaac/scoop_probe.py OUT   (cwd: a site copy, env as haul.py sets)
    HAUL_PHYSICS  JSON material profile, default the eval profile
"""

import json
import os
import sys
import time
from pathlib import Path

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
sys.argv = sys.argv[:1]
mission_dir = os.environ["HAUL_MISSION_DIR"]
sys.path.insert(0, mission_dir)
from isaacsim import SimulationApp

app = SimulationApp({"headless": True, "multi_gpu": False, "disable_viewport_updates": True, "fast_shutdown": True})
site = os.environ["HAUL_SITE_PACKAGES"]
sys.path.append(site)
import omni.kit.app

omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate("isaacsim.physics.newton", True)
import numpy as np
import isaac_truck
from mixed_sim import core

here = Path(mission_dir)
rock_contact = json.loads((here / "rock_material.json").read_text())
soil_material = json.loads((here / "soil_material.json").read_text())
soil_material.update(core.vehicle.definition["backends"]["isaac"].get("soil_contact", {}))
physics = json.loads(os.getenv("HAUL_PHYSICS") or '{"sleep": true, "settle_s": 3.0, "coupling_stride": 2}')
truck = isaac_truck.IsaacTruck(out, None, rock_contact=rock_contact, soft_start=True,
                               soil_material=soil_material, **{"coupling_stride": 1, **physics})
truck.guard = lambda n: {"blocked": False, "observed": True}
earth = truck.earth
names = ["bed", "tailgate", "bucket"]
rows, events, fault = [], [], None
wake_step = None


def finite_report(stage):
    st = earth.state
    q, qd = st.particle_q.numpy(), st.particle_qd.numpy()
    bad = np.flatnonzero(~np.isfinite(q).all(1) | ~np.isfinite(qd).all(1))
    return bad, q, qd


def bodies_now():
    d = core.d
    pre = earth.bodies[earth.nrock:]
    return {n: d.xpos[b].tolist() for n, b in zip(names, pre)}


inner_step, inner_project = earth.solver.step, earth.solver.project_outside
before = {}


def step(state_in, state_out, control, contacts, dt):
    before["q"] = state_in.particle_q.numpy().copy()
    before["qd"] = state_in.particle_qd.numpy().copy()
    before["body_qd"] = earth.state.body_qd.numpy().copy()
    before["body_q"] = earth.state.body_q.numpy().copy()
    inner_step(state_in, state_out, control, contacts, dt)
    check("solver.step", dt)


def project(state_in, state_out, dt, *a, **k):
    inner_project(state_in, state_out, dt, *a, **k)
    check("project_outside", dt)


def check(stage, dt):
    global fault
    st = earth.state
    q, qd = st.particle_q.numpy(), st.particle_qd.numpy()
    jp = st.mpm.particle_Jp.numpy()
    strain = st.mpm.particle_elastic_strain.numpy()
    det = np.linalg.det(np.nan_to_num(strain.astype("f8"), nan=0, posinf=0, neginf=0))
    speed = np.linalg.norm(np.nan_to_num(qd), axis=1)
    bqd = before["body_qd"]
    pre = np.linalg.norm(bqd[earth.nrock:, :3], axis=1)
    rock = np.linalg.norm(bqd[:earth.nrock, :3], axis=1)
    i = int(speed.argmax())
    if stage == "solver.step" and len(rock):
        # The rock that enters this solve fastest: its rigid-step velocity, the last soil
        # wrench taken off it, and where it lies against the bucket and the ground.
        d = core.d
        k = int(rock.argmax())
        body = int(earth.bodies[k])
        raw = np.empty(6)
        import mujoco as mj
        mj.mj_objectVelocity(core.m, d, mj.mjtObj.mjOBJ_BODY, body, raw, 0)
        bucket = int(earth.bodies[-1])
        before["rock"] = dict(
            i=k, mass=float(core.m.body_mass[body]), corrected=float(rock[k]),
            rigid=float(np.linalg.norm(raw[3:])), last_force=float(np.linalg.norm(d.xfrc_applied[body, :3])),
            pos=d.xpos[body].round(3).tolist(),
            above_ground=float(d.xpos[body, 2] - core.height(d.xpos[body:body + 1, :2])[0]),
            bucket_local=((d.xpos[body] - d.xpos[bucket]) @ d.xmat[bucket].reshape(3, 3)).round(3).tolist(),
            mound=bool(core.mound[k]))
    if stage == "project_outside":
        rows.append(dict(
            t=round(float(core.d.time), 4), since_wake=truck.steps - (wake_step or 0),
            load_t=None if truck.load_start is None else round(float(core.d.time - truck.load_start), 3),
            vmax=float(speed.max()), vmax_i=i, vmax_pos=q[i].tolist() if np.isfinite(q[i]).all() else None,
            jp=[float(np.nanmin(jp)), float(np.nanmax(jp))], det=[float(det.min()), float(det.max())],
            collider_speed=dict(zip(names, pre.round(4).tolist())),
            collider_omega=dict(zip(names, np.linalg.norm(bqd[earth.nrock:, 3:], axis=1).round(4).tolist())),
            rock_vmax=float(rock.max()) if len(rock) else 0.0, rock=before.get("rock"),
            vmax_mound=float(speed[earth.mound].max()), vmax_bed=float(speed[~earth.mound].max())))
    bad = np.flatnonzero(~np.isfinite(q).all(1) | ~np.isfinite(qd).all(1)
                         | ~np.isfinite(strain.reshape(len(q), -1)).all(1) | ~np.isfinite(jp))
    if len(bad) and fault is None:
        d = core.d
        p0, v0 = before["q"][bad], before["qd"][bad]
        pre_ids = earth.bodies[earth.nrock:]
        local = {n: ((p0 - d.xpos[b]) @ d.xmat[b].reshape(3, 3)).round(3).tolist()[:20]
                 for n, b in zip(names, pre_ids)}
        rocks = d.xpos[core.soil]
        near_rock = [float(np.linalg.norm(rocks - p, axis=1).min()) for p in p0[:20]]
        fault = dict(
            stage=stage, t=float(d.time), steps_since_wake=truck.steps - (wake_step or 0),
            load_t=None if truck.load_start is None else float(d.time - truck.load_start),
            count=int(len(bad)), indices=bad[:50].tolist(), mound=earth.mound[bad[:50]].tolist(),
            pos_before=p0[:20].round(4).tolist(), vel_before=v0[:20].round(4).tolist(),
            pos_after=np.where(np.isfinite(q[bad[:20]]), q[bad[:20]], 1e30).round(4).tolist(),
            jp_after=np.nan_to_num(jp[bad[:20]], nan=-1).tolist(),
            height_above_ground=(p0[:20, 2] - core.height(p0[:20, :2])).round(4).tolist(),
            in_bed_before=core.bed_contains(p0[:20]).tolist(),
            local_frames=local, nearest_rock_m=near_rock,
            bodies=bodies_now(), collider_qd=bqd[earth.nrock:].round(4).tolist(),
            nan_all_q=int((~np.isfinite(q).all(1)).sum()), nan_all_qd=int((~np.isfinite(qd).all(1)).sum()),
            nan_strain=int((~np.isfinite(strain.reshape(len(q), -1)).all(1)).sum()),
            nan_jp=int((~np.isfinite(jp)).sum()),
            rock=before.get("rock"), prev_rows=rows[-5:])


earth.solver.step, earth.solver.project_outside = step, project
rigid_fault = None
trail, stats = [], {"w_max": 0.0}
inner_rigid = truck.solver.step


def rigid_step(state_in, state_out, control, contacts, dt):
    """The rocks' XPBD step: the first body whose pose or velocity leaves it non-finite."""
    global rigid_fault
    q0, qd0, f0 = state_in.body_q.numpy().copy(), state_in.body_qd.numpy().copy(), state_in.body_f.numpy().copy()
    inner_rigid(state_in, state_out, control, contacts, dt)
    q1, qd1 = state_out.body_q.numpy(), state_out.body_qd.numpy()
    n_ = truck.earth.nrock
    w0 = np.linalg.norm(qd0[:n_, 3:], axis=1)
    w1 = np.nan_to_num(np.linalg.norm(qd1[:n_, 3:], axis=1), nan=np.inf)
    v1 = np.nan_to_num(np.linalg.norm(qd1[:n_, :3], axis=1), nan=np.inf)
    k = int(w1.argmax())
    trail.append(dict(t=round(float(core.d.time), 4), k=k, w_in=float(w0[k]), w_out=float(w1[k]),
                      v_out=float(v1[k]), torque=float(np.linalg.norm(f0[k, 3:])), force=float(np.linalg.norm(f0[k, :3])),
                      v_max=float(v1.max())))
    del trail[:-60]
    if len(trail) and stats is not None:
        stats["w_max"] = max(stats["w_max"], float(w1.max()))
    bad = np.flatnonzero(~np.isfinite(q1).all(1) | ~np.isfinite(qd1).all(1))
    if len(bad) and rigid_fault is None:
        model = truck.earth.rigid_model
        shape_body = model.shape_body.numpy()
        n = int(contacts.rigid_contact_count.numpy()[0])
        s0 = contacts.rigid_contact_shape0.numpy()[:n]
        s1 = contacts.rigid_contact_shape1.numpy()[:n]
        b0, b1 = shape_body[s0], shape_body[s1]
        rows_ = []
        for k in np.flatnonzero(np.isin(b0, bad) | np.isin(b1, bad))[:40]:
            rows_.append(dict(b0=int(b0[k]), b1=int(b1[k]), s0=int(s0[k]), s1=int(s1[k]),
                              type0=int(model.shape_type.numpy()[s0[k]]), type1=int(model.shape_type.numpy()[s1[k]]),
                              p0=contacts.rigid_contact_point0.numpy()[k].round(4).tolist(),
                              p1=contacts.rigid_contact_point1.numpy()[k].round(4).tolist(),
                              normal=contacts.rigid_contact_normal.numpy()[k].round(4).tolist()))
        rigid_fault = dict(t=float(core.d.time), load_t=None if truck.load_start is None else float(core.d.time - truck.load_start),
                           dt=dt, bodies=bad.tolist(), q_in=q0[bad].tolist(), qd_in=qd0[bad].tolist(),
                           f_in=f0[bad].tolist(), q_out=np.nan_to_num(q1[bad], nan=1e30).tolist(),
                           qd_out=np.nan_to_num(qd1[bad], nan=1e30).tolist(),
                           mass=model.body_mass.numpy()[bad].tolist(),
                           inertia=model.body_inertia.numpy()[bad].tolist(),
                           contacts_total=n, contacts=rows_, trail=list(trail))


truck.solver.step = rigid_step
inner_wake = truck.wake


def wake():
    global wake_step
    events.append(dict(event="wake", t=float(core.d.time), steps=truck.steps))
    wake_step = truck.steps
    inner_wake()


truck.wake = wake
started = time.perf_counter()
f = truck.f
result = dict(physics=physics)
try:
    result["drive"] = truck.drive(round(f["load"][0], 2), round(f["load"][1], 2), "forward")
    result["load"] = truck.load()
except Exception as e:  # noqa: BLE001  the probe reports, it does not recover
    result["error"] = f"{type(e).__name__}: {e}"
result.update(wall_s=round(time.perf_counter() - started, 1), fault=fault, rigid_fault=rigid_fault, rock_w_max=stats["w_max"], events=events,
              spin_bounded=getattr(truck, "spin_bounded", None), spin_peak=getattr(truck, "spin_peak", None),
              solves=len(rows), vmax=max((r["vmax"] for r in rows), default=None))
(out / "probe.json").write_text(json.dumps(result, indent=1))
(out / "rows.json").write_text(json.dumps(rows))
print(json.dumps({k: result[k] for k in ("drive", "load", "error", "wall_s", "solves", "vmax") if k in result}))
app.close()
