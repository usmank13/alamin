"""Run from the kit directory with MuJoCo 3.13.0."""

from pathlib import Path
import json
import xml.etree.ElementTree as ET
from copy import deepcopy
import numpy as np
from scipy.spatial.transform import Rotation as R
import mujoco as mj


def read(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    Path(path).write_text(json.dumps(data, indent=2))


def vec(x):
    return " ".join(f"{v:.12g}" for v in x)


def quat(rotation):
    return rotation.as_quat()[[3, 0, 1, 2]]


field = read("scene/field.json")
terrain = np.load("scene/terrain.npz")


terrain_z = terrain["z"]


def height(xy):
    raster = np.clip((np.asarray(xy) + [40, 28]) / 0.2, [0, 0], [399.99, 279.99])
    i, j = raster.astype(int).T
    u, v = (raster - raster.astype(int)).T
    z = terrain_z
    return (
        (1 - u) * (1 - v) * z[j, i]
        + u * (1 - v) * z[j, i + 1]
        + (1 - u) * v * z[j + 1, i]
        + u * v * z[j + 1, i + 1]
    )


route = np.asarray(read("source/trajectory.json"))
events = read("source/events.json")
load_index = next(i for i, e in enumerate(events) if e["op"] == "request_load")
load_start = events[load_index - 1]["time"]
load_end = events[load_index]["time"]
offset = 20 - (load_end - load_start)


def replay_time(t):
    if t <= load_start:
        return t
    if t < load_end:
        return load_start + (t - load_start) * 20 / (load_end - load_start)
    return t + offset


raise_index = next(
    i for i, e in enumerate(events) if e.get("args", {}).get("action") == "raise"
)
raise_time = replay_time(events[raise_index - 1]["time"])
lower_time = replay_time(events[raise_index]["time"])
finish_time = route[-1, 0] + offset + 1
dt = 0.008
times = np.arange(int(np.ceil(finish_time / dt)) + 2) * dt
old_times = np.interp(
    times,
    [0, load_start, load_start + 20, finish_time],
    [0, load_start, load_end, finish_time - offset],
)
xy = np.array([np.interp(old_times, route[:, 0], route[:, i]) for i in (1, 2)]).T
yaw = np.interp(old_times, route[:, 0], np.unwrap(route[:, 3]))
forward = np.column_stack((np.cos(yaw), np.sin(yaw)))
left = np.column_stack((-np.sin(yaw), np.cos(yaw)))
hf, hb, hl, hr = [
    height(xy + v) for v in (3 * forward, -3.1 * forward, 1.45 * left, -1.45 * left)
]
positions = np.column_stack((xy, (hf + hb + hl + hr) / 4))
rotations = R.from_euler(
    "ZYX", np.column_stack((yaw, -np.arctan2(hf - hb, 6.1), np.arctan2(hl - hr, 2.9)))
)
quats = rotations.as_quat()[:, [3, 0, 1, 2]]
velocity = np.diff(positions, axis=0) / dt
omega = (rotations[:-1].inv() * rotations[1:]).as_rotvec() / dt
prepared = Path("scene/mixed-seeds.npz").exists()
if prepared:
    tree = ET.parse("scene/dispatch.xml")
    soil_nodes = [b for b in tree.findall("worldbody/body") if b.get("name", "").startswith("parcel")]
    mound = np.array([b.find("geom").get("mesh", "").startswith("mound") for b in soil_nodes])
else:
    tree = ET.parse("scene/soil.xml")
    old = ET.parse("scene/truck.xml")
    truck = tree.find(".//body[@name='truck']")
    old_pos = np.fromstring(truck.get("pos"), sep=" ")
    old_rot = R.from_euler("xyz", np.fromstring(truck.get("euler"), sep=" "))
    truck.attrib.pop("mocap")
    truck.attrib.pop("euler")
    truck.set("pos", vec(positions[0]))
    truck.set("quat", vec(quats[0]))
    truck.set("gravcomp", "1")
    truck.set("sleep", "never")
    ET.SubElement(truck, "freejoint", name="chassis_motion")
    for joint_name, body_name in (("hoist", "bed_body"), ("gate", "tailgate")):
        node = truck.find(f".//body[@name='{body_name}']")
        base = old.find(f".//body[@name='{body_name}']")
        node.attrib = dict(base.attrib)
        node.insert(0, deepcopy(base.find("joint")))
        actuator = deepcopy(old.find(f".//actuator/position[@name='{joint_name}']"))
        # Loaded tipper uses a position-controlled hydraulic lift, unconstrained in force.
        if joint_name == "hoist":
            actuator.set("kp", "1.2e7")
            actuator.set("kv", "9e5")
        tree.find("actuator").append(actuator)
    soil_nodes = [
        b for b in tree.findall("worldbody/body") if b.get("name", "").startswith("parcel")
    ]
    mound = np.array(
        [b.find("geom").get("mesh", "").startswith("mound") for b in soil_nodes]
    )
    for b, is_mound in zip(soil_nodes, mound):
        if is_mound:
            continue
        b.set("sleep", "allowed")
        # Relocate only the pre-existing bed load at initialization.
        p = np.fromstring(b.get("pos"), sep=" ")
        q = R.from_quat(np.fromstring(b.get("quat"), sep=" ")[[1, 2, 3, 0]])
        frame = rotations[0] * old_rot.inv()
        b.set("pos", vec(positions[0] + frame.apply(p - old_pos)))
        b.set("quat", vec(quat(frame * q)))
    tree.find("option").set("timestep", str(dt))
    tree.find("option").set("iterations", "20")
    # Independent local runs can compile the same scene concurrently.
    from tempfile import NamedTemporaryFile
    with NamedTemporaryFile(dir="scene", suffix=".xml", delete=False) as tmp:
        tree.write(tmp)
    Path(tmp.name).replace("scene/dispatch.xml")
from sim_harness.vehicles import resolve
import os
vehicle = resolve(os.getenv("ALAMIN_VEHICLE","haul_tipper"), os.getenv("ALAMIN_BACKEND","mujoco"))
m = mj.MjModel.from_xml_path(str(vehicle.source_asset("scene",adapter="usd_from_mjcf" if vehicle.backend=="isaac" else "mjcf")))
d = mj.MjData(m)
soil = np.array([m.body(b.get("name")).id for b in soil_nodes])
mass = m.body_mass[soil]
ids = [
    m.body("loading_excavator_" + s).mocapid[0]
    for s in ("base", "house", "boom", "stick", "bucket")
]
origin = d.mocap_pos[ids[0]].copy()
spec = read("excavator.json")
trace = read("scripted-trace.json")
knots = np.array(
    [
        [
            e[k]
            for k in (
                "time_s",
                "slew_rad",
                "pin_radius_m",
                "pin_world_z_m",
                "bucket_pitch_rad",
            )
        ]
        for e in trace
    ]
)


def set_excavator(elapsed):
    # After the deposit, withdraw and swing clear of the departing bed.
    k = np.clip(np.searchsorted(knots[:, 0], elapsed) - 1, 0, len(knots) - 2)
    a, b = knots[k : k + 2]
    u = np.clip((elapsed - a[0]) / (b[0] - a[0]), 0, 1)
    u = u * u * (3 - 2 * u)
    slew, r, z, pitch = (a + (b - a) * u)[1:]
    if elapsed > 20:
        u = min(1, (elapsed - 20) / 2)
        u = u * u * (3 - 2 * u)
        z += u * 0.65
        r -= u * 0.6
        slew += u * 0.7
    rz = R.from_euler("z", slew)
    house = origin + [0, 0, spec["turret_z"]]
    foot = house + rz.apply(spec["foot"])
    dx = r - spec["foot"][0]
    dz = z - foot[2]
    l, h = spec["boom_len"], spec["stick_len"]
    elbow = np.arccos(np.clip((dx * dx + dz * dz - l * l - h * h) / (2 * l * h), -1, 1))
    boom = np.arctan2(-dz, dx) - np.arctan2(h * np.sin(elbow), l + h * np.cos(elbow))
    rb = rz * R.from_euler("y", boom)
    rs = rz * R.from_euler("y", boom + elbow)
    stick = foot + rb.apply([l, 0, 0])
    pin = stick + rs.apply([h, 0, 0])
    d.mocap_pos[ids[1:]] = [house, foot, stick, pin]
    d.mocap_quat[ids[1:]] = [
        quat(x) for x in (rz, rb, rs, rz * R.from_euler("y", pitch))
    ]


bed = m.body(vehicle.definition["links"]["bed"]).id


def bed_contains(points):
    local = (points - d.xpos[bed]) @ d.xmat[bed].reshape(3, 3)
    lo, hi = vehicle.definition["bed_bounds_m"]
    return np.all((local > lo) & (local < hi), axis=1)


def in_bed():
    return bed_contains(d.xpos[soil])


def weighed(mask):
    return round(float(mass[mask].sum()), 2)


qa = m.joint("chassis_motion").qposadr[0]
va = m.joint("chassis_motion").dofadr[0]
hinge = m.joint(vehicle.definition["actuators"]["bed"]).qposadr[0]
gate = m.joint(vehicle.definition["actuators"]["tailgate"]).qposadr[0]
samples = []
qs = []
mp = []
mq = []
times_saved = []
max_angle = 0.0
max_gate = 0.0
mj.mj_forward(m, d)
initial = d.xpos[soil].copy()
opening_motion = np.zeros(len(soil))
loaded = None
before_tip = None


def ramp(t):
    u = np.clip(t / 5, 0, 1)
    return u * u * (3 - 2 * u)


if __name__ == "__main__":
    for i, t in enumerate(times[:-1]):
        d.qpos[qa : qa + 7] = [*positions[i], *quats[i]]
        d.qvel[va : va + 6] = [*velocity[i], *omega[i]]
        set_excavator(t - load_start)
        lift = ramp(t - raise_time) if t < lower_time else 1 - ramp(t - lower_time)
        d.ctrl[:] = [0.99 * lift, 2.3 * lift]
        mj.mj_step(m, d)
        if t < 1.3:
            opening_motion = np.maximum(
                opening_motion, np.linalg.norm(d.xpos[soil] - initial, axis=1)
            )
        if loaded is None and t >= load_start + 20:
            loaded = in_bed()
            print("loaded", weighed(loaded), weighed(loaded & mound), flush=True)
        if before_tip is None and t >= raise_time:
            before_tip = in_bed()
            print("at pad", weighed(before_tip), flush=True)
        max_angle = max(max_angle, float(d.qpos[hinge]))
        max_gate = max(max_gate, float(d.qpos[gate]))
        if i % 25 == 0:
            samples.append(
                [
                    round(float(t), 3),
                    *xy[i].tolist(),
                    float(d.qpos[hinge]),
                    float(d.qpos[gate]),
                    weighed(in_bed()),
                ]
            )
        # 12.5 Hz RGB exterior, alternate archive sampled separately at 5 Hz.
        if i % 10 == 0 or i % 25 == 0:
            qs.append(d.qpos.astype("f4"))
            mp.append(d.mocap_pos.copy())
            mq.append(d.mocap_quat.copy())
            times_saved.append(i)
        if i % 625 == 0:
            print("physics", round(float(t), 1), samples[-1][-1], flush=True)
    parts = d.xpos[soil]
    onboard = in_bed()
    on_pad = (
        (np.abs(parts[:, :2] - field["pad"]) <= field["pad_half"]).all(1)
        & (parts[:, 2] - height(parts[:, :2]) < 2)
        & ~onboard
    )
    cargo = loaded | (~mound)
    park_error = float(np.linalg.norm(xy[-1] - field["park"]))
    result = dict(
        replay="Recorded Rhizome planner chassis route, new granular dynamics and articulated hoist",
        duration_s=round(float(d.time), 2),
        initial_preload_kg=weighed(~mound),
        scooped_into_bed_kg=weighed(loaded & mound),
        pickup_total_kg=weighed(loaded),
        arrived_at_pad_kg=weighed(before_tip & cargo),
        on_pad_kg=weighed(on_pad & cargo),
        on_pad_from_scoop_kg=weighed(on_pad & cargo & mound),
        on_pad_from_preload_kg=weighed(on_pad & ~mound),
        remaining_in_bed_kg=weighed(onboard & cargo),
        off_pad_and_out_of_bed_kg=weighed(cargo & ~on_pad & ~onboard),
        park_error_m=park_error,
        max_hoist_deg=float(np.degrees(max_angle)),
        max_gate_deg=float(np.degrees(max_gate)),
        final_hoist_deg=float(np.degrees(d.qpos[hinge])),
        max_initial_mound_motion_mm=float(opening_motion[mound].max() * 1000),
        warnings=d.warning.number.tolist(),
    )
    write("result.json", result)
    write("metrics.json", samples)
    print(result, flush=True)
    np.savez_compressed(
        "playback.npz", steps=times_saved, qpos=qs, mocap_pos=mp, mocap_quat=mq, dt=dt
    )
    write(
        "replay-events.json",
        [dict(source=e, replay_end_s=replay_time(e["time"])) for e in events],
    )
