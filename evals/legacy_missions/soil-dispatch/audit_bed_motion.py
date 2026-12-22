"""Measure preloaded rocks in the moving bed frame before the first tip."""
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

model = mujoco.MjModel.from_xml_path("scene/dispatch.xml")
data = mujoco.MjData(model)
profile = json.loads(Path("vehicle.json").read_text())
bed = model.body(profile["links"]["bed"]).id
hoist = model.joint(profile["actuators"]["bed"]).qposadr[0]
bodies = [
    model.body(b.get("name")).id
    for b in ET.parse("scene/dispatch.xml").findall("worldbody/body")
    if b.get("name", "").startswith("parcel")
    and not b.find("geom").get("mesh", "").startswith("mound")
]
with np.load("playback.npz") as p:
    states = p["qpos"]
    times = p["steps"] * float(p["dt"])
raised = np.flatnonzero(np.abs(states[:, hoist]) > np.deg2rad(1))
stop = int(raised[0]) if raised.size else len(states)
rotations = []
positions = []
origin = []
for state in states[:stop]:
    data.qpos[:] = state
    mujoco.mj_kinematics(model, data)
    positions.append((data.xpos[bodies] - data.xpos[bed]) @ data.xmat[bed].reshape(3, 3))
    rotations.append(data.xmat[bed].reshape(3, 3).copy())
    origin.append(data.xpos[bed].copy())
positions = np.asarray(positions)
report = {"preloaded_rock_count": len(bodies), "samples_before_tip": stop}
if stop >= 2:
    lo, hi = np.asarray(profile.get("bed_bounds_m", [[-.1,-1.66,-.05],[6.7,1.66,2]]))
    inside = np.all((positions >= lo) & (positions <= hi), axis=2)
    masses = model.body_mass[bodies]
    report["minimum_preload_retained_pct"] = round(float((inside @ masses).min() / masses.sum() * 100), 3)
    elapsed = np.diff(times[:stop])
    moving = np.linalg.norm(np.diff(origin, axis=0), axis=1) > .05 * elapsed
    if moving.any():
        drifts = np.linalg.norm(np.diff(positions, axis=0)[moving], axis=2)
        report["p95_rock_speed_relative_to_moving_bed_mm_s"] = round(float(np.percentile(drifts / elapsed[moving,None], 95) * 1000), 2)
        with np.load("soil-playback.npz") as replay, np.load("scene/mixed-seeds.npz") as seeds:
            world = replay["pos"]
            pre = ~seeds["mound"]
            if len(world) != len(states):
                raise ValueError("Soil and chassis replay times differ")
            speeds = []
            previous = None
            for i in range(stop):
                local = (world[i,pre] - origin[i]) @ rotations[i]
                if i and moving[i-1]:
                    speeds.append(np.linalg.norm(local - previous, axis=1) / elapsed[i-1])
                previous = local
            report["p95_dirt_speed_relative_to_moving_bed_mm_s"] = round(
                float(np.percentile(speeds, 95)) * 1000, 2)
Path("bed-motion.json").write_text(json.dumps(report, indent=2))
