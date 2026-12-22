"""Exercise the deployed carrier through the same drivetrain and rotor controls as a mission."""

import argparse
from pathlib import Path
import json
import numpy as np, mujoco as mj
from scene_pipeline.agriculture import compose_robot
from scene_pipeline.agriculture_drive import wheel_targets
from PIL import Image

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("robot", type=Path)
root = parser.parse_args().robot
p = json.loads((root / "robot_profile.json").read_text())
field = mj.MjSpec.from_string(
    '<mujoco><option integrator="implicitfast"/><worldbody><light pos="-1 -3 5" type="directional" dir=".2 .3 -1" diffuse=".8 .8 .8"/><light pos="2 3 5" type="directional" dir="-.1 -.2 -1" diffuse=".4 .4 .4"/><geom name="terrain" type="plane" size="60 60 .1" rgba=".31 .30 .23 1"/></worldbody></mujoco>'
)
_, m, d = compose_robot(
    field,
    mj.MjSpec.from_zip(str(root / "robot.mjz")),
    p,
    {},
    np.array([[-10, -10], [10, 10]]),
)
drive = [m.actuator("element/" + w["id"]).id for w in p["wheels"]]
rotor = m.actuator("element/drum").id
rj = m.joint("element/drum").dofadr[0]
ch = m.body("element/chassis").id


def pose():
    return np.array([*d.xpos[ch, :2], np.arctan2(d.xmat[ch, 3], d.xmat[ch, 0])])


mj.mj_step(m, d, nstep=300)
records = []
for v, w, h, sec in [
    (0.6, 0, 36, 4.0),
    (0, 0.4, 36, 3.0),
    (0.35, -0.20, 36, 4.0),
    (0, 0, 0, 4.0),
]:
    start = pose()
    d.ctrl[drive] = wheel_targets(p, v, w)[0]
    d.ctrl[rotor] = h
    mj.mj_step(m, d, nstep=round(sec / 0.002))
    dif = pose() - start
    records.append(
        dict(
            command=[v, w, h],
            duration=sec,
            xy_m=dif[:2].tolist(),
            yaw_deg=float(np.rad2deg(np.arctan2(np.sin(dif[2]), np.cos(dif[2])))),
            actual_rotor_rad_s=float(d.qvel[rj]),
            speed_m_s=float(np.linalg.norm(d.qvel[:2])),
        )
    )
print(records, d.warning.number, d.ncon, flush=True)
if not (
    2.0 < records[0]["xy_m"][0] < 2.5
    and records[1]["yaw_deg"] > 45
    and records[2]["yaw_deg"] < -25
    and records[-1]["speed_m_s"] < 0.035
    and abs(records[-1]["actual_rotor_rad_s"]) < 0.05
    and all(r["actual_rotor_rad_s"] > 32 for r in records[:3])
    and not any(d.warning.number)
):
    raise RuntimeError("Carrier dynamics acceptance failed")
out = dict(
    segments=records,
    warnings=d.warning.number.tolist(),
    min_cutter_to_ground_m=float(d.site("element/cutter_center").xpos[2] - 0.185),
)
(root / "verification.json").write_text(json.dumps(out, indent=2))
m.vis.global_.offwidth = 960
m.vis.global_.offheight = 600
opt = mj.MjvOption()
opt.geomgroup[3:] = 0
cam = mj.MjvCamera()
cam.lookat[:] = d.xpos[ch] + [0.1, 0, 0.24]
cam.elevation = -17
cam.azimuth = 143 + np.rad2deg(pose()[2])
cam.distance = 6.15
with mj.Renderer(m, 600, 960, max_geom=5000) as r:
    r.update_scene(d, camera=cam, scene_option=opt)
    Image.fromarray(r.render()).save(root / "carrier.jpg")
