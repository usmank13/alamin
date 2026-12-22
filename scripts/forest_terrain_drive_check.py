"""Exercise straight transit, pivot staging and low-rate turns on the archived forest terrain."""

import argparse, json, math, time
from pathlib import Path
import numpy as np, mujoco as mj
from scene_pipeline.agriculture import compose_robot
from scene_pipeline.agriculture_drive import wheel_targets

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("robot", type=Path)
parser.add_argument("field", type=Path)
parser.add_argument("mode", choices=("open", "closed", "turn"))
args = parser.parse_args()
field, robot = args.field, args.robot
p = json.loads((robot / "robot_profile.json").read_text())
gen = json.loads((field / "generation.json").read_text())
_, m, d = compose_robot(
    mj.MjSpec.from_zip(str(field / "environment.mjz")),
    mj.MjSpec.from_zip(str(robot / "robot.mjz")),
    p,
    gen["spawn"],
    np.array([[-20, -16], [20, 16]]),
)
mot = [m.actuator("element/" + w["id"]).id for w in p["wheels"]]
ch = m.body("element/chassis").id
drum = m.actuator("element/drum").id


def state():
    return d.xpos[ch, :2].copy(), math.atan2(d.xmat[ch, 3], d.xmat[ch, 0])


def cmd(v, w, sec, cut):
    d.ctrl[mot] = wheel_targets(p, v, w)[0]
    d.ctrl[drum] = 36 if cut else 0
    mj.mj_step(m, d, nstep=round(sec / m.opt.timestep))


def turn(goal):
    for i in range(800):
        xy, h = state()
        e = math.atan2(math.sin(goal - h), math.cos(goal - h))
        if abs(e) < math.radians(2):
            break
        cmd(0, max(-0.5, min(0.5, 1.8 * e)), 0.02, False)
    cmd(0, 0, 0.5, False)
    return [round(i * 0.02, 2), round(math.degrees(state()[1] - goal), 2)]


cmd(0, 0, 0.5, False)
start, h = state()
turns = []
if args.mode == "turn":
    for angle in [1.57, 0, -1.57, 0, 0.072, 0]:
        turns.append(turn(angle))
    cmd(0, 0, 1.0, False)
    start, h = state()
points = []
for i in range(1600):
    xy, h = state()
    if xy[0] >= start[0] + 8:
        break
    if args.mode == "open":
        yaw = 0.0
    else:
        target = np.array([xy[0] + 0.8, start[1]])
        desired = math.atan2(target[1] - xy[1], target[0] - xy[0])
        error = math.atan2(math.sin(desired - h), math.cos(desired - h))
        yaw = max(-0.45, min(0.45, 1.5 * error))
    cmd(0.48, yaw, 0.02, True)
    points.append([*xy, h])
end, h = state()
cmd(0, 0, 3, False)
pts = np.array(points)
report = dict(
    mode=args.mode,
    source="MuJoCo measured chassis pose, scripted twist diagnostic on actual archived terrain",
    start=start.tolist(),
    driven=(end - start).tolist(),
    peak_y=float(np.abs(pts[:, 1] - start[1]).max()),
    rms_y=float(np.mean((pts[:, 1] - start[1]) ** 2) ** 0.5),
    peak_yaw_deg=float(np.rad2deg(np.abs(pts[:, 2]).max())),
    time_s=i * 0.02,
    settle_drift=(state()[0] - end).tolist(),
    turns=turns,
    warnings=d.warning.number.tolist(),
)
(robot / f"forest_drive_{args.mode}.json").write_text(
    json.dumps(report, indent=2) + "\n"
)
print(json.dumps(report))
if (
    report["driven"][0] < 7.99
    or report["peak_y"] > 0.10
    or any(d.warning.number)
    or any(abs(t[1]) > 3 or t[0] > 6 for t in turns)
):
    raise ValueError("Forest drive acceptance failed")
