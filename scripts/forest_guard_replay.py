"""Replay recorded camera poses through native grid envelope widths without feeding labels to navigation."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from forest_nav_grid import ForestNavGrid
from forest_treatment import Treatment


def replay(run, out, start, end, capture=None):
    cfg = json.loads((run / "mission_config.json").read_text())
    profile = json.loads((Path(cfg["robot"]) / "robot_profile.json").read_text())
    traj = np.load(run / "trajectory.npz")
    tt = traj["t"]
    q = traj["qpos"]
    stamps = [
        json.loads(s)["t"] for s in (run / "obstacles.jsonl").read_text().splitlines()
    ]
    probes = [
        (0.0, 0.75),
        (0.20, 0.75),
        (0.30, 0.75),
        (0.40, 0.75),
        (0.45, 0.75),
        (0.50, 0.75),
        (0.60, 0.75),
    ]
    m = mj.MjSpec.from_zip(str(run / "scene.mjz")).compile()
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    field = Treatment(m, d, Path(cfg["field"]), prefix="element/")
    events = json.loads((run / "treatment_events.json").read_text())
    cams = [m.camera("element/" + n).id for n in cfg["model_camera_names"][:4]]
    robot = m.body("element/chassis").id
    grid = ForestNavGrid(
        profile,
        lateral_standoff_m=(
            float(
                json.loads((run / "grid_provenance.json").read_text()).get(
                    "lateral_standoff_m", 0
                )
            )
            if capture
            else 0.0
        ),
    )
    h, w = 192, 256
    opt = mj.MjvOption()
    opt.geomgroup[3:] = 0
    K = []
    for c in cams:
        f = 0.5 * h / np.tan(0.5 * np.deg2rad(m.cam_fovy[c]))
        K.append([[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1]])
    rows = []
    with mj.Renderer(m, h, w, max_geom=30000) as render:
        last = None
        for t in stamps:
            if t < start or t > end:
                continue
            i = max(0, min(len(tt) - 2, np.searchsorted(tt, t, side="right") - 1))
            vel = np.zeros(m.nv)
            mj.mj_differentiatePos(m, vel, tt[i + 1] - tt[i], q[i], q[i + 1])
            d.qpos[:] = q[i]
            mj.mj_integratePos(m, d.qpos, vel, float(t - tt[i]))
            # Scene replay owns physical visibility. Grid only receives the rendered camera arrays below.
            field.apply_cleared(
                [
                    e["id"]
                    for e in events
                    if e["type"] == "cut" and e["t"] <= t + 0.000001
                ],
                d,
            )
            mj.mj_forward(m, d)
            rgb = []
            depth = []
            for c in cams:
                render.disable_depth_rendering()
                render.update_scene(d, c, scene_option=opt)
                rgb.append(render.render().copy())
                render.enable_depth_rendering()
                render.update_scene(d, c, scene_option=opt)
                depth.append(render.render().copy())
            rot = d.xmat[robot].reshape(3, 3)
            pos = d.xpos[robot].copy()
            speed = float(vel[:3] @ rot[:, 0])
            grid.post.set_zones_(grid.provenance["zones"])
            base = grid.update(
                rgb,
                depth,
                K,
                d.cam_xmat[cams].reshape(-1, 3, 3) @ np.diag([1, -1, -1]),
                d.cam_xpos[cams],
                rot,
                pos,
                speed,
            )
            if capture is not None:
                capture(t, grid, pos, rot)
                continue
            row = dict(t=t, baseline=base["blocked"], speed=speed, variants={})
            with grid.torch.inference_mode():

                def ten(v):
                    return grid.torch.as_tensor(
                        np.ascontiguousarray(v, dtype=np.float32), device=grid.device
                    )

                gp = pos + rot @ grid.center
                for pad, height in probes:
                    half = 0.5 * (grid.bounds[1, 1] - grid.bounds[0, 1]) + pad
                    grid.post.set_zones_([[-float(half), float(half), height]])
                    pred = grid.post.decide_(
                        ten(rot.T),
                        ten(-rot.T @ gp),
                        ten(np.zeros((8, 2))),
                        ten([speed]),
                    )
                    idx = 0 if speed >= -0.03 else 1
                    near = pred.nearest_xyz[idx].tolist()
                    if pred.stop[idx]:
                        near[0] += grid.center[0]
                    row["variants"][f"{pad}/{height}"] = dict(
                        stop=bool(pred.stop[idx]),
                        nearest=near,
                        cells=int(pred.violations[idx]),
                    )
            rows.append(row)
    if capture is not None:
        return
    out.write_text(json.dumps(rows))
    for k in rows[-1]["variants"]:
        hits = [round(r["t"], 2) for r in rows if r["variants"][k]["stop"]]
        print(
            k,
            len(hits),
            "final approach",
            [x for x in hits if x >= 116][:20],
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--start", type=float, default=0)
    p.add_argument("--end", type=float, default=125)
    args = p.parse_args()
    replay(args.run, args.out, args.start, args.end)
