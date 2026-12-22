"""Exercise the forest carrier's four RGB-D views against known MuJoCo obstacles."""

import argparse
import json
from pathlib import Path
import numpy as np
import mujoco as mj
from forest_nav_grid import ForestNavGrid


def check(robot, lateral_standoff_m=0.0):
    p = json.loads((robot / "robot_profile.json").read_text())
    results = {}
    grid = ForestNavGrid(p, lateral_standoff_m=lateral_standoff_m)
    cases = dict(
        clear=None,
        front=(2.98, 0.0, 1.1),
        rear=(-2.0, 0.0, 1.1),
        low_brush=(2.98, 0.0, 0.23),
        flank=(2.4, 1.15, 1.1),
        beside_front=(2.98, 1.39, 1.1),
    )
    for label, xyz in cases.items():
        spec = mj.MjSpec.from_zip(str(robot / "robot.mjz"))
        spec.worldbody.add_geom(type=mj.mjtGeom.mjGEOM_PLANE, size=[20, 20, 0.1])
        if xyz:
            spec.worldbody.add_geom(
                type=mj.mjtGeom.mjGEOM_BOX, pos=xyz, size=[0.15, 0.22, xyz[-1]]
            )
        m = spec.compile()
        d = mj.MjData(m)
        d.qpos[2] = p["root_ground_height_m"]
        mj.mj_forward(m, d)
        grid.post.reset()
        grid.frames = 0
        rgb = []
        depth = []
        K = []
        cr = []
        cp = []
        opts = mj.MjvOption()
        opts.geomgroup[3:] = 0
        with mj.Renderer(m, 240, 320) as r:
            for n in ("nav_front", "nav_rear", "nav_left", "nav_right"):
                cid = m.camera(n).id
                r.disable_depth_rendering()
                r.update_scene(d, cid, scene_option=opts)
                rgb.append(r.render().copy())
                r.enable_depth_rendering()
                r.update_scene(d, cid, scene_option=opts)
                depth.append(r.render().copy())
                f = 120 / np.tan(np.deg2rad(m.cam_fovy[cid] / 2))
                K.append([[f, 0, 159.5], [0, f, 119.5], [0, 0, 1]])
                cr.append(d.cam_xmat[cid].reshape(3, 3) @ np.diag([1, -1, -1]))
                cp.append(d.cam_xpos[cid].copy())
        for _ in range(6):
            result = grid.update(
                rgb, depth, K, cr, cp, np.eye(3), d.xpos[m.body("chassis").id], 0.3
            )
        results[label] = result
    print(json.dumps(results, indent=2))
    assert all(
        r["forward_observed"]
        and r["reverse_observed"]
        and r["left_observed"]
        and r["right_observed"]
        for r in results.values()
    )
    assert not results["clear"]["blocked"] and not results["clear"]["reverse_blocked"]
    assert results["front"]["blocked"] and not results["front"]["reverse_blocked"]
    assert results["rear"]["reverse_blocked"] and not results["rear"]["blocked"]
    assert not results["low_brush"]["blocked"]
    assert results["flank"]["pivot_left_blocked"]
    if lateral_standoff_m == 0:
        assert not results["beside_front"]["blocked"]
    elif lateral_standoff_m >= 0.4:
        assert results["beside_front"]["blocked"]
    return results


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("robot", type=Path)
    a.add_argument("--output", type=Path)
    a.add_argument("--lateral-standoff-m", type=float, default=0.0)
    args = a.parse_args()
    report = check(args.robot, args.lateral_standoff_m)
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n")
