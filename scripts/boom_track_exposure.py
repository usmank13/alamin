"""Find plant roots swept by the track width along a recorded pass."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np


def audit(run, field):
    model = mj.MjSpec.from_zip(str(run / "scene.mjz")).compile()
    data = mj.MjData(model)
    chassis = model.body("element/chassis").id
    profile = json.loads((run / "robot_profile.json").read_text())
    manifest = json.loads((field / "manifest.json").read_text())
    roots = {n: p for n, p in manifest["instances"].items() if p.get("root_geom")}
    coordinates = np.asarray([p["position_m"][:2] for p in roots.values()])
    radius = manifest["field_geometry"]["root_radius_m"]
    paths = np.load(run / "trace.npz")
    hit = np.zeros(len(roots), dtype=bool)
    previous = None
    # Sweep every roller centre between successive samples. A centreline segment
    # buffered by its half width approximates a track's planar footprint.
    wheels = profile["wheels"]
    wheel_ids = [
        model.jnt_bodyid[
            model.actuator_trnid[model.actuator("element/" + w["id"]).id, 0]
        ]
        for w in wheels
    ]
    half_widths = np.array([w["half_width_m"] for w in wheels])
    for qpos in paths["qpos"]:
        data.qpos[:] = qpos
        mj.mj_kinematics(model, data)
        positions = data.xpos[wheel_ids, :2].copy()
        if previous is not None:
            for start, end, width in zip(previous, positions, half_widths):
                d = end - start
                offset = coordinates - start
                fraction = np.clip(offset @ d / max(d @ d, 1.0e-16), 0, 1)
                distance = np.linalg.norm(offset - fraction[:, None] * d, axis=1)
                hit |= distance <= width + radius
        previous = positions
    ids = {
        c: [n for (n, p), h in zip(roots.items(), hit) if h and p["category"] == c]
        for c in ("crop", "weed")
    }
    return dict(
        method="Planar distance from each root centre to each roller centre path in sampled MuJoCo state, allowing for track half width and root radius. A geometric overlap is an exposure estimate.",
        counts={k: len(v) for k, v in ids.items()},
        plant_ids=ids,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("field", type=Path)
    args = parser.parse_args()
    result = audit(args.run, args.field)
    (args.run / "track_exposure.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result["counts"])
