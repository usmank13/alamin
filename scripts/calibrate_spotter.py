"""Estimate the centered 90% discharge envelope from a separate instrumented tip test."""

import argparse, json, math
from pathlib import Path
import numpy as np


def calibrate(run):
    read = lambda key: json.loads((run / key).read_text())
    events = read("events.json")
    raise_event = next(
        e for e in events if e["op"] == "set_hoist" and e["args"]["action"] == "raise"
    )
    track = np.array(read("trajectory.json"))
    _, x, y, yaw, _ = track[np.argmin(abs(track[:, 0] - raise_event["time"]))]
    cargo = np.array(read("cargo.json"))[:, :2]
    relative = cargo - [x, y]
    aft = relative @ [-math.cos(yaw), -math.sin(yaw)]
    lat = relative @ [-math.sin(yaw), math.cos(yaw)]
    # A 2.5% tail cutoff per marginal axis leaves at least 90% jointly.
    bounds = np.array(
        [*np.quantile(aft, [0.025, 0.975]), *np.quantile(lat, [0.025, 0.975])]
    )
    return {
        "envelope": np.round(bounds, 2).tolist(),
        "sample_size": len(cargo),
        "calibration_pose": [x, y, yaw],
        "source": "Separate full-load stationary tip, signed offsets in meters from chassis center, longitudinal aft then lateral left",
        "material": "180 x 5 kg aggregate",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.write_text(json.dumps(calibrate(a.run), indent=2))
