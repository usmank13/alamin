"""Matched parked, straight-haul and tipping test using the live truck dynamics."""

import sys
import json
from pathlib import Path
import numpy as np
from mixed_sim import core
from isaac_truck import IsaacTruck

TUNED = json.loads(Path(__file__).with_name("rock_material.json").read_text())
if __name__ == "__main__":
    out = Path(sys.argv[2])
    t = IsaacTruck(
        out,
        None,
        rock_contact=TUNED if sys.argv[1] != "stock" else None,
        coupling_stride=1 if sys.argv[1] in ("synced", "gentle") else 2,
        soft_start=sys.argv[1] == "gentle",
    )
    preload = ~core.mound

    def local():
        return (
            (t.d.xpos[core.soil] - t.d.xpos[t.bed]) @ t.d.xmat[t.bed].reshape(3, 3)
        )[preload]

    result = {}
    for name, speed, duration in [
        ("parked", 0.0, 2.0),
        ("haul", 1.0, 4.0),
        ("stopped", 0.0, 2.0),
    ]:
        xyz = []
        for i in range(round(duration / core.dt)):
            t.step(speed)
            xyz.append(local())
        xyz = np.array(xyz)
        wiggle = np.linalg.norm(np.diff(xyz, 2, axis=0), axis=2) * 1000
        result[name] = dict(
            p95_second_difference_mm=float(np.percentile(wiggle, 95)),
            p95_travel_mm=float(
                np.percentile(np.linalg.norm(xyz[-1] - xyz[0], axis=1) * 1000, 95)
            ),
            in_bed_kg=core.weighed(preload & core.in_bed()),
        )
    t.n = 1
    t.set_hoist("raise")
    result["after_tip_kg"] = core.weighed(preload & core.in_bed())
    result["preload_kg"] = core.weighed(preload)
    out.write_text(json.dumps(result, indent=2))
