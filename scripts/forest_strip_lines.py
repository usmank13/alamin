#!/usr/bin/env python3
"""Where a forest-t2 run's strips were cut against where they were asked: the drum's true
lateral error and the chassis' true heading error at the start of each cut leg and along it.

    python scripts/forest_strip_lines.py RUN_DIR [--json]

From the simulator's own records only (stack/drum.jsonl, stack/articulation.jsonl), the
tool controller's leg log (stack/strip-legs.jsonl: when each cut leg began and ended) and
the task's list of strips asked. Analysis: nothing here reaches an agent. A run from before
the leg log existed is read by its last pass over the strip's extent.
"""

import json
import math
import sys
from pathlib import Path


def _rows(path, every=1):
    out = []
    if not Path(path).exists():
        return out
    for k, line in enumerate(Path(path).open()):
        if k % every:
            continue
        try:
            out.append(json.loads(line))
        except ValueError:
            pass  # a half-written last line
    return out


def lines(run):
    run = Path(run)
    audit = _rows(run / "odometry-audit.jsonl")
    result = run / "sim-result.json"
    strips = json.loads(result.read_text())["task"]["strips"] if result.exists() \
        else json.loads((run / "strips.json").read_text())
    drum = _rows(run / "stack/drum.jsonl")
    legs = _rows(run / "stack/strip-legs.jsonl")
    chassis = []
    for r in _rows(run / "stack/articulation.jsonl", 5):
        w, x, y, z = r["quat_wxyz"]
        chassis.append((r["simulation_s"], r["xyz"][0], r["xyz"][1],
                        math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))))
    times = [c[0] for c in chassis]

    def body(t):
        import bisect

        return chassis[min(bisect.bisect_left(times, t), len(chassis) - 1)]

    t0 = audit[0]["stack"]["sim_s"] - audit[0]["t"]  # mission time's zero, in simulated time
    calls = [a for a in audit if a["tool"] == "treat_strip"]
    ends = [a["t"] for a in audit]
    out = []
    for k, s in enumerate(strips):
        sign = 1 if s["end_x"] > s["start_x"] else -1
        want = 0.0 if sign == 1 else math.pi
        row = dict(y_m=s["y_m"], start_x=round(s["start_x"], 2), end_x=round(s["end_x"], 2), status=s["status"])
        if legs:
            leg = legs[k]
            row["staging"] = leg.get("staging")
            cut = [d for d in drum if leg["cut_from_sim_s"] is not None
                   and leg["cut_from_sim_s"] <= d["t"] <= leg["cut_to_sim_s"]]
        else:
            call = min(calls, key=lambda a: abs(a["t"] - s["t"]))
            i = audit.index(call)
            window = [d for d in drum if (ends[i - 1] if i else 0.0) + t0 <= d["t"] <= call["t"] + t0]
            # The last pass: back from the end for as long as the drum only advances.
            j, reach = len(window) - 1, math.inf
            while j > 0 and sign * window[j - 1]["pos"][0] <= reach + 0.03:
                j -= 1
                reach = min(reach, sign * window[j]["pos"][0])
            lo, hi = sorted((s["start_x"], s["end_x"]))
            cut = [d for d in window[j:] if lo <= d["pos"][0] <= hi] if s["status"] == "arrived" else []
        if cut:
            lateral = [d["pos"][1] - s["y_m"] for d in cut]
            heading = [math.degrees(math.atan2(math.sin(body(d["t"])[3] - want), math.cos(body(d["t"])[3] - want)))
                       for d in cut]
            row.update(leg_m=round(abs(cut[-1]["pos"][0] - cut[0]["pos"][0]), 2),
                       start_chassis_lateral_m=round(body(cut[0]["t"])[2] - s["y_m"], 3),
                       start_drum_lateral_m=round(lateral[0], 3), start_heading_deg=round(heading[0], 2),
                       drum_lateral_max_m=round(max(map(abs, lateral)), 3),
                       drum_lateral_mean_abs_m=round(sum(map(abs, lateral)) / len(lateral), 3),
                       end_drum_lateral_m=round(lateral[-1], 3), heading_max_deg=round(max(map(abs, heading)), 2),
                       drum_on_share=round(sum(bool(d["on"]) for d in cut) / len(cut), 2))
        out.append(row)
    return out


KEYS = ["y_m", "start_x", "end_x", "status", "leg_m", "start_chassis_lateral_m", "start_drum_lateral_m",
        "start_heading_deg", "drum_lateral_max_m", "drum_lateral_mean_abs_m", "end_drum_lateral_m", "heading_max_deg",
        "drum_on_share"]


def table(rows):
    return "\n".join([" | ".join(KEYS)] + [" | ".join(str(r.get(k, "")) for k in KEYS) for r in rows])


if __name__ == "__main__":
    found = lines(sys.argv[1])
    print(json.dumps(found, indent=1) if "--json" in sys.argv else table(found))
