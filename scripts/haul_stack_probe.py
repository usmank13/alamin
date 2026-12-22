"""Scripted probes of the dump truck on the Rhizome stack (no agent, no model).

    python scripts/haul_stack_probe.py OUT [--seed N] [--legs "x,y[,r];x,y ..."] [--oracle]

Starts `haul-t2-stack` for one seed, drives the legs as pushed waypoints (`r` after a point:
in reverse) and writes OUT/probe.json: for each leg how it ended, the truck's own state
(pose from /odom, the stack's block and hold flags, grid clearances), the simulator's true
pose beside it, and the simulator's pace (timing.jsonl). `--oracle` runs the task's scripted
reference and its score instead.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))


def main():
    from agent_evals import spec
    from agent_evals.tasks.haul_isaac import HaulStack

    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--legs", default="")
    parser.add_argument("--oracle", action="store_true")
    parser.add_argument("--settle", type=float, default=20.0, help="seconds to let the grid warm before the first leg")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    task = HaulStack(args.out.resolve(), args.seed, **spec.load("haul-t2-stack").sim["params"])
    report = dict(seed=args.seed, legs=[])
    try:
        time.sleep(args.settle)
        report["start"] = dict(state=task.stack.rpc("state"), truth=task.stack.truth())
        frames, _ = task.stack.snapshot()
        from PIL import Image
        import numpy as np

        for name, (rgb, depth) in frames.items():  # what each camera sees before anything moves
            Image.fromarray(rgb).save(args.out / f"start-{name}.jpg", quality=85)
            seen = depth[np.isfinite(depth) & (depth > 0)]
            report.setdefault("start_depth_m", {})[name] = dict(
                min=round(float(seen.min()), 2), median=round(float(np.median(seen)), 2)) if seen.size else None
        if args.oracle:
            report["reply"] = task.solve()
            report["score"] = task.score()
            report["milestones"] = sorted(task.milestones.reached)
            report["safety"] = task.safety
        for leg in [l for l in args.legs.split(";") if l.strip()]:
            parts = leg.split(",")
            x, y, reverse = float(parts[0]), float(parts[1]), len(parts) > 2
            began = time.time()
            state = task.stack.rpc("drive", points=[[x, y]], reverse=reverse)
            t, tx, ty, tyaw = task.stack.truth()
            report["legs"].append(dict(goal=[x, y], reverse=reverse, wall_s=round(time.time() - began, 1), state=state,
                                       truth=dict(sim_s=t, xy=[round(tx, 2), round(ty, 2)],
                                                  heading_deg=round(math.degrees(tyaw), 1))))
            print(json.dumps(report["legs"][-1]), flush=True)
        timing = task.stack.dir / "timing.jsonl"
        if timing.exists():
            report["timing"] = [json.loads(l) for l in timing.read_text().splitlines() if l.strip()]
    finally:
        (args.out / "probe.json").write_text(json.dumps(report, indent=2, default=float) + "\n")
        task.close()
    print(json.dumps({k: report[k] for k in report if k not in ("timing",)}, default=float)[:3000])


if __name__ == "__main__":
    main()
