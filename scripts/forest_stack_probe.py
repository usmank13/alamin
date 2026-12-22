#!/usr/bin/env python3
"""Scripted probes of the forest carrier through the whole Rhizome stack in Isaac. No agent, no model.

    PYTHONPATH=src python scripts/forest_stack_probe.py OUT SCENARIO [--seed N] [--no-reflex]

The stack is the task's own (agent_evals.tasks.forest_isaac.Stack, evals/tasks/forest-t2
parameters); the probe talks to the machine's tool controller as the task's tools do and
then reads the simulator's truth to judge what happened.

Scenarios:
  motion     a pivot at a constant rate, turns to a heading, a straight leg, a reverse leg and
             an arc: commanded against achieved speed and yaw rate, odometry against the simulator
  approach   drive straight at a retained object (--target tree|rock, --index K among the
             seed's objects of that kind): where it stopped, what held it, any contact
  pivot      stop beside a retained object (1.6 m to its side, clear of the forward sweep) and
             turn on the spot towards it, then away: the tool controller's pivot guard
  strip      one treat_strip (--y, --start-x, --end-x): coverage from the simulator's judge
  calls      the task's tools called in order from a file (--calls: a JSON list of [tool, args]),
             as an agent would call them: each strip's true line and heading error at the start
             of its cut leg and along it (scripts/forest_strip_lines.py)
Every scenario reports the real-time factor and where the loop's time went.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

FRONT_M = 2.552  # the body's front edge ahead of the chassis centre (robot_profile footprint)


def rows(path):
    out = []
    for line in Path(path).open():
        try:
            out.append(json.loads(line))
        except ValueError:
            pass
    return out


def yaw_of(q):
    return math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))


def timing(stack_dir, wall0, wall1):
    """Real-time factor and the loop's sections over the probe's window (timing.jsonl is
    written per 5 simulated seconds; whole-run figures)."""
    t = rows(stack_dir / "timing.jsonl")
    if not t:
        return None
    sim = sum(5.0 for _ in t)
    wall = sum(r["window_wall_s"] for r in t)
    sections = {}
    for r in t:
        for k, v in r["window"].items():
            sections[k] = sections.get(k, 0.0) + v
    return dict(rtf_whole_run=round(sim / wall, 3), rtf_median_window=sorted(r["rtf"] for r in t)[len(t) // 2],
                ms_per_sim_s={k: round(1000 * v / sim, 1) for k, v in sorted(sections.items(), key=lambda kv: -kv[1])})


def phase(track, odom, wall0, wall1):
    """What the chassis did between two wall times, and what odometry said it did."""
    seg = [r for r in track if wall0 <= r["wall"] <= wall1]
    if len(seg) < 20:
        return None
    a, b = seg[0], seg[-1]
    mid = seg[len(seg) // 4: 3 * len(seg) // 4]  # steady state: the middle half
    dt = mid[-1]["simulation_s"] - mid[0]["simulation_s"]
    yaw = [yaw_of(r["quat_wxyz"]) for r in seg]
    turned = sum(math.atan2(math.sin(y1 - y0), math.cos(y1 - y0)) for y0, y1 in zip(yaw, yaw[1:]))
    mid_yaw = [yaw_of(r["quat_wxyz"]) for r in mid]
    mid_turn = sum(math.atan2(math.sin(y1 - y0), math.cos(y1 - y0)) for y0, y1 in zip(mid_yaw, mid_yaw[1:]))
    along = sum((r1["xyz"][0] - r0["xyz"][0]) * math.cos(y) + (r1["xyz"][1] - r0["xyz"][1]) * math.sin(y)
                for r0, r1, y in zip(mid, mid[1:], mid_yaw))
    path = sum(math.dist(r0["xyz"][:2], r1["xyz"][:2]) for r0, r1 in zip(seg, seg[1:]))
    cmd = [sum(r["drive"][k] for r in mid) / len(mid) for k in (0, 1)]
    ramped = [sum(r["ramped"][k] for r in mid) / len(mid) for k in (0, 1)] if "ramped" in mid[0] else None
    od = [o for o in odom if wall0 <= o["wall"] <= wall1]
    out = dict(sim_s=round(b["simulation_s"] - a["simulation_s"], 2), wall_s=round(wall1 - wall0, 2),
               commanded=[round(c, 4) for c in cmd], drive_control_refs=[round(c, 4) for c in ramped] if ramped else None,
               achieved_v=round(along / dt, 4), achieved_w=round(mid_turn / dt, 4),
               v_ratio=round(along / dt / cmd[0], 3) if abs(cmd[0]) > 0.02 else None,
               w_ratio=round(mid_turn / dt / cmd[1], 3) if abs(cmd[1]) > 0.02 else None,
               true_path_m=round(path, 3), true_turn_deg=round(math.degrees(turned), 2),
               true_displacement_m=round(math.dist(a["xyz"][:2], b["xyz"][:2]), 3))
    if len(od) > 2:
        p = [o["message"]["pose"] for o in od]
        oyaw = [math.atan2(2 * (q["qw"] * q["qz"] + q["qx"] * q["qy"]), 1 - 2 * (q["qy"] ** 2 + q["qz"] ** 2)) for q in p]
        opath = sum(math.hypot(q1["x"] - q0["x"], q1["y"] - q0["y"]) for q0, q1 in zip(p, p[1:]))
        oturn = sum(math.atan2(math.sin(y1 - y0), math.cos(y1 - y0)) for y0, y1 in zip(oyaw, oyaw[1:]))
        out.update(odom_path_m=round(opath, 3), odom_turn_deg=round(math.degrees(oturn), 2),
                   odom_path_error=round(opath / path - 1, 4) if path > 0.3 else None,
                   odom_displacement_m=round(math.hypot(p[-1]["x"] - p[0]["x"], p[-1]["y"] - p[0]["y"]), 3),
                   odom_turn_error_deg=round(math.degrees(oturn - turned), 2))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("scenario", choices=["motion", "approach", "pivot", "strip", "calls"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--no-reflex", action="store_true")
    ap.add_argument("--target", default="tree")
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--from-side", choices=["west", "east"], default="west")
    ap.add_argument("--y", type=float, default=0.0)
    ap.add_argument("--start-x", type=float, default=-5.79)
    ap.add_argument("--end-x", type=float, default=5.79)
    ap.add_argument("--calls", type=Path)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=JSON",
                    help="override a task parameter, dotted (isaac.timestep_s=0.0025)")
    args = ap.parse_args()

    from agent_evals import spec
    from agent_evals.tasks.forest_isaac import ForestMasticatorIsaac, replay

    params = dict(spec.load("forest-t2").sim["params"])
    for item in args.set:
        key, value = item.split("=", 1)
        node = params
        *head, last = key.split(".")
        for k in head:
            node = node.setdefault(k, {})
        node[last] = json.loads(value)
    args.out.mkdir(parents=True, exist_ok=False)
    task = ForestMasticatorIsaac(args.out, args.seed, obstacle_reflex=not args.no_reflex, **params)
    stack = task.stack
    marks, result = [], dict(scenario=args.scenario, seed=args.seed, reflex=not args.no_reflex)

    def op(name, label=None, **kw):
        w0 = time.time()
        reply = stack.rpc(name, **kw)
        _, tx, ty, tyaw = stack.truth()
        believed = reply.get("chassis_xy_m") or [math.nan, math.nan]
        marks.append(dict(label=label or name, op=name, args=kw, wall0=w0, wall1=time.time(),
                          truth=[round(tx, 3), round(ty, 3), round(math.degrees(tyaw), 2)],
                          odometry_position_error_m=round(math.hypot(believed[0] - tx, believed[1] - ty), 3),
                          odometry_heading_error_deg=round((reply.get("heading_deg", math.nan) - math.degrees(tyaw)
                                                            + 180) % 360 - 180, 2),
                          reason=reply.get("reason"), error=reply.get("error"),
                          suppressed=(reply.get("stack") or {}).get("drive_suppressed"),
                          mux=(reply.get("stack") or {}).get("drive_mux"), pose=reply.get("chassis_xy_m"),
                          heading_deg=reply.get("heading_deg"), grid=reply.get("grid")))
        print(json.dumps(marks[-1], default=float)[:600], flush=True)
        return reply

    try:
        wall_start = time.time()
        s0 = stack.rpc("state")
        x0, y0 = s0["chassis_xy_m"]
        if args.scenario == "motion":
            # All on the open ground west of the plot, where the machine is parked. First
            # constant commands (drive_mux's AUTONOMY source, through drive_control), then
            # the tools' own legs and turns.
            op("twist", "straight_0.48", v=0.48, w=0.0, seconds=5.0)
            op("twist", "reverse_0.48", v=-0.48, w=0.0, seconds=5.0)
            op("twist", "pivot_0.45", v=0.0, w=0.45, seconds=5.0)
            op("twist", "arc_0.30_-0.30", v=0.30, w=-0.30, seconds=5.0)
            op("face", "turn_to_north", heading_deg=90.0)
            s = stack.rpc("state")
            op("drive", "leg_forward", x_m=s["chassis_xy_m"][0], y_m=s["chassis_xy_m"][1] + 3.5)
            op("drive", "leg_reverse", x_m=s["chassis_xy_m"][0], y_m=s["chassis_xy_m"][1] + 0.5, reverse=True)
            op("face", "turn_to_east", heading_deg=0.0)
        elif args.scenario == "approach":
            objects = [o for o in task.layout["obstacles"] if o["kind"] == args.target]
            o = objects[args.index]
            sign = 1 if args.from_side == "west" else -1
            result["object"] = o
            if sign == -1:  # round the plot along a corridor the layout keeps clear
                corridor = max(task.layout["corridors"], key=abs)
                op("transit", "to_corridor", x_m=-9.8, y_m=corridor)
                op("transit", "along_corridor", x_m=9.8, y_m=corridor)
            op("transit", "stage_y", x_m=-sign * 9.8, y_m=o["y"])
            op("face", "face_object", heading_deg=0.0 if sign == 1 else 180.0)
            before = stack.truth()
            reply = op("drive", "approach", x_m=o["x"] + sign * 1.0, y_m=o["y"])
            time.sleep(3.0)
            sim_s, gx, gy, gyaw = stack.truth()
            gap = abs(o["x"] - gx) - FRONT_M - o["r"]
            result.update(stopped_at=[round(gx, 3), round(gy, 3), round(math.degrees(gyaw), 1)],
                          front_to_object_surface_m=round(gap, 3), reason=reply.get("reason"),
                          drive_mux_after=(reply.get("stack") or {}).get("drive_mux"),
                          travelled_m=round(math.hypot(gx - before[1], gy - before[2]), 3))
        elif args.scenario == "pivot":
            o = [o for o in task.layout["obstacles"] if o["kind"] == args.target][args.index]
            result["object"] = o
            y = o["y"] - 1.6
            op("transit", "stage_y", x_m=-9.8, y_m=y)
            op("face", "face_east", heading_deg=0.0)
            op("drive", "alongside", x_m=o["x"] - 1.55, y_m=y)
            towards = op("face", "turn_towards", heading_deg=90.0)
            away = op("face", "turn_away", heading_deg=-90.0)
            result.update(turn_towards=towards.get("reason"), turn_away=away.get("reason"),
                          heading_after_towards=towards.get("heading_deg"), heading_after_away=away.get("heading_deg"))
        elif args.scenario == "calls":
            for tool, tool_args in json.loads(args.calls.read_text()):
                reply = task.call(tool, tool_args)
                print(json.dumps(dict(tool=tool, args=tool_args, reason=reply.get("reason", reply.get("error")),
                                      refusal=reply.get("refusal"), pose=reply.get("chassis_xy_m"),
                                      heading_deg=reply.get("heading_deg"), time_s=reply.get("time_s"))), flush=True)
            (args.out / "strips.json").write_text(json.dumps(task.strips))
        else:
            reply = op("treat_strip", y_m=args.y, start_x=args.start_x, end_x=args.end_x)
            result["strip"] = (reply.get("requested_strips") or [None])[-1]
            result["estimated_swath"] = reply.get("estimated_swath")
        time.sleep(1.0)
        wall_end = time.time()
        end_s = stack.clock()
        track = rows(stack.dir / "articulation.jsonl")
        evidence = rows(stack.dir / "node-logs/evidence.jsonl")
        odom = [e for e in evidence if e["topic"] == "/odom"]
        result["phases"] = {m["label"]: dict(reason=m["reason"], end_pose_believed=m["pose"], end_pose_true=m["truth"],
                                             odometry_position_error_m=m["odometry_position_error_m"],
                                             odometry_heading_error_deg=m["odometry_heading_error_deg"],
                                             **(phase(track, odom, m["wall0"], m["wall1"]) or {}))
                            for m in marks}
        result["suppressed"] = [dict(wall=round(e["wall"] - wall_start, 2), reason=e["message"].get("reason"))
                                for e in evidence if e["topic"] == "/drive/suppressed"]
        result["mux_states"] = [dict(wall=round(e["wall"] - wall_start, 2), state=e["message"].get("requested"))
                                for e in evidence if e["topic"] == "/drive_mux/state"][-6:]
        result["obstacle"] = [dict(wall=round(e["wall"] - wall_start, 2),
                                   front=e["message"].get("is_obstacle_detected_front"),
                                   rear=e["message"].get("is_obstacle_detected_rear"))
                              for e in evidence if e["topic"] == "/vision/obstacle"]
        cut, reports = replay(stack.dir, task.field, task.manifest["forest"], 0.0, end_s)
        score = cut.score()
        score.pop("cleared_ids")
        result["judge"] = dict(score, contact_reports=reports, events=[e for e in cut.events if e["type"] != "cut"])
        result["timing"] = timing(stack.dir, wall_start, wall_end)
        if args.scenario == "calls":
            from forest_strip_lines import lines, table

            result["strip_lines"] = lines(args.out)
            print(table(result["strip_lines"]), flush=True)
        result["marks"] = marks
    finally:
        task.close()
    (args.out / "probe.json").write_text(json.dumps(result, indent=2, default=float) + "\n")
    brief = {k: v for k, v in result.items() if k not in ("marks", "suppressed", "obstacle", "mux_states")}
    print("PROBE " + json.dumps(brief, default=float))


if __name__ == "__main__":
    main()
