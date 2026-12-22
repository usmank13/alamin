#!/usr/bin/env python3
"""Scripted probes of transit-fields-t2 through the whole stack (no agent, no model).

The oracle operator drives a short route the probe gives it, with the task's own
launcher, scene, simulator profile and nodes, so what it measures is what an arm gets:

    trailer   straight along the main track at the seed's trailer: with the reflex on
              the grid must stop the rover short of it (exit status 1 if it does not)
    escape    the same, then from where it is held a reverse leg back and to the left,
              as the agent's push_waypoints(reverse=true): backing and turning away
              from a blocked front must still move the rover
    arc       2.5 m straight, then a quarter circle of 1.3 m radius to the left
    turns     4 m straight, a 90 degree left corner, 6 m straight, a right corner
    straight  12 m straight (timing runs); with --length L, L m straight, --offset-y m to
              the left of the start line after the first 2 m (clear of seed 0's trailer at
              0.9 m), for odometry height drift on the flat main track

    PYTHONPATH=src RHIZOME_ROOT=... python scripts/transit_stack_probe.py OUT trailer [--reflex off]
        [--seed 0] [--wall-s 420] [--isaac '{"cameras": ...}'] [--env KEY=VALUE ...]

`--isaac` is merged over the task's `isaac` params (the simulator profile) for
this run. It prints, and writes to OUT/probe.json: the real-time factor,
commanded against achieved speed and yaw rate while turning, odometry against the
simulator's distance and heading, camera frame intervals, and the stop distance.
"""

import argparse
import dataclasses
import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))


def yaw_of(q):
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def analyse(run, solids=()):
    """Motion and timing measures of one stack run, from the simulator's trace and the
    observer's record."""
    stack = run / "stack"
    rows = [json.loads(line) for line in (stack / "articulation.jsonl").open()]
    out = {}
    moving = [r for r in rows if abs(r["drive"][0]) > 0.01 or abs(r["drive"][1]) > 0.01]
    span = lambda rs: (rs[-1]["simulation_s"] - rs[0]["simulation_s"], rs[-1]["time"] - rs[0]["time"])
    sim, wall = span(rows)
    out["rtf_whole_run"] = round(sim / wall, 3)
    if len(moving) > 200:
        sim, wall = span(moving)
        out["rtf_driving"] = round(sim / wall, 3)
        # Wall time per 10 ms of simulation, to show hitching (render frames).
        gaps = sorted(b["time"] - a["time"] for a, b in zip(moving, moving[1:]))
        out["wall_per_10ms_sim_ms"] = {k: round(1000 * gaps[int(q * (len(gaps) - 1))], 1)
                                       for k, q in (("p50", .5), ("p90", .9), ("p99", .99), ("max", 1))}
    # Commanded against achieved, over windows of one simulated second.
    n = 100
    turning, straight = [], []
    for i in range(0, len(rows) - n, n):
        a, b = rows[i], rows[i + n]
        dt = b["simulation_s"] - a["simulation_s"]
        cmd_v = sum(r["drive"][0] for r in rows[i:i + n]) / n
        cmd_w = sum(r["drive"][1] for r in rows[i:i + n]) / n
        steady = max(abs(r["drive"][1] - cmd_w) for r in rows[i:i + n]) < 0.08
        v = math.dist(a["xyz"][:2], b["xyz"][:2]) / dt
        w = wrap(yaw_of(b["quat_wxyz"]) - yaw_of(a["quat_wxyz"])) / dt
        if abs(cmd_w) >= 0.2 and steady:
            turning.append((cmd_v, cmd_w, v, w))
        elif abs(cmd_w) < 0.03 and cmd_v > 0.1:
            straight.append((cmd_v, cmd_w, v, w))
    mean = lambda xs: sum(xs) / len(xs) if xs else None
    if rows and "ramped" in rows[0]:
        # drive_control in the loop: what it sent the wheels, against /drive (`drive`).
        up = [i for i, r in enumerate(rows) if r["ramped"][0] > 0.02]
        out["drive_control"] = {}
        if up:
            # The start: from the first wheel reference to 95% of the speed /drive asks for
            # (max_lin_acc is 0.5 m/s2 on drive_control's wall clock), and how far the
            # rover's own speed trails the reference at that point.
            first = rows[up[0]]
            want = max(r["drive"][0] for r in rows[up[0]:up[0] + 400])
            k = next((i for i in range(up[0], len(rows)) if rows[i]["ramped"][0] >= 0.95 * want), None)
            if k is not None and want > 0.05:
                at = rows[k]
                rise = at["ramped"][0] - first["ramped"][0]
                out["drive_control"]["start_ramp"] = dict(
                    to_m_s=round(want, 3), sim_s=round(at["simulation_s"] - first["simulation_s"], 2),
                    wall_s=round(at["time"] - first["time"], 2),
                    lin_acc_wall=round(rise / (at["time"] - first["time"]), 3),
                    lin_acc_sim=round(rise / (at["simulation_s"] - first["simulation_s"]), 3),
                    achieved_v_then=round(math.dist(rows[k - 10]["xyz"][:2], rows[k + 10]["xyz"][:2]) / 0.2, 3))
    if turning:
        out["turning"] = dict(windows=len(turning), cmd_w=round(mean([abs(t[1]) for t in turning]), 3),
                              achieved_w=round(mean([t[3] * math.copysign(1, t[1]) for t in turning]), 3),
                              cmd_v=round(mean([t[0] for t in turning]), 3),
                              achieved_v=round(mean([t[2] for t in turning]), 3))
        out["turning"]["w_ratio"] = round(out["turning"]["achieved_w"] / out["turning"]["cmd_w"], 3)
    if straight:
        out["straight"] = dict(windows=len(straight), cmd_v=round(mean([t[0] for t in straight]), 3),
                               achieved_v=round(mean([t[2] for t in straight]), 3))
    # Odometry against the simulator, matched on wall time.
    odom = []
    evidence = stack / "node-logs/evidence.jsonl"
    frames, obstacle, mux, suppressed, blocked = [], [], [], [], []
    if evidence.exists():
        for line in evidence.open():
            r = json.loads(line)
            if r["topic"] == "/odom":
                p = r["message"]["pose"]
                odom.append((r["wall"], p["x"], p["y"], 2 * math.atan2(p.get("qz", 0.0), p.get("qw", 1.0)),
                             r["message"].get("twist", {}).get("w", 0.0)))
            elif r["topic"] == "/nav_model/prediction":
                frames.append(r["wall"])
            elif r["topic"] == "/vision/obstacle":
                blocked.append((r["wall"], bool(r["message"].get("is_obstacle_detected_front")),
                                bool(r["message"].get("is_obstacle_detected_rear"))))
                if r["message"].get("is_obstacle_detected_front"):
                    obstacle.append(r["wall"])
            elif r["topic"] == "/drive_mux/state":
                if not mux or mux[-1][1] != r["message"].get("requested"):
                    mux.append((r["wall"], r["message"].get("requested")))
            elif r["topic"] == "/drive/suppressed":
                suppressed.append((r["wall"], r["message"].get("reason")))
    t_first = rows[0]["wall"]
    out["drive_mux_states"] = [[round(w - t_first, 1), s] for w, s in mux]
    out["drive_suppressed"] = [[round(w - t_first, 1), s] for w, s in suppressed][:40]
    # Front-blocked spells (/vision/obstacle is published on change), and what happened in each.
    spells, since = [], None
    # The run's end is the operator handing the mux back (NONE), not part of any spell.
    t_last = mux[-1][0] if len(mux) > 1 and mux[-1][1] == "NONE" else rows[-1]["wall"]
    for wall, front, _ in [b for b in blocked if b[0] < t_last] + [(t_last, False, False)]:
        if front and since is None:
            since = wall
        elif not front and since is not None:
            spells.append((since, wall))
            since = None

    def mux_at(wall):
        state = None
        for w, s in mux:
            if w <= wall:
                state = s
        return state

    held = []
    for a, b in spells:
        inside = [r for r in rows if a <= r["wall"] <= b]
        if len(inside) < 2:
            continue
        yaw0 = yaw_of(inside[0]["quat_wxyz"])
        ahead = [(r["xyz"][0] - inside[0]["xyz"][0]) * math.cos(yaw0) + (r["xyz"][1] - inside[0]["xyz"][1]) * math.sin(yaw0)
                 for r in inside]
        # Once drive_control has had 0.6 s to ramp down: how far it still crept forward.
        late = [x for r, x in zip(inside, ahead) if r["wall"] >= a + 0.6]
        held.append(dict(
            from_s=round(a - t_first, 1), wall_s=round(b - a, 1),
            mux_states=sorted({mux_at(r["wall"]) or "?" for r in inside[::50]}),
            mean_drive_lin_cmd=round(mean([r["drive"][0] for r in inside]), 3),
            max_ramped_lin_after_0p6s=round(max([r["ramped"][0] for r in inside if r["wall"] >= a + 0.6] or [0.0]), 3)
            if "ramped" in inside[0] else None,
            forward_m_in_first_0p6s=round(ahead[len(ahead) - len(late) - 1] if late else ahead[-1], 3),
            forward_creep_after_0p6s_m=round(max(late) - late[0], 3) if late else None,
            net_forward_m=round(ahead[-1], 3),
            yaw_change_deg=round(math.degrees(wrap(yaw_of(inside[-1]["quat_wxyz"]) - yaw0)), 1)))
    out["front_blocked_spells"] = held
    result = stack / "agent-result.json"
    escape = json.loads(result.read_text()).get("escape") if result.exists() else None
    if escape:
        a, b = escape["began"]["wall"], escape["ended"]["wall"]
        inside = [r for r in rows if a <= r["wall"] <= b]
        yaw0 = yaw_of(inside[0]["quat_wxyz"])
        ahead = [(r["xyz"][0] - inside[0]["xyz"][0]) * math.cos(yaw0) + (r["xyz"][1] - inside[0]["xyz"][1]) * math.sin(yaw0)
                 for r in inside]
        front = lambda wall: any(s <= wall <= e for s, e in spells)
        moving_blocked = [r for r, p, q in zip(inside[1:], ahead, ahead[1:]) if q - p < -0.0005 and front(r["wall"])]
        out["escape"] = dict(
            front_blocked_at_start=front(a), mux_at_start=escape["began"]["mux"], mux_at_end=escape["ended"]["mux"],
            backed_m=round(-min(ahead), 3), net_forward_m=round(ahead[-1], 3),
            yaw_change_deg=round(math.degrees(wrap(yaw_of(inside[-1]["quat_wxyz"]) - yaw0)), 1),
            sim_s_reversing_while_front_blocked=round(len(moving_blocked) * 0.01, 2),
            min_ramped_lin=round(min(r["ramped"][0] for r in inside), 3) if "ramped" in inside[0] else None)
    if len(odom) > 10 and moving:
        t0, t1 = moving[0]["wall"], moving[-1]["wall"]
        seg = [o for o in odom if t0 <= o[0] <= t1]
        true = [r for r in rows if t0 <= r["wall"] <= t1]
        if len(seg) > 10:
            d_odom = sum(math.dist(a[1:3], b[1:3]) for a, b in zip(seg, seg[1:]))
            d_true = sum(math.dist(a["xyz"][:2], b["xyz"][:2]) for a, b in zip(true, true[1:]))
            turn_odom = sum(abs(wrap(b[3] - a[3])) for a, b in zip(seg, seg[1:]))
            turn_true = sum(abs(wrap(yaw_of(b["quat_wxyz"]) - yaw_of(a["quat_wxyz"]))) for a, b in zip(true, true[1:]))
            out["odometry"] = dict(odom_m=round(d_odom, 3), true_m=round(d_true, 3),
                                   distance_error=round(d_odom / d_true - 1, 4) if d_true > 0.2 else None,
                                   odom_turn_deg=round(math.degrees(turn_odom), 1),
                                   true_turn_deg=round(math.degrees(turn_true), 1))
            # The same through the turns alone: the samples whose yaw rate command is a turn.
            turns = [(a, b) for a, b in zip(true, true[1:]) if abs(a["drive"][1]) >= 0.2]
            if turns:
                walls = [(a["wall"], b["wall"]) for a, b in turns]
                d_true_t = sum(math.dist(a["xyz"][:2], b["xyz"][:2]) for a, b in turns)
                k, d_odom_t = 0, 0.0
                for a, b in zip(seg, seg[1:]):
                    while k < len(walls) - 1 and walls[k][1] < a[0]:
                        k += 1
                    if walls[k][0] <= a[0] <= walls[k][1]:
                        d_odom_t += math.dist(a[1:3], b[1:3])
                out["odometry"]["in_turns"] = dict(
                    odom_m=round(d_odom_t, 3), true_m=round(d_true_t, 3),
                    distance_error=round(d_odom_t / d_true_t - 1, 4) if d_true_t > 0.2 else None)
    if len(odom) > 10 and moving:
        # Odometry height against the chassis's over the drive, and the pitch each reads
        # standing before it and driving straight (degrees, nose up negative).
        pitch = lambda q: math.degrees(math.asin(max(-1.0, min(1.0, 2 * (q[0] * q[2] - q[3] * q[1])))))
        t0, t1 = moving[0]["wall"], moving[-1]["wall"]
        poses = [(r["wall"], r["message"]["pose"]) for r in map(json.loads, evidence.open())
                 if r["topic"] == "/odom"]
        seg = [(w, p) for w, p in poses if t0 <= w <= t1]
        before = [p for w, p in poses if w < t0]
        true = [r for r in rows if t0 <= r["wall"] <= t1]
        level = [r for r in true if abs(r["drive"][0]) > 0.2 and abs(r["drive"][1]) < 0.03]
        lo, hi = (level[0]["wall"], level[-1]["wall"]) if level else (t0, t1)
        med = lambda xs: sorted(xs)[len(xs) // 2] if xs else None
        q_of = lambda p: (p.get("qw", 1.0), p.get("qx", 0.0), p.get("qy", 0.0), p.get("qz", 0.0))
        if seg:
            d_odom = sum(math.dist((a["x"], a["y"]), (b["x"], b["y"])) for (_, a), (_, b) in zip(seg, seg[1:]))
            dz = seg[-1][1]["z"] - seg[0][1]["z"]
            out["odometry_z"] = dict(
                odom_m=round(d_odom, 2), odom_dz_m=round(dz, 3),
                chassis_dz_m=round(true[-1]["xyz"][2] - true[0]["xyz"][2], 3),
                odom_dz_per_m=round(dz / d_odom, 4) if d_odom > 1 else None,
                pitch_deg=dict(
                    chassis_standing=round(med([pitch(r["quat_wxyz"]) for r in rows
                                                if r["wall"] < t0 and r["simulation_s"] > 3]) or 0, 3),
                    odom_standing=round(med([pitch(q_of(p)) for p in before[len(before) // 2:]]) or 0, 3),
                    chassis_straight=round(med([pitch(r["quat_wxyz"]) for r in level]) or 0, 3),
                    odom_straight=round(med([pitch(q_of(p)) for w, p in seg if lo <= w <= hi]) or 0, 3)))
    if len(frames) > 5:
        gaps = sorted(b - a for a, b in zip(frames, frames[1:]))
        out["nav_model_prediction_interval_s"] = {k: round(gaps[int(q * (len(gaps) - 1))], 3)
                                                  for k, q in (("p50", .5), ("p90", .9), ("max", 1))}
    end = rows[-1]["xyz"][:2]
    out["final_xy"] = [round(v, 2) for v in end]
    out["obstacle_front_messages"] = len(obstacle)
    trailer = next((s for s in solids if s["name"] == "trailer"), None)
    if trailer:
        near_edge = trailer["c"][0] - trailer["size"][0] / 2
        out["trailer"] = dict(near_edge_x=round(near_edge, 2),
                              front_of_rover_to_trailer_m=round(near_edge - (end[0] + 0.58), 2))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("route", choices=("trailer", "escape", "turns", "arc", "straight"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--reflex", choices=("on", "off"), default="on")
    parser.add_argument("--wall-s", type=float, default=420.0)
    parser.add_argument("--stall-s", type=float, default=20.0, help="simulated seconds without progress to end on")
    parser.add_argument("--isaac", default="{}", help="JSON merged over the task's isaac params")
    parser.add_argument("--env", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--length", type=float, default=6.0, help="straight: metres")
    parser.add_argument("--offset-y", type=float, default=0.0, help="straight: lateral offset after 2 m")
    parser.add_argument("--analyse-only", action="store_true")
    args = parser.parse_args()

    from agent_evals import spec as specs
    from agent_evals.arms import native_rover
    from agent_evals.tasks import transit_layout as L
    from agent_evals.tasks.rover_transit import TransitFields

    spec = specs.load("transit-fields-t2")
    params = dict(spec.sim["params"])
    isaac = dict(params.get("isaac") or {})
    for key, value in json.loads(args.isaac).items():
        isaac[key] = {**isaac.get(key, {}), **value} if isinstance(value, dict) and isinstance(isaac.get(key), dict) \
            else value
    params["isaac"] = isaac
    run = args.out.resolve()
    layout = L.seeded(args.seed)
    if not args.analyse_only:
        run.mkdir(parents=True, exist_ok=False)
        task = TransitFields(run, args.seed, **params)
        describe = task.describe()
        x0, y0 = layout["start"]
        if args.route == "arc":
            arc = [[x0 + 2.5 + 1.3 * math.sin(a), y0 + 1.3 - 1.3 * math.cos(a)]
                   for a in (math.radians(d) for d in range(0, 91, 10))]
            points = [[x0, y0], *arc, [x0 + 3.8, y0 + 2.3]]
        elif args.route in ("trailer", "escape"):
            trailer = next(s for s in layout["solids"] if s["name"] == "trailer")
            y = min(y0, trailer["c"][1] + 0.3)  # at the trailer's body, not past its corner
            # Straight on first: stepping across at once swings the rear corner into the
            # pallets beside the start (seed 0), and a run has hung on them.
            points = [[x0, y0], [x0 + 3.5, y0], [x0 + 6.0, y], [trailer["c"][0] + 3.0, y]]
        elif args.route == "turns":
            points = [[x0, y0], [x0 + 4.0, y0], [x0 + 4.0, y0 + 2.2], [x0 + 6.5, y0 + 2.2]]
        elif args.offset_y:
            points = [[x0, y0], [x0 + 2.0, y0 + args.offset_y], [x0 + args.length, y0 + args.offset_y]]
        else:
            points = [[x0, y0], [x0 + args.length, y0]]
        route = L.densify(points, 0.5)
        plan = {"world": [[round(x, 3), round(y, 3)] for x, y in route]}
        if args.route == "escape":
            plan["escape"] = {"body": [[-1.0, 0.3], [-2.0, 1.2]], "reverse": True, "sim_s": 25}
        extra = {"ALAMIN_AGENT_SMOKE": "0", "ALAMIN_ORACLE_STALL_S": str(args.stall_s),
                 "ALAMIN_ORACLE_ROUTE": json.dumps(plan)}
        for item in args.env:
            key, value = item.split("=", 1)
            extra[key] = value
        limited = dataclasses.replace(spec, limits={**spec.limits, "wall_s": args.wall_s})
        answer = native_rover.run(run, "none", limited, describe, harness="full", reflex=args.reflex == "on",
                                  extra=extra)
        (run / "arm.json").write_text(json.dumps(answer, indent=2) + "\n")
    result = dict(route=args.route, seed=args.seed, reflex=args.reflex, isaac=isaac,
                  **analyse(run, layout["solids"]))
    (run / "probe.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    if args.route in ("trailer", "escape") and args.reflex == "on":
        ok = result["obstacle_front_messages"] > 0 and result["trailer"]["front_of_rover_to_trailer_m"] > 0
        print("trailer probe:", "stopped by the grid" if ok else "NOT stopped")
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
