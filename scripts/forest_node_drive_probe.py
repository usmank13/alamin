#!/usr/bin/env python3
"""No-model check of the node's own driving and camera tools on forest-t2's bus.

    PYTHONPATH=$PWD/src python scripts/forest_node_drive_probe.py OUT SCENARIO [--seed 1]

As scripts/forest_bus_events_probe.py: the task's simulator and stack, Rhizome's ai_agent on
the stack's bus through the node arm's own sandbox and operator, and a fixed list of tool
calls through the node's own dispatch where the model would be (`scripted_calls`; no model or
other outside service is called, and the node is given no keys). The calls here are the
node's own tools (push_waypoints, turn, stop, wait_for_event, grab_frame, pixel_to_ground,
elevation_view) beside the machine's.

Scenarios:
  route  a chained multi-point push with `approaching` and `arrived`, a second push made
         while the first still drives, turns on the spot, the drum switched on for a pushed
         leg inside the plot, the elevation view
  tree   a pushed leg straight at a retained tree (held, AUTONOMY kept, the block and `stuck`
         read from wait_for_event), pixel_to_ground on the trunk against its true place, a
         turn on the spot towards a tree alongside (refused) and away, and the two kinds of
         motion command meeting: a machine tool called over pushed waypoints, a push and a
         `stop` made while a machine tool's leg runs
The probe reads the simulator's truth (layout, chassis track, judge) to plan the calls and to
judge what happened; nothing of it reaches the node.
"""

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("out", type=Path)
ap.add_argument("scenario", choices=["route", "tree"])
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--offline", action="store_true", help="route: chains that begin ahead of the machine")
args = ap.parse_args()
run = args.out.resolve()
run.mkdir(parents=True)

from agent_evals import protocol, spec as specs
from agent_evals.arms import node
from agent_evals.arms.stock import BRIEF
from scene_pipeline.rhizome_agent import stage

OX = 0.22  # the pivot axle (the node's odom pose) ahead of the chassis centre (the machine's tools)


def call(tool, **kw):
    return dict(tool=tool, args=kw)


def wait(*topics, timeout_s=90):
    return call("wait_for_event", timeout_s=timeout_s, **({"topics": list(topics)} if topics else {}))


def rows(path):
    out = []
    if Path(path).exists():
        for line in Path(path).open():
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    return out


def yaw_of(q):
    return math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))


def plan(scenario, layout):
    trees = [o for o in layout["obstacles"] if o["kind"] == "tree" and not o.get("edge")]
    if scenario == "route":
        # West of the plot and along its middle corridor (the layout keeps y = 0 clear).
        # local_control follows a chain along the line through its first two points from
        # wherever the machine stands: `route` begins each chain where the machine is, on
        # its heading; `route-offline` (--offline) begins it ahead, as a model might.
        first = [[-9.0, 0.0], [-7.5, 0.6], [-5.0, 0.6]]
        second = [[-3.0, 0.6], [-1.0, 0.0], [1.5, 0.0]]
        if not args.offline:
            first, second = [[-10.5, 0.0]] + first, [[-6.5, 0.6]] + second  # on the line it is driving, ahead of it
        return dict(chains=[first, second]), [
            call("robot_state"),
            call("push_waypoints", points=first, frame="odom", wake_before_s=4),
            wait(timeout_s=60),  # approaching, about 2.4 m before the chain's end
            # The next chain while the first still drives: it replaces it without a stop.
            call("push_waypoints", points=second, frame="odom", wake_before_s=0),
            wait("arrived", timeout_s=60),
            dict(pause_s=3.0),
            call("turn", bearing_deg=90),
            call("turn", bearing_deg=-90),
            call("grab_frame"),
            call("elevation_view"),
            # The drum on a leg the node drives itself, inside the plot.
            call("set_drum", on=True),
            call("push_waypoints", points=[[3.0, 0.0]], frame="body", wake_before_s=0),
            wait("arrived", timeout_s=60),
            dict(pause_s=2.0),
            call("set_drum", on=False),
            call("stop"),
            call("robot_state"),
        ]
    tree = min(trees, key=lambda o: o["x"])
    x, y = round(tree["x"], 2), round(tree["y"], 2)
    side = -1.0 if y > 0 else 1.0  # the open side of the tree: towards the plot's middle
    first_heading = math.degrees(math.atan2(y - 0.0, -9.8 + 11.0))
    # Where to look at the trunk from: it stands 3 m ahead of the front camera and 0.7 m to
    # one side, clear of the head's push bar and post in the image.
    look = (round(x - tree["r"] - 3.0 - 1.31, 2), round(y + side * 0.7, 2))
    backed = (x - tree["r"] - 0.6 - 2.552 - 2.4, y)  # about where the reverse leg leaves the chassis
    look_heading = math.degrees(math.atan2(look[1] - backed[1], look[0] - backed[0]))
    across = range(300, 501, 10) if side < 0 else range(500, 701, 10)  # the tree is on the left with side < 0
    grid = [[r, c] for r in (*range(420, 601, 20), *range(680, 781, 20)) for c in across]
    ground = [[r, c] for r in (700, 760, 800, 900) for c in (250, 500, 750)]
    return dict(tree=dict(x=x, y=y, r=tree["r"])), [
        call("transit", x_m=-9.8, y_m=y),
        call("turn", bearing_deg=round(-first_heading, 1)),  # to face east, along the tree's line
        call("push_waypoints", points=[[-8.0, y]], frame="odom", wake_before_s=0),
        wait("arrived", timeout_s=60),
        dict(pause_s=3.0),
        # Straight at the trunk: drive_control holds it, drive_mux stays in AUTONOMY.
        call("push_waypoints", points=[[round(x + 1.0, 2), y]], frame="odom", wake_before_s=0),
        wait(timeout_s=60),  # the block
        call("robot_state"),
        wait("stuck", timeout_s=45),
        call("elevation_view"),
        call("push_waypoints", points=[[-2.5, 0.0]], frame="body", reverse=True, wake_before_s=0),
        wait(timeout_s=30),  # the block clearing
        wait("arrived", timeout_s=60),
        dict(pause_s=3.0),
        # The trunk in the front camera, off to one side: pixels on it against where it stands.
        call("transit", x_m=look[0], y_m=look[1]),
        call("turn", bearing_deg=round(-look_heading, 1)),
        dict(pause_s=2.0),
        call("grab_frame"),
        call("pixel_to_ground", points=grid + ground),
        call("view_camera", camera="nav_front"),
        # Alongside the tree, clear of the forward sweep; then a turn on the spot towards it.
        call("transit", x_m=-8.0, y_m=round(y + side * 1.6, 2)),
        call("transit", x_m=round(x - 1.55, 2), y_m=round(y + side * 1.6, 2)),
        call("turn", bearing_deg=-90 * side),
        call("turn", bearing_deg=90 * side),
        # A machine tool called while waypoints the node pushed are still out.
        call("push_waypoints", points=[[2.5, 0.0]], frame="body", wake_before_s=0),
        dict(pause_s=2.0),
        call("transit", x_m=-8.0, y_m=0.0),
        # The node's push, and then its stop, while a machine tool's leg runs.
        dict(together=[call("transit", x_m=-9.8, y_m=0.0),
                       dict(call("push_waypoints", points=[[1.0, 0.0]], frame="body"), after_s=4.0)]),
        dict(together=[call("transit", x_m=-5.0, y_m=0.0), dict(call("stop"), after_s=8.0)]),
        call("robot_state"),
    ]


(run / "arm-params.json").write_text(json.dumps({"obstacle_reflex": True}))
sim = subprocess.Popen([sys.executable, "-u", "-m", "agent_evals.sim", "forest-t2", str(args.seed), str(run), "default"],
                       stdout=(run / "sim.log").open("w"), stderr=subprocess.STDOUT, cwd=run)
result = dict(scenario=args.scenario, seed=args.seed)
try:
    end = time.time() + 480
    while not (run / protocol.SOCKET).exists():
        assert sim.poll() is None, "the simulator's task process exited; see sim.log"
        assert time.time() < end, "the task did not come up"
        time.sleep(0.5)
    describe = protocol.request(run, "describe")
    bus = describe["bus"]
    layout = json.loads((run / "isaac-stage/scene/layout.json").read_text())
    facts, steps = plan(args.scenario, layout)
    result.update(facts)
    calls = steps
    rhizome = specs.rhizome_root()
    stage(rhizome, run, "dual-agent", {"claude_auth": "local_cli", "models": {"claude": "none"},
                                       "enable_default": True, "harness": "stock", "embodiment_brief": BRIEF,
                                       **bus["node_config"]})
    (run / "node.json").write_text(json.dumps({
        "rhizome": str(rhizome), "keys": [], "harness": specs.harness("stock"), "stock_prompt": True,
        "harness_tools": [], "prompt": "", "task_prompt_in_brief": False, "skill": None, "skill_defaults": {},
        "skill_keep": {}, "reply_timeout_s": 900, "bus": bus, "scripted_calls": calls}))
    cmd, env = node.command(run, rhizome, bus)
    code = subprocess.run(cmd, env={**os.environ, **env}, stdout=(run / "supervisor.log").open("w"),
                          stderr=subprocess.STDOUT, timeout=1200).returncode
    time.sleep(5.0)
    tools = rows(run / "node-tools.jsonl")
    stack = Path(bus["stack"])
    track = rows(stack / "articulation.jsonl")[::5]
    evidence = rows(stack / "node-logs/evidence.jsonl")

    def truth(wall):
        r = min(track, key=lambda r: abs(r["wall"] - wall))
        return r["xyz"][0], r["xyz"][1], yaw_of(r["quat_wxyz"]), r["simulation_s"]

    def shown(row):
        blocks = [row["result"]] if isinstance(row["result"], str) else row["result"]
        x, y, yaw, sim_s = truth(row["t"])
        return dict(tool=row["tool"], args=row["args"], result=[b if len(b) < 2600 else b[:2600] + " ..." for b in blocks],
                    true_pose_at_return=[round(x, 3), round(y, 3), round(math.degrees(yaw), 1)], sim_s=round(sim_s, 1))

    result["supervisor_exit"] = code
    result["calls"] = [shown(t) for t in tools]
    transcript = json.loads((run / "transcript.json").read_text())
    result["robot_events_posted"] = [r["text"] for r in transcript if r["role"] == "system" and r["source"] == "robot"]
    wall0 = tools[0]["t"] - 5
    for topic, key in (("/drive_mux/state", "requested"), ("/drive/suppressed", "reason")):
        seq, last = [], None  # every change, from the stack's start (times from the first call)
        for e in evidence:
            if e["topic"] == topic and e["message"].get(key) != last:
                last = e["message"].get(key)
                seq.append([round(e["wall"] - wall0, 1), last])
        result[topic] = seq
    result["/vision/obstacle"] = [[round(e["wall"] - wall0, 1), e["message"].get("is_obstacle_detected_front"),
                                   e["message"].get("is_obstacle_detected_rear")]
                                  for e in evidence if e["topic"] == "/vision/obstacle" and e["wall"] >= wall0]

    def moving(w0, w1):
        """Lowest true speed between two wall times, m/s, over half-second windows."""
        seg = [r for r in track if w0 <= r["wall"] <= w1]
        speeds = [math.dist(a["xyz"][:2], b["xyz"][:2]) / max(b["simulation_s"] - a["simulation_s"], 1e-6)
                  for a, b in zip(seg, seg[10:])]
        return round(min(speeds), 3) if speeds else None

    named = lambda name: [t for t in tools if t["tool"] == name]
    if args.scenario == "route":
        pushes, waits = named("push_waypoints"), named("wait_for_event")
        # From the second push to the arrival it waited for: did the machine ever stop?
        result["lowest_speed_from_second_push_to_3s_before_arrival_mps"] = moving(pushes[1]["t"], waits[1]["t"] - 3.0)
        seg = [r for r in track if pushes[0]["t"] <= r["wall"] <= waits[1]["t"]]
        yaws = [math.degrees(yaw_of(r["quat_wxyz"])) for r in seg]
        result["heading_range_over_both_chains_deg"] = [round(min(yaws), 1), round(max(yaws), 1)]
        result["lowest_speed_during_first_chain_mps"] = moving(pushes[0]["t"] + 4.0, pushes[1]["t"])
    else:
        tree = result["tree"]
        grab = named("grab_frame")[0]
        gx, gy, gyaw, _ = truth(grab["t"])
        # The node's odom points for the pixels asked, against the trunk's true place: a
        # pixel on the trunk comes back on its surface, 0.19 m from its axis.
        asked = named("pixel_to_ground")[0]
        answer = json.loads(asked["result"])
        on_trunk = [(yx, p, math.dist(p, (tree["x"], tree["y"]))) for yx, p in
                    zip(asked["args"]["points"], answer.get("points_odom") or []) if p]
        on_trunk = [(yx, p, d) for yx, p, d in on_trunk if d < 0.6]
        # The trunk's bearing from the camera, as a column of the image (0 to 1000).
        cx, cy = gx + 1.31 * math.cos(gyaw), gy + 1.31 * math.sin(gyaw)
        bearing = math.atan2(tree["y"] - cy, tree["x"] - cx) - gyaw
        intr = json.loads(grab["result"][-1])["intrinsics"]
        result["pixel_check"] = dict(
            true_chassis_pose_at_grab=[round(gx, 3), round(gy, 3), round(math.degrees(gyaw), 2)],
            trunk_true_xy=[tree["x"], tree["y"]], trunk_radius_m=tree["r"],
            trunk_true_range_from_camera_m=round(math.dist((cx, cy), (tree["x"], tree["y"])), 2),
            trunk_true_column=round((intr["cx"] - intr["fx"] * math.tan(bearing)) / intr["width"] * 1000),
            pixels_asked=len(asked["args"]["points"]), pixels_placed=sum(p is not None for p in answer["points"]),
            pixels_on_trunk=[dict(yx=yx, odom=[round(v, 2) for v in p], from_trunk_axis_m=round(d, 3))
                             for yx, p, d in on_trunk],
            ground_rows=[dict(yx=yx, body=None if b is None else [round(v, 2) for v in b])
                         for yx, b in zip(asked["args"]["points"], answer["points"]) if yx[1] in (250, 750) or
                         (yx[1] == 500 and yx[0] in (700, 760, 800, 900))][-12:],
            # Flat ground under the same pixels from the camera's true height and pitch.
            camera=dict(height_m=1.72, pitch_down_deg=9, x_ahead_of_axle_m=1.09))
        held = next(t for t in tools if t["tool"] == "wait_for_event" and "stuck" in json.dumps(t["args"]))
        hx, hy, hyaw, _ = truth(held["t"])
        result["held"] = dict(true_chassis_pose=[round(hx, 3), round(hy, 3), round(math.degrees(hyaw), 1)],
                              front_to_trunk_surface_m=round(tree["x"] - tree["r"] - hx - 2.552, 3))
    from agent_evals.tasks.forest_isaac import replay

    manifest = json.loads((run / "isaac-stage/isaac.json").read_text())
    cut, reports = replay(stack, run / "isaac-stage" / manifest["forest"]["scene"], manifest["forest"], 0.0, math.inf)
    score = cut.score()
    score.pop("cleared_ids", None)
    result["judge"] = dict(score, contact_reports=reports, events=[e for e in cut.events if e["type"] != "cut"])
    evidence_file = run / "node-evidence.json"
    result["reply"] = json.loads(evidence_file.read_text()).get("reply") if evidence_file.exists() else None
finally:
    try:
        protocol.request(run, "finish", reply="", stop_reason="probe")
        sim.wait(180)
    except Exception as e:
        print("finish:", e)
        sim.terminate()
(run / "probe.json").write_text(json.dumps(result, indent=2, default=float) + "\n")
print(json.dumps(result, indent=2, default=float))
