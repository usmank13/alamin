#!/usr/bin/env python3
"""No-model check of the agent's node on forest-t2's bus: events and the reply.

    PYTHONPATH=$PWD/src python scripts/forest_bus_events_probe.py OUT [--seed 1]

Starts the task's simulator and stack, puts Rhizome's ai_agent on the stack's bus through the
node arm's own sandbox and operator (agent_evals.arms.node, node_main.py supervise), and has
a fixed list of tool calls stand where the model would be (`scripted_calls`: the node's own
dispatch; no model or other outside service is called, and the node is given no keys). The
calls drive the carrier at a retained tree along a strip, wait, and back away: the grid's
forward stop and its clearing reach the node as `obstacle` events from /vision/obstacle.
Reported: each call's result as the model would read it (the events listed after it), the
node's transcript of robot events, the turns that opened, and the reply the operator recorded.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("out", type=Path)
ap.add_argument("--seed", type=int, default=1)
args = ap.parse_args()
run = args.out.resolve()
run.mkdir(parents=True)

from agent_evals import protocol, spec as specs
from agent_evals.arms import node
from agent_evals.arms.stock import BRIEF
from scene_pipeline.rhizome_agent import stage

(run / "arm-params.json").write_text(json.dumps({"obstacle_reflex": True}))
sim = subprocess.Popen([sys.executable, "-u", "-m", "agent_evals.sim", "forest-t2", str(args.seed), str(run), "default"],
                       stdout=(run / "sim.log").open("w"), stderr=subprocess.STDOUT, cwd=run)
result = {}
try:
    end = time.time() + 480
    while not (run / protocol.SOCKET).exists():
        assert sim.poll() is None, "the simulator's task process exited; see sim.log"
        assert time.time() < end, "the task did not come up"
        time.sleep(0.5)
    describe = protocol.request(run, "describe")
    layout = json.loads((run / "isaac-stage/scene/layout.json").read_text())
    tree = next(o for o in layout["obstacles"] if o["kind"] == "tree" and not o.get("edge"))
    y = round(tree["y"], 2)
    calls = [dict(tool="transit", args=dict(x_m=-9.8, y_m=y)),
             dict(tool="treat_strip", args=dict(y_m=y, start_x=-6.0, end_x=round(tree["x"] + 2.0, 2))),
             dict(tool="camera_survey"),
             dict(pause_s=4.0),
             dict(tool="transit", args=dict(x_m=-9.8, y_m=y)),
             dict(tool="robot_state")]
    rhizome = specs.rhizome_root()
    stage(rhizome, run, "dual-agent", {"claude_auth": "local_cli", "models": {"claude": "none"},
                                       "enable_default": True, "harness": "stock", "embodiment_brief": BRIEF})
    (run / "node.json").write_text(json.dumps({
        "rhizome": str(rhizome), "keys": [], "harness": specs.harness("stock"), "stock_prompt": True,
        "harness_tools": [], "prompt": "", "task_prompt_in_brief": False, "skill": None, "skill_defaults": {},
        "skill_keep": {}, "reply_timeout_s": 600, "bus": describe["bus"], "scripted_calls": calls}))
    cmd, env = node.command(run, rhizome, describe["bus"])
    code = subprocess.run(cmd, env={**os.environ, **env}, stdout=(run / "supervisor.log").open("w"),
                          stderr=subprocess.STDOUT, timeout=900).returncode
    time.sleep(8.0)  # anything the node does after the operator has its answer
    tools = [json.loads(line) for line in (run / "node-tools.jsonl").open()]
    evidence = json.loads((run / "node-evidence.json").read_text())
    transcript = json.loads((run / "transcript.json").read_text())
    turns = run / "scripted-turns.jsonl"

    def read(row):
        text = row["result"] if isinstance(row["result"], str) else row["result"][-1]
        head, mark, events = text.partition("\n[robot events")
        try:
            state = json.loads(head)
        except ValueError:
            state = {}
        return dict(tool=row["tool"], args=row["args"], reason=state.get("reason"), grid_stop=state.get("grid_stop"),
                    events_with_result=(mark + events).strip() or None)

    result = dict(
        tree=dict(x=round(tree["x"], 2), y=y), supervisor_exit=code, calls=[read(t) for t in tools],
        robot_events_posted=[r["text"] for r in transcript if r["role"] == "system" and r["source"] == "robot"],
        turns_opened_by=[json.loads(line)["opened_by"].get("event") for line in turns.open()] if turns.exists() else [],
        reply=evidence.get("reply"), later_replies=evidence.get("later_replies"))
finally:
    try:
        protocol.request(run, "finish", reply="", stop_reason="probe")
        sim.wait(180)
    except Exception as e:
        print("finish:", e)
        sim.terminate()
(run / "probe.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
