"""Exercise the installed Rhizome forestry graph using recorded camera readings."""

import argparse
import asyncio
import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace


async def verify(run, rhizome):
    sys.path.insert(0, str(rhizome / "src"))
    from ai_agent import graph

    root = rhizome / "src/ai_agent/skills"
    definition = graph.load((root / "forest-camera-check.md").read_text())
    checks = graph.load_checks(str(root / "forest-camera-check.py"))
    calls = [
        json.loads(line)
        for line in (run / "agent-calls.jsonl").read_text().splitlines()
    ]
    received = next(c["observations"][0] for c in calls if c["tool"] == "camera_survey")
    results = {}
    for case, action in [
        ("measured_survey", "survey"),
        ("blind_rear", "reverse"),
        ("missing_drum", "survey"),
        ("stale_rear", "reverse"),
        ("blocked_ahead", "forward"),
        ("blocked_pivot", "pivot"),
    ]:
        observation = copy.deepcopy(received)
        if case == "missing_drum":
            del observation["camera_health"]["tool_head"]
        if case == "stale_rear":
            observation["camera_health"]["nav_rear"]["t"] -= 1.0
        if case == "blind_rear":
            observation["camera_health"]["nav_rear"]["valid"] = False
        if case == "blocked_ahead":
            observation["grid"]["blocked"] = True
        if case == "blocked_pivot":
            observation["grid"]["pivot_blocked"] = True

        async def dispatch(ctx, name, args):
            assert name == "camera_survey"
            return json.dumps(observation)

        output = await graph.run(
            definition,
            {"maneuver": action},
            SimpleNamespace(config={}),
            dispatch,
            checks=checks,
        )
        expected = "done" if case == "measured_survey" else "escalate"
        if output["result"] != expected:
            raise AssertionError((case, output))
        results[case] = output["result"]
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument(
        "--rhizome", type=Path, default=Path.home() / "construction-sim/rhizome"
    )
    args = p.parse_args()
    asyncio.run(verify(args.run, args.rhizome))
