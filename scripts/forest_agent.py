"""Give Rhizome's SDK conversation sensor and motion tools on one persistent forest sim."""

import argparse
import asyncio
import json
import os
from pathlib import Path
import sys
from run_construction_agent import Simulator
from run_sensed_rebar import recorder

MISSION = """Treat the forest understory in the marked rectangle x=-4 to +4 m, y=-2.1 to +2.1 m. Convert accessible grass, shrubs and small saplings to surface mulch. Preserve mature trees and avoid rocks. Inspect the camera and obstacle grid, plan adjoining swaths using the 1.48 m head, and run them. Segment or reposition if blocked. Stop when accessible swaths have been treated or you cannot proceed safely. Report the actual strips and any untreated portion. There is no row guidance."""


async def mission(args):
    base = Path.home() / "construction-sim"
    sys.path.insert(0, str(base / "rhizome/src"))
    from ai_agent.conversation import SdkConversation
    from ai_agent.memory import Memory
    from ai_agent.prompts import L1_SYSTEM_PROMPT
    from ai_agent.tools import ToolContext, ToolRegistry, _IMPLS
    from sensed_rebar_tools import definition

    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / "mission.txt").write_text(MISSION + "\n")
    log = (out / "physics.log").open("w")
    env = {**os.environ, "MUJOCO_GL": "egl", "OPENBLAS_NUM_THREADS": "1"}
    proc = await asyncio.create_subprocess_exec(
        str(args.sim_python),
        "-u",
        str(Path(__file__).with_name("forest_mission.py")),
        str(out),
        str(args.field.resolve()),
        str(args.robot.resolve()),
        stderr=log,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        limit=4000000,
        env=env,
    )
    lock = asyncio.Lock()

    async def read(timeout):
        wire = await asyncio.wait_for(proc.stdout.readline(), timeout)
        if not wire:
            raise RuntimeError(
                "Forest simulator exited. See " + str(out / "physics.log")
            )
        return json.loads(wire)

    async def command(name, **params):
        async with lock:
            proc.stdin.write((json.dumps(dict(op=name, **params)) + "\n").encode())
            await proc.stdin.drain()
            return await read(300)

    def tool(name):
        async def serve(ctx, **params):
            r = await command(name, **params)
            images = r.pop("images", [])
            blocks = [dict(type="text", text=json.dumps(r, allow_nan=False))]
            for im in images:
                blocks.append(
                    dict(
                        type="image",
                        source=dict(type="base64", media_type="image/jpeg", data=im),
                    )
                )
            return blocks

        return serve

    num = {"type": "number"}
    defs = [
        definition(
            "inspect_forest",
            "Observe the masticator five-camera contact sheet, odometry, drum, and directional obstacle grid.",
        ),
        definition(
            "camera_survey",
            "Acquire a synchronized fresh set of camera health and obstacle-grid readings.",
        ),
        definition(
            "view_camera",
            "Inspect one full camera frame.",
            {
                "camera": {
                    "type": "string",
                    "enum": [
                        "nav_front",
                        "nav_rear",
                        "nav_left",
                        "nav_right",
                        "tool_head",
                    ],
                }
            },
        ),
        definition(
            "treat_strip",
            "Treat ONE straight east/west strip in plot coordinates. Specify drum centre y_m (within ±1.36 m) and start_x/end_x (within ±4 m). The 1.776 m machine envelope is wider than the 1.48 m cut; leave extra clearance for the housing on both sides. Choose initial lanes about 0.15 m inside the theoretical edge limit, then inspect any edge gaps before another pass. The driver stages with the head off, faces along the line, engages the rotor, follows the segment with native LocalControl, then stops. Each call returns its actual end pose and reason. The grid can interrupt a leg. Select the adjoining strip or recovery yourself.",
            {"y_m": num, "start_x": num, "end_x": num},
        ),
        definition(
            "transit",
            "Move the chassis centre to an operator-selected odometry point with head OFF. Turns to face the travel direction, chooses forward or reverse, checks that travel direction with the camera grid, then stops. Use to recover or stage around an obstruction.",
            {"x_m": num, "y_m": num},
        ),
    ]
    try:
        ready = await read(180)
        if not ready.get("ready"):
            raise RuntimeError(str(ready))
        memory = Memory(str(out / "memory"))

        async def run_skill(ctx, name, maneuver):
            if name != "forest-camera-check":
                raise ValueError("This carrier has forest-camera-check installed.")
            return await _IMPLS["run_skill"](ctx, name, args={"maneuver": maneuver})

        skill_def = definition(
            "run_skill",
            "Walk the installed Rhizome forestry camera-check graph.",
            {
                "name": {"type": "string", "enum": ["forest-camera-check"]},
                "maneuver": {
                    "type": "string",
                    "enum": ["survey", "reverse", "pivot", "forward"],
                },
            },
        )
        registry = ToolRegistry(
            [*defs, skill_def],
            {**{d["name"]: tool(d["name"]) for d in defs}, "run_skill": run_skill},
        )
        ctx = ToolContext(
            memory,
            asyncio.Queue(),
            Simulator(),
            registry=registry,
            observe_tool=recorder(out),
        )
        conv = SdkConversation(
            None,
            args.model,
            L1_SYSTEM_PROMPT
            + "\nYou operate a simulated tracked forestry carrier with a front drum. Start with run_skill forest-camera-check (survey) and inspect_forest. Use the maneuver-specific checks for recoveries, and view_camera for ambiguous objects. Use only the supplied mission tools. Treatment coordinates refer to the drum, transit coordinates to the chassis. Grid unavailable or blocked is a reason to stop a translation. Observe after unexpected stops. Report any observed hazards, remaining gaps and uncertainty. Camera clearance cannot certify that the housing never grazed an obstacle. A swath estimate is not a measured cut count.",
            memory,
            ctx,
            cwd=str(out),
        )
        await conv.add_user_event(
            dict(event="operator_msg", details=dict(text=MISSION, source="simulator"))
        )
        try:
            reply = await conv.run_until_quiescent()
            (out / "reply.txt").write_text((reply or "") + "\n")
        finally:
            if conv._client:
                await conv._client.disconnect()
        await command("finish")
    finally:
        proc.stdin.close()
        await proc.wait()
        log.close()
    if proc.returncode:
        raise RuntimeError(f"Simulation exited with {proc.returncode}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    runs = Path.home() / "construction-sim/runs/forest-masticator"
    p.add_argument("output", type=Path)
    p.add_argument("--robot", type=Path, default=runs / "robot-bogie")
    p.add_argument("--field", type=Path, default=runs.parent / "forest-inicio-weeds")
    p.add_argument("--model", default="sonnet")
    p.add_argument(
        "--sim-python", type=Path, default=Path.home() / "roy/le-wm/.venv/bin/python"
    )
    asyncio.run(mission(p.parse_args()))
