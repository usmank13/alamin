"""Give Rhizome's SDK conversation sensor and motion tools on one persistent truck sim."""

import argparse
import asyncio
import json
import os
from pathlib import Path
import sys
from run_construction_agent import Simulator
from run_sensed_rebar import recorder

MISSION = """The truck starts partially loaded. Collect one additional bucket of loose soil at the excavator and deliver the entire load to the marked receiving pad beside the trench. Pick up at the excavator (-19.73, 2.73) facing down the road, pass road survey point (-7, 0.3), approach beyond the pad, and reverse at least 2 m to position the tailgate. A cyan outline with a yellow center X marks the 7.2 x 5.1 m pad centered at (9, -4.6). The tailgate is 4.62 m behind the truck center and discharged material travels farther aft. Lower the bed and park at (23.95, 2.62). Preserve the trench and roadside fixtures. Use cameras and instruments to check your work and report uncertainties."""


def truck_registry(command, args, field):
    from ai_agent.tools import ToolRegistry, _IMPLS
    from sensed_rebar_tools import definition
    x, y = field["pad"]
    hx, hy = field["pad_half"]
    bounds_by_edge = dict(west=x-hx, east=x+hx, south=y-hy, north=y+hy)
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

    def enum(*choices):
        return {"type": "string", "enum": list(choices)}

    defs = [
        definition(
            "inspect_truck",
            "Capture truck RGB view(s) and instrument readings.",
            {"camera": enum("all", "front", "rear", "left", "right", "bed")},
        ),
        definition(
            "drive_waypoint",
            "Drive the truck center toward one site-coordinate waypoint in meters. Bounded steering and directional depth guard may stop short. Inspect rear or all immediately before each reverse command.",
            {"x_m": num, "y_m": num, "gear": enum("forward", "reverse")},
        ),
        definition(
            "request_load",
            "Radio the excavator to swing over your stationary bed and release one load.",
        ),
        definition(
            "set_hoist",
            "Raise or lower the articulated bed and tailgate while stationary.",
            {"action": enum("raise", "lower")},
        ),
    ]
    implementations = {d["name"]: tool(d["name"]) for d in defs}
    if args.spotter:
        envelope = json.loads(
            (args.field / "spotter_calibration.json").read_text()
        )["envelope"]

        async def spot(ctx, name):
            try:
                previous = json.loads(
                    ctx.memory.read("haul-survey").split("---", 2)[-1]
                )
            except FileNotFoundError:
                previous = {}
            result = json.loads(
                await _IMPLS["run_skill"](
                    ctx,
                    name,
                    args={
                        "edges_m": previous.get("edges_m", {}),
                        "envelope": envelope,
                        "nominal_bounds": bounds_by_edge,
                    },
                )
            )
            if "vars" in result:
                ctx.memory.write(
                    "haul-survey",
                    "mission",
                    "Observed pad boundaries and latest positioning fix",
                    json.dumps(result["vars"]),
                )
            return json.dumps(result)

        defs.extend(
            [
                definition(
                    "survey_paint",
                    "Measure visible cyan boundary coordinates through calibrated RGB-D.",
                ),
                definition(
                    "run_skill",
                    "Run the haul-spot graph and recall previous georeferenced boundary sightings.",
                    {"name": enum("haul-spot")},
                ),
            ]
        )
        implementations.update(survey_paint=tool("survey_paint"), run_skill=spot)
    if args.planner:
        from haul_approach import propose, straight_back

        async def maneuver(ctx):
            fix = await command("survey_paint")
            bounds = list(bounds_by_edge.values())
            try:
                last = json.loads(
                    ctx.memory.read("haul-survey").split("---", 2)[-1]
                )["edges_m"]
                bounds = [
                    last.get(k, {}).get("coordinate", v)
                    for k, v in zip(("west", "east", "south", "north"), bounds)
                ]
            except FileNotFoundError:
                pass
            xy = fix["odom_xy_m"]
            heading = fix["heading_deg"]
            back = straight_back(xy, heading, bounds, envelope)
            approach = propose(
                xy,
                heading,
                [(bounds[0] + bounds[1]) / 2, (bounds[2] + bounds[3]) / 2],
                bounds,
                envelope,
            )
            report = dict(
                pose=[*xy, heading],
                straight_back=back,
                approach=approach,
                guidance="If straight_back has positive margin, inspect the rear then use that waypoint. Otherwise execute the shape waypoint and forward stage of the approach in order. At stage or an early depth stop, re-evaluate from your actual pose. If no candidate works, regain open road before replanning. This planner checks geometry. Use live depth interlocks for obstacles.",
            )
            ctx.memory.write(
                "haul-maneuver",
                "mission",
                "Latest staging proposal",
                json.dumps(report),
            )
            return json.dumps(report)

        defs.append(
            definition(
                "plan_maneuver",
                "Evaluate kinematically reachable staging and straight backing poses from current odometry and the remembered target.",
            )
        )
        implementations["plan_maneuver"] = maneuver
    registry = ToolRegistry(defs, implementations)
    return registry


async def mission(args):
    base = Path.home() / "construction-sim"
    sys.path.insert(0, str(base / "rhizome/src"))
    from ai_agent.conversation import SdkConversation
    from ai_agent.memory import Memory
    from ai_agent.prompts import L1_SYSTEM_PROMPT
    from ai_agent.tools import ToolContext

    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    field = json.loads((args.field / "field.json").read_text())
    x, y = field["pad"]
    hx, hy = field["pad_half"]
    dispatch = args.mission.format(pad_x=x, pad_y=y, pad_width=2*hx, pad_height=2*hy)
    if not (args.field / "tipper").is_dir():
        dispatch = dispatch.replace(
            "A cyan outline with a yellow center X marks the",
            "Four cyan paint marks bound the",
        )
    (out / "mission.txt").write_text(dispatch + "\n")
    log = (out / "physics.log").open("w")
    env = {**os.environ, "MUJOCO_GL": "egl", "OPENBLAS_NUM_THREADS": "1"}
    proc = await asyncio.create_subprocess_exec(
        str(args.sim_python),
        "-u",
        str(args.sim_entry.resolve()),
        str(out),
        str(args.field.resolve()),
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
                "Truck simulator exited. See " + str(out / "physics.log")
            )
        return json.loads(wire)

    async def command(name, **params):
        async with lock:
            proc.stdin.write((json.dumps(dict(op=name, **params)) + "\n").encode())
            await proc.stdin.drain()
            return await read(1200)

    try:
        ready = await read(600 if args.sim_entry.name == "isaac_dispatch_boot.py" else 180)
        if not ready.get("ready"):
            raise RuntimeError(str(ready))
        memory = Memory(str(out / "memory"))
        registry = truck_registry(command, args, field)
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
            + "\nOperate the simulated dump truck using the supplied tools. Coordinates use +X east and +Y north, yaw zero east. A waypoint applies to the truck center. Observe cameras and returned instruments before choosing maneuvers. Use the rear camera before backing and inspect the bed after discharge. You have no external spotter. Record any work you cannot verify."
            + (
                " Use run_skill haul-spot as you approach and immediately before raising. Use its footprint margin and previous sightings to position the discharge; re-observe after motion."
                if args.spotter
                else ""
            )
            + (
                " After the road checkpoint, call plan_maneuver before choosing your approach. Execute its shape and stage waypoints, recheck at the actual stopping pose, and check haul-spot before tipping."
                if args.planner
                else ""
            ),
            memory,
            ctx,
            cwd=str(out),
        )
        await conv.add_user_event(
            dict(event="operator_msg", details=dict(text=dispatch, source="simulator"))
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
    runs = Path.home() / "construction-sim/runs/haul"
    p.add_argument("output", type=Path)
    upgraded = runs.parent / "haul-site-aggregate"
    p.add_argument(
        "--field",
        type=Path,
        default=upgraded if upgraded.is_dir() else runs.parent / "haul-site-v2",
    )
    modes = p.add_mutually_exclusive_group()
    for mode in ("direct", "spotter", "planner"):
        modes.add_argument("--" + mode, action="store_const", const=mode, dest="mode")
    p.add_argument("--sim-entry", type=Path, default=Path(__file__).with_name("live_sim.py"))
    p.add_argument("--model", default="sonnet")
    p.add_argument(
        "--sim-python", type=Path, default=Path.home() / "roy/le-wm/.venv/bin/python"
    )
    p.add_argument("--mission", default=MISSION)
    args = p.parse_args()
    calibrated = (args.field / "spotter_calibration.json").is_file()
    mode = args.mode or ("planner" if calibrated else "direct")
    args.planner = mode == "planner"
    args.spotter = mode != "direct"
    if args.spotter and not calibrated:
        p.error("This mode requires spotter_calibration.json in the selected field")
    asyncio.run(mission(args))
