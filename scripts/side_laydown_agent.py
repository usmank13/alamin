"""Run a single Claude SDK session to navigate, shuttle and seat steel in a side laydown."""
import argparse
import asyncio
import base64
from contextlib import redirect_stdout
import importlib
import json
import math
from pathlib import Path
import sys

from compare_sensed_harness import Trial, run
from sensed_rebar_tools import RebarSession, definition

ROOT = Path(__file__).resolve().parents[1]
SKILL = "side-laydown"
MISSION = (
    "Complete the side-laydown delivery job. Collect three loose bars from the shared stock dock "
    "(0.0, 0.0, 0 degrees) and install one across the marked supports at each of the three delivery "
    "docks: (1.80, 2.05, 90 degrees), (1.80, 2.30, 90 degrees), and (1.80, 2.55, 90 degrees). "
    "Dock coordinates are absolute x and y in metres and yaw in degrees. Choose your route and dock "
    "order, navigate to the source before picking, and carry one physical bar per trip. Inspect at "
    "each stop, choose which observed stock or empty gap to work, and verify the result from sensors. "
    "If an operation fails, inspect and choose the recovery. Use the installed side-laydown procedure. "
    "Report the measured outcome and any uncertain placements."
)
INDEX = {"type": "integer", "minimum": 0}


def valid_index(index):
    return type(index) is int and index >= 0


def valid_graph(args):
    values = args.get("args")
    return (set(args) == {"name","args"} and args["name"] == SKILL and isinstance(values,dict)
            and set(values) == {"operation","index"} and values["operation"] in ("pick","place")
            and valid_index(values["index"]))


def graph_registry(registry):
    from ai_agent.tools import ToolRegistry, _IMPLS

    async def run_skill(ctx, name, args):
        if not valid_graph({"name":name,"args":args}):
            raise ValueError("Choose pick or place and the observed zero-based index.")
        return await _IMPLS["run_skill"](ctx, name, args=args)
    graph = definition("run_skill", "Execute one sensor-verified pick or place at the current dock. Choose "
                       "the requested operation and the camera-observed stock or gap index. You own "
                       "navigation, index selection, retries and completion of the whole work order.",
                       {"name":{"type":"string","enum":[SKILL]}, "args":{"type":"object","properties":{
                           "operation":{"type":"string","enum":["pick","place"]},"index":INDEX},
                           "required":["operation","index"],"additionalProperties":False}})
    return ToolRegistry([*registry.definitions,graph], {**registry.implementations,"run_skill":run_skill})


class SideSession(RebarSession):
    worker_script = Path(__file__).resolve()

    def __init__(self, *args):
        from ai_agent.tools import ToolRegistry
        super().__init__(*args)
        self.registry = ToolRegistry([
            definition("inspect", "Capture the current RGB-D camera. Returns the annotated JPEG, observed "
                       "stock, gaps, carried-bar evidence, arm encoders and chassis localization."),
            definition("navigate", "Drive to an absolute work-order pose in metres and degrees. "
                       "A wheel controller selects a clear route. Inspect the new docking location.",
                       {key:{"type":"number"} for key in ("x_m","y_m","yaw_deg")}),
            definition("pick", "Pick one stock bar at the current dock using its zero-based current stock "
                       "index. Return visual and encoder verification after lifting to carry.",
                       {"stock_index":INDEX}),
            definition("place", "Place the carried steel into the currently observed gap selected by its "
                       "zero-based gap index. Return camera and encoder evidence.", {"gap_index":INDEX})
        ], {"inspect":self._inspect,"navigate":self.navigate,"pick":self.pick,"place":self.place})

    async def navigate(self, ctx, x_m, y_m, yaw_deg):
        args = dict(x_m=x_m,y_m=y_m,yaw_deg=yaw_deg)
        if not all(type(v) in (int,float) and math.isfinite(v) for v in args.values()):
            raise ValueError("Specify finite x_m, y_m and yaw_deg.")
        return json.dumps(await self._request("navigate",**args), allow_nan=False)

    async def pick(self, ctx, stock_index):
        if not valid_index(stock_index):
            raise ValueError("Choose an observed zero-based stock index.")
        return json.dumps(await self._request("pick",stock_index=stock_index), allow_nan=False)

    async def place(self, ctx, gap_index):
        if not valid_index(gap_index):
            raise ValueError("Choose an observed zero-based gap index.")
        return json.dumps(await self._request("place",gap_index=gap_index), allow_nan=False)


def worker(backend, seed, video):
    channel = sys.stdout
    def send(**value):
        print(json.dumps(value, allow_nan=False),file=channel,flush=True)

    with redirect_stdout(sys.stderr):
        sys.path.insert(0,str(backend.parent))
        world_type = importlib.import_module(backend.stem).SideLaydownWorld
        from side_laydown_skills import SideLaydownSkills
        world = world_type(seed,video_path=None)
        if video is not None:
            # Record integration state for the independent video renderer.
            world._trace_file = video.with_name("side_laydown_physics.npz")
        try:
            sensors = SideLaydownSkills(world)
            send(ok=True,value={"ready":True})
            for line in sys.stdin:
                try:
                    cmd = json.loads(line)
                    action = cmd.pop("action")
                    if action == "inspect":
                        observation,jpeg = sensors.camera()
                        result = dict(observation,jpeg=base64.b64encode(jpeg).decode("ascii"))
                    elif action == "navigate":
                        world.navigate_pose(**cmd)
                        result = {"encoders":world.state()}
                    elif action == "pick":
                        result = sensors.pick(cmd["stock_index"])
                    elif action == "place":
                        result = sensors.place(cmd["gap_index"])
                    elif action == "score":
                        result = world.finish()
                    else:
                        raise ValueError("Unknown side-laydown operation")
                    send(ok=True,value=result)
                except (ValueError,RuntimeError,IndexError) as exc:
                    send(ok=False,error=str(exc))
        finally:
            world.shutdown()


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worker",type=Path)
    p.add_argument("--mode",choices=("stock","graph"))
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--output",type=Path)
    p.add_argument("--video",nargs="?",const=True,default=False)
    p.add_argument("--model",default="claude-sonnet-5-5")
    p.add_argument("--backend",type=Path,default=Path(__file__).with_name("side_laydown.py"))
    p.add_argument("--rhizome",type=Path,default=ROOT.parent/"rhizome")
    p.add_argument("--skill",type=Path,default=ROOT/"skills"/SKILL/"SKILL.md")
    p.add_argument("--sim-python",type=Path,default=Path.home()/"alamin/.venv/bin/python")
    p.set_defaults(miss_first_close=False)
    args=p.parse_args()
    if args.worker:
        worker(args.worker.resolve(),args.seed,Path(args.video) if args.video else None)
    else:
        if not args.output or not args.mode:
            p.error("Specify --mode and a fresh --output directory.")
        scenario = Trial(mission=MISSION,skill=SKILL,robot_tools=frozenset(
            "mcp__rover__"+n for n in ("inspect","navigate","pick","place")),
            simulator_prompt="\nUse the isolated side-laydown robot's RGB-D camera, localization and controls.",
            graph_prompt="\nUse run_skill with name side-laydown and args containing operation and index "
                         "for your selected pickup or placement. You choose each navigation destination, "
                         "stock/gap index and recovery using the reported observations.",
            session_type=SideSession,graph_registry=graph_registry,graph_input_allowed=valid_graph)
        asyncio.run(run(args, scenario))
