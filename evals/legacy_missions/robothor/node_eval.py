import importlib.util
import json
import math
import sys
from pathlib import Path
from pyzome import core
from interface import DEFS, call

here = Path(__file__).resolve().parent
out = Path(sys.argv[2])


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def publish(node):
    p = json.loads((out / "pose.json").read_text())
    yaw = p["yaw"]
    node.Publish(
        "/odom",
        core.OdometryMsg(
            dict(
                pose=dict(
                    frame="odom",
                    x=p["x"],
                    y=p["y"],
                    qw=math.cos(yaw / 2),
                    qz=math.sin(yaw / 2),
                )
            )
        ),
    )


def agent():
    from ai_agent.tools import TOOL_DEFS, _IMPLS, ToolRegistry

    mod = load("robot_agent", here.parents[1] / "rhizome/src/ai_agent/ai_agent.main.py")

    class NavNode(mod.AiAgent):
        async def _agent_loop(self, ctx):
            async def inspect(ctx):
                return call(out, "inspect") + [
                    dict(type="text", text=ctx.world.digest())
                ]

            async def drive(ctx, action, count=1):
                if not ctx.agent.is_enabled():
                    return "[refused: disabled]"
                return call(out, "drive", action=action, count=count)

            names = {"remember", "run_skill", "memory_read", "memory_write"}
            ctx.registry = ToolRegistry(
                DEFS + [d for d in TOOL_DEFS if d["name"] in names],
                dict({n: _IMPLS[n] for n in names}, inspect=inspect, drive=drive),
            )

            def record(name, args, result):
                with (out / "tools.jsonl").open("a") as f:
                    f.write(
                        json.dumps(
                            dict(
                                tool=name,
                                args=args,
                                result=(
                                    result if isinstance(result, str) else "observation"
                                ),
                            )
                        )
                        + "\n"
                    )

            ctx.observe_tool = record
            self._conversation.system_prompt += " This robot uses RoboTHOR controls. Read skills/robothor-search. The graph accepts action and count. You may keep landmarks with remember. Use inspect after graph moves."
            return await super()._agent_loop(ctx)

    NavNode().Run()


if sys.argv[1] == "agent":
    agent()
else:
    load("native_supervisor", here.parent / "fetch-reach/node_eval.py").supervise(
        __file__, publish
    )
