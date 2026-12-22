"""Native Rhizome node with the registered truck tools on the live sim socket."""

import asyncio, importlib.util, json, os, sys
from pathlib import Path
from types import SimpleNamespace
from pyzome import core

here = Path(__file__).resolve().parent
out = Path(sys.argv[2])
field_path = Path(os.environ["HAUL_FIELD"])


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


async def command(op, **params):
    reader, writer = await asyncio.open_unix_connection(
        str(out / "bench.sock"), limit=8000000
    )
    try:
        writer.write(json.dumps(dict(op=op, **params)).encode() + b"\n")
        await writer.drain()
        response = json.loads(await reader.readline())
        if "odom_xy_m" in response:
            tmp = out / "pose.tmp"
            tmp.write_text(
                json.dumps([*response["odom_xy_m"], response["heading_deg"]])
            )
            tmp.replace(out / "current-pose.json")
        return response
    finally:
        writer.close()
        await writer.wait_closed()


if sys.argv[1] == "agent":
    from live_agent import truck_registry
    from ai_agent.tools import TOOL_DEFS, _IMPLS
    from run_sensed_rebar import recorder

    mod = load("truck_agent", here.parents[1] / "rhizome/src/ai_agent/ai_agent.main.py")

    class HaulNode(mod.AiAgent):
        async def _agent_loop(self, ctx):
            ctx.registry = truck_registry(
                command,
                SimpleNamespace(field=field_path, planner=True, spotter=True),
                json.loads((field_path / "field.json").read_text()),
            )
            for d in TOOL_DEFS:
                if d["name"] in ("remember", "memory_read", "memory_write"):
                    ctx.registry.definitions.append(d)
                    ctx.registry.implementations[d["name"]] = _IMPLS[d["name"]]
            ctx.observe_tool = recorder(out)
            self._conversation.system_prompt += " Use inspect_truck for RGB and instruments. Inspect rear before reversing. After the road checkpoint use plan_maneuver. Execute shape and stage in order and reassess at the actual stopping pose. Use run_skill haul-spot immediately before raising and inspect the bed after discharge."
            return await super()._agent_loop(ctx)

    HaulNode().Run()
else:
    import math

    def publish(node):
        p = out / "current-pose.json"
        if p.exists():
            x, y, deg = json.loads(p.read_text())
            a = math.radians(deg) / 2
            node.Publish(
                "/odom",
                core.OdometryMsg(
                    dict(
                        pose=dict(
                            frame="odom", x=x, y=y, qw=math.cos(a), qz=math.sin(a)
                        )
                    )
                ),
            )

    supervisor = load("native_supervisor", here.parent / "fetch-reach/node_eval.py")
    supervisor.supervise(
        __file__, publish, operator_name="haul_operator", body_size=(12.4, 3.66)
    )
