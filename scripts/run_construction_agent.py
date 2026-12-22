"""Run a natural-language mission through Rhizome's SDK conversation and MuJoCo."""
import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

DEFAULT_MISSION = (
    "Run the two construction trials on the simulated Gen 3 with its inboard xArm 6 arms. "
    "First chalk both faces of a 4 m partition with a 914 mm doorway centered at the 2 m mark. "
    "Then use the stock rack to place one loose crossbar onto the two supports. "
    "Run both trials and report the measured doorway and bar placement."
)


class Simulator:
    """Operator enabled this isolated mission. No rover transport is configured."""

    def is_enabled(self):
        return True

    def owns_goals(self):
        return True

    def trace(self, line):
        pass  # The structured observer records the complete call and its result.


async def run(args):
    sys.path.insert(0, str(args.rhizome.resolve() / "src"))
    from construction_sim_tools import construction_registry
    from ai_agent.conversation import SdkConversation
    from ai_agent.memory import Memory
    from ai_agent.prompts import L1_SYSTEM_PROMPT
    from ai_agent.tools import ToolContext

    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / "mission.txt").write_text(args.mission + "\n")
    calls = []
    def observe(name, arguments, raw):
        try:
            result = json.loads(raw)
        except (TypeError, ValueError):
            result = raw
        call = dict(tool=name, arguments=arguments, result=result)
        with (out / "calls.jsonl").open("a") as stream:
            stream.write(json.dumps(call) + "\n")
        calls.append(call)

    os.environ["ELEMENT_TASK_OUTPUT_DIR"] = str(out / "trials")
    os.environ["ELEMENT_TASK_VIDEO"] = "1" if args.video else "0"
    memory = Memory(str(out / "memory"))
    ctx = ToolContext(memory, asyncio.Queue(), Simulator(),
                      registry=construction_registry(args.sim_python.absolute(), args.backend.resolve()),
                      observe_tool=observe)
    instructions = (
        "\nFor this session the operator has enabled the isolated construction simulator. "
        "Only the advertised construction tools are connected. Each starts its own fixture. "
        "Use their measured results for your report."
    )
    conv = SdkConversation(client=None, model=args.model, system_prompt=L1_SYSTEM_PROMPT + instructions,
                           memory=memory, tool_ctx=ctx, cwd=str(out))
    await conv.add_user_event(dict(event="operator_msg", details=dict(text=args.mission, source="simulator")))
    try:
        reply = await conv.run_until_quiescent()
    finally:
        if conv._client is not None:
            await conv._client.disconnect()
    (out / "reply.txt").write_text((reply or "") + "\n")
    print(f"Recorded {len(calls)} construction tool calls in {out}", flush=True)
    successful = {c["tool"] for c in calls if isinstance(c["result"], dict) and c["result"].get("ok") is True}
    if not successful:
        raise RuntimeError("No construction tool reported a successful simulation")
    if args.mission == DEFAULT_MISSION and successful != {"mark_partition", "place_rebar"}:
        raise RuntimeError(f"The default mission completed only {sorted(successful)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rhizome", type=Path, required=True)
    p.add_argument("--sim-python", type=Path, required=True)
    p.add_argument("--backend", type=Path, default=Path(__file__).resolve().parents[1] / "mujoco/element_gen3_franka/xarm6_task_backend.py")
    p.add_argument("--video", action="store_true")
    p.add_argument("--output", type=Path, required=True, help="Fresh directory for this mission")
    p.add_argument("--model", default="sonnet")
    p.add_argument("--mission", default=DEFAULT_MISSION)
    asyncio.run(run(p.parse_args()))
