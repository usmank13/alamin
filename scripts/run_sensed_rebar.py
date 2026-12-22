"""Run one blinded rebar transfer with Rhizome's live agent and score it after disconnect."""
import argparse
import asyncio
import base64
import json
from pathlib import Path
import sys

from run_construction_agent import Simulator

MISSION = (
    "There is a loose crossbar on the stock rack. Use your sensors to locate it. "
    "Pick it up near its center, lift it at least 80 mm clear of the rack, then place it across both supports within 10 mm of their midpoint and within 5 degrees of square, "
    "release it, and retract. Inspect after lifting to check whether the bar moved "
    "with the gripper. Inspect again after releasing and retracting. If the first grasp "
    "misses, use what you see to retry. Report success or uncertainty from sensor evidence."
)


def recorder(out):
    sequence = 0

    def save(name, arguments, raw):
        nonlocal sequence
        sequence += 1
        blocks = raw if isinstance(raw, list) else [{"type": "text", "text": raw}]
        observations = []
        for block in blocks:
            if block["type"] == "image":
                file = f"camera-{sequence:03d}.jpg"
                (out / file).write_bytes(base64.b64decode(block["source"]["data"], validate=True))
                observations.append({"image": file})
            else:
                value = block.get("text", "")
                try:
                    value = json.loads(value)
                except (ValueError, TypeError):
                    pass
                observations.append(value)
        with (out / "agent-calls.jsonl").open("a") as stream:
            stream.write(json.dumps(dict(step=sequence,tool=name,arguments=arguments,
                                         observations=observations),allow_nan=False) + "\n")
    return save


async def run(args):
    sys.path.insert(0, str(args.rhizome.resolve() / "src"))
    from ai_agent.conversation import SdkConversation
    from ai_agent.memory import Memory
    from ai_agent.prompts import L1_SYSTEM_PROMPT
    from ai_agent.tools import ToolContext
    from sensed_rebar_tools import RebarSession

    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / "mission.txt").write_text(MISSION + "\n")
    memory = Memory(str(out / "memory"))
    async with RebarSession(args.sim_python.absolute(), args.backend.resolve(), out, args.seed, video=True, miss_first_close=args.miss_first_close) as session:
        ctx = ToolContext(memory, asyncio.Queue(), Simulator(),
                          registry=session.registry, observe_tool=recorder(out))
        conv = SdkConversation(client=None, model=args.model, memory=memory, tool_ctx=ctx, cwd=str(out),
            system_prompt=L1_SYSTEM_PROMPT + "\nThe operator has enabled the parked inboard xArm construction simulator. "
            "Use only the advertised sensor and arm tools. One scene persists for the entire mission. "
            "Perform one motion at a time. Use the documented angle convention and sensor units. "
            "The navigation tools and field skills do not apply to this workstation.")
        await conv.add_user_event(dict(event="operator_msg",details=dict(text=MISSION,source="simulator")))
        try:
            reply = await conv.run_until_quiescent()
            (out / "reply.txt").write_text((reply or "") + "\n")
        finally:
            if conv._client is not None:
                await conv._client.disconnect()
            score = await session.score()
            (out / "score.json").write_text(json.dumps(score,indent=2,allow_nan=False) + "\n")
        print("Post-session evaluator:",json.dumps(score),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rhizome",required=True,type=Path)
    p.add_argument("--sim-python",required=True,type=Path)
    p.add_argument("--backend",type=Path,default=Path(__file__).with_name("sensed_rebar_physics.py"))
    p.add_argument("--miss-first-close",action="store_true",help="Inject a single dropped gripper command; score after the blind trial")
    p.add_argument("--seed",required=True,type=int)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--model",default="sonnet")
    asyncio.run(run(p.parse_args()))
