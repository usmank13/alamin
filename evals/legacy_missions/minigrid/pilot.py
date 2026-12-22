"""Run one upstream MiniGrid episode through Rhizome's SDK conversation."""

import argparse
import asyncio
import json
import sys
from pathlib import Path
from importlib.metadata import version

here = Path(__file__).resolve().parent
station = here.parents[1]
sys.path[:0] = [
    str(here / ".deps"),
    str(station / "rhizome/src"),
    str(station / "alamin/scripts"),
]
import gymnasium as gym
import minigrid
from minigrid.core.constants import IDX_TO_OBJECT, IDX_TO_COLOR, STATE_TO_IDX
from ai_agent.conversation import SdkConversation
from ai_agent.memory import Memory
from ai_agent.tools import ToolRegistry, ToolContext
from ai_agent.prompts import L1_SYSTEM_PROMPT
from run_construction_agent import Simulator
from sensed_rebar_tools import definition


def describe(obs):
    def tile(cell):
        typ, color, state = map(int, cell)
        obj = IDX_TO_OBJECT[typ]
        if obj in ("empty", "unseen", "wall"):
            return obj
        label = IDX_TO_COLOR[color] + "-" + obj
        if obj == "door":
            label += "-" + next(k for k, v in STATE_TO_IDX.items() if v == state)
        return label

    return dict(
        facing=["east", "south", "west", "north"][obs["direction"]],
        view=[[tile(c) for c in row] for row in obs["image"].transpose(1, 0, 2)],
    )


async def run(args):
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    env = gym.make(args.env)
    obs, _ = env.reset(seed=args.seed)
    mission = obs["mission"]
    names = [a.name for a in env.unwrapped.actions]
    log = []
    reward = 0.0
    terminated = truncated = False

    async def act(ctx, action):
        nonlocal obs, reward, terminated, truncated
        if terminated or truncated:
            return "Episode finished."
        obs, reward, terminated, truncated, _ = env.step(names.index(action))
        row = dict(
            action=action,
            **describe(obs),
            reward=float(reward),
            terminated=terminated,
            truncated=truncated
        )
        log.append(row)
        with (out / "trace.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")
        return json.dumps(row)

    mem = Memory(str(out / "memory"))
    tool = definition(
        "act",
        "Take one primitive action and see the next local observation.",
        {"action": {"type": "string", "enum": names}},
    )
    ctx = ToolContext(
        mem, asyncio.Queue(), Simulator(), registry=ToolRegistry([tool], {"act": act})
    )
    conv = SdkConversation(
        None,
        "sonnet",
        L1_SYSTEM_PROMPT
        + "\nYou control a MiniGrid robot with act. Each row of view is left to right; rows are farthest to nearest. You occupy the bottom center cell which encodes your inventory. Forward advances one cell. Pickup and toggle affect the cell immediately ahead. Stop on episode termination.",
        mem,
        ctx,
        cwd=str(out),
    )
    start = dict(mission=mission, **describe(obs))
    if args.explain_memory_rule:
        start["task_rule"] = "The reference object is in the starting room. Go to the object of the same type at the end of the hallway."
    (out / "initial.json").write_text(json.dumps(start, indent=2))
    try:
        await conv.add_user_event(
            dict(
                event="operator_msg",
                details=dict(text=json.dumps(start), source="simulator"),
            )
        )
        reply = await conv.run_until_quiescent()
        (out / "reply.txt").write_text(reply or "")
    finally:
        score = dict(
            env=args.env,
            seed=args.seed,
            version=version("minigrid"),
            model="sonnet",
            actions=len(log),
            reward=float(reward),
            terminated=terminated,
            truncated=truncated,
            success=bool(terminated and reward > 0),
        )
        (out / "score.json").write_text(json.dumps(score, indent=2))
        env.close()
        if conv._client:
            await conv._client.disconnect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--explain-memory-rule", action="store_true")
    parser.add_argument("env")
    parser.add_argument("seed", type=int)
    parser.add_argument("output", type=Path)
    asyncio.run(run(parser.parse_args()))
