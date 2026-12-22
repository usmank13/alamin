"""Paired camera-only FetchReach evaluation with shared controls and scoring."""

import argparse
import asyncio
import base64
import io
import json
import os
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
station = here.parents[1]
sys.path[:0] = [
    str(here / ".deps"),
    str(station / "rhizome/src"),
    str(station / "alamin/scripts"),
]
os.environ.setdefault("MUJOCO_GL", "egl")
import gymnasium as gym
import gymnasium_robotics
import mujoco
import numpy as np
from PIL import Image, ImageDraw
from ai_agent.conversation import SdkConversation, mcp_content
from ai_agent.memory import Memory
from ai_agent.prompts import L1_SYSTEM_PROMPT
from ai_agent.tools import ToolContext, ToolRegistry
from run_construction_agent import Simulator
from sensed_rebar_tools import definition
from claude_agent_sdk import (
    ClaudeAgentOptions,
    ClaudeSDKClient,
    create_sdk_mcp_server,
    tool,
)

TASK = """Move the green gripper marker to the red 3D goal. Use inspect to see two RGB cameras and move to send one Cartesian displacement. Positive X is right in both views, positive Y is up in the overhead view, and positive Z is up in the side view. One unit on an axis commands about 5 cm. Goal diameter is 4 cm. Use the images to judge alignment. When you believe you are within 5 cm in 3D, finish your turn to hold position. You have 20 move commands."""


async def run(kind, seed, out):
    out.mkdir(parents=True, exist_ok=False)
    env = gym.make("FetchReach-v4")
    obs, _ = env.reset(seed=seed)
    raw = env.unwrapped
    raw.model.site("robot0:grip").rgba[:] = [0, 1, 0, 1]
    renderer = mujoco.Renderer(raw.model, height=320, width=400)
    trace = []
    actions = []

    def capture():
        raw._render_callback()
        panel = Image.new("RGB", (800, 344))
        for i, (label, elevation) in enumerate([("Overhead", -89), ("Side", -7)]):
            cam = mujoco.MjvCamera()
            cam.lookat[:] = [1.34, 0.75, 0.53]
            cam.distance = 0.86
            cam.azimuth = 90
            cam.elevation = elevation
            renderer.update_scene(raw.data, camera=cam)
            panel.paste(Image.fromarray(renderer.render()), (400 * i, 24))
            ImageDraw.Draw(panel).text((400 * i + 10, 5), label)
        return panel

    def save_frame():
        path = out / f"frame-{len(actions):03}.jpg"
        capture().save(path, quality=90)
        return path

    def pictures():
        data = (out / f"frame-{len(actions):03}.jpg").read_bytes()
        return [
            dict(
                type="image",
                source=dict(
                    type="base64",
                    media_type="image/jpeg",
                    data=base64.b64encode(data).decode(),
                ),
            )
        ]

    async def inspect(ctx):
        trace.append(dict(tool="inspect", step=len(actions)))
        blocks = pictures()
        if kind == "rhizome-graph":
            blocks.append(dict(type="text",text=ctx.world.digest()))
        return blocks

    async def move(ctx, x, y, z):
        nonlocal obs
        cmd = np.array([x, y, z, 0], dtype=float)
        if not np.isfinite(cmd).all() or np.any(abs(cmd) > 1):
            return "Each axis must lie in [-1,1]."
        if len(actions) >= 20:
            return "Move budget exhausted. Finish the episode."
        obs, *_ = env.step(cmd)
        actions.append(cmd.tolist())
        path = save_frame()
        trace.append(dict(tool="move", command=cmd[:3].tolist(), frame=path.name))
        blocks = pictures()
        if kind in ("rhizome-full", "rhizome-graph", "rhizome-node"):
            blocks.append(
                dict(type="text", text=json.dumps({"move_count": len(actions)}))
            )
        return blocks

    axis = dict(type="number", minimum=-1, maximum=1)
    defs = [
        definition("inspect", "Inspect the latest camera pair."),
        definition("move", "One Fetch Cartesian action.", {k: axis for k in "xyz"}),
    ]
    impl = dict(inspect=inspect, move=move)
    save_frame()
    initial = float(np.linalg.norm(obs["achieved_goal"] - obs["desired_goal"]))
    try:
        if kind == "rhizome-node":
            import socket
            with socket.socket(socket.AF_UNIX) as server:
                server.bind(str(out / "bench.sock"))
                server.listen()
                while True:
                    conn, _ = server.accept()
                    with conn, conn.makefile("rwb") as wire:
                        req = json.loads(wire.readline())
                        if req["op"] == "finish":
                            reply = req["reply"]
                            wire.write(b'"ok"\n')
                            break
                        result = pictures() if req["op"] == "inspect" else await move(None, **req["args"])
                        if req["op"] == "inspect":
                            trace.append(dict(tool="inspect",step=len(actions)))
                        wire.write(json.dumps(result).encode()+b"\n")
            (out/"bench.sock").unlink()
        elif kind in ("rhizome", "rhizome-full", "rhizome-graph"):
            memory = Memory(str(out / "memory"))
            instructions = L1_SYSTEM_PROMPT
            world = None
            if kind in ("rhizome-full", "rhizome-graph"):
                from ai_agent.tools import TOOL_DEFS, _IMPLS
                from ai_agent.world import WorkingMemory

                memory = Memory(str(out.parent / "persistent-memory"))
                world = WorkingMemory(0.3, 0.3)
                names = {"remember", "run_skill", "memory_write", "memory_read"}
                defs += [d for d in TOOL_DEFS if d["name"] in names]
                impl.update({n: _IMPLS[n] for n in names})
                instructions += (
                    " Read skills/fetch-reach with memory_read and use run_skill(fetch-reach) "
                    "for visual corrections and the final hold decision. Inspect after a graph move. "
                    "Read prior camera lessons from fetch-camera if indexed. At the end save transferable "
                    "camera lessons under fetch-camera using memory_write. Each target is new."
                )

            if kind == "rhizome-graph":
                # Dispatch can still execute move inside the graph. The SDK advertises
                # only the skill as the motion entry point for this condition.
                defs = [d for d in defs if d["name"] != "move"]
                instructions += " Motion in this deployment is graph-controlled. Submit your visual estimates or probe via run_skill, then inspect. On stop, document what was and was not observable."
            def observe(name, args, result):
                if name not in ("inspect", "move"):
                    trace.append(dict(tool=name, args=args, result=result))

            ctx = ToolContext(
                memory,
                asyncio.Queue(),
                Simulator(),
                world=world,
                registry=ToolRegistry(defs, impl),
                observe_tool=observe,
            )
            conv = SdkConversation(
                None, "sonnet", instructions, memory, ctx, cwd=str(out)
            )
            try:
                await conv.add_user_event(
                    dict(
                        event="operator_msg",
                        details=dict(text=TASK, source="simulator"),
                    )
                )
                if kind == "rhizome-graph" and (Path(memory.root)/"fetch-camera.md").exists():
                    await conv.add_user_event(dict(event="operator_msg",details=dict(text="Read the saved fetch-camera lesson before deciding the first motion.",source="simulator")))
                reply = await conv.run_until_quiescent()
                if kind == "rhizome-graph" and not any(row["tool"]=="memory_write" for row in trace):
                    # Separate handover after control ends, with no scoring feedback.
                    impl.pop("move")
                    await conv.add_user_event(dict(event="operator_msg",details=dict(text="Motion is finished. Save your transferable visual observations for the next operator using memory_write(name=fetch-camera,type=lessons). Omit this target's coordinates. Then conclude.",source="simulator")))
                    await conv.run_until_quiescent()
            finally:
                if conv._client:
                    await conv._client.disconnect()
        else:

            def serve(d):
                @tool(d["name"], d["description"], d["input_schema"])
                async def handler(inp):
                    return {"content": mcp_content(await impl[d["name"]](None, **inp))}

                return handler

            opts = ClaudeAgentOptions(
                model="sonnet",
                system_prompt={"type": "preset", "preset": "claude_code"},
                tools=[],
                setting_sources=[],
                mcp_servers={
                    "rover": create_sdk_mcp_server(
                        "rover", tools=[serve(d) for d in defs]
                    )
                },
                allowed_tools=["mcp__rover__inspect", "mcp__rover__move"],
                cwd=str(out),
                max_turns=40,
                thinking={"type": "adaptive", "display": "summarized"},
            )
            async with ClaudeSDKClient(options=opts) as c:
                await c.query(TASK)
                reply = ""
                async for msg in c.receive_response():
                    if getattr(msg, "is_error", False):
                        raise RuntimeError(str(msg))
                    if getattr(msg, "result", None):
                        reply = msg.result
        (out / "reply.txt").write_text(reply or "")
        held = []
        errors = []
        for _ in range(5):
            obs, _, _, _, info = env.step(np.zeros(4))
            held.append(bool(info["is_success"]))
            errors.append(
                float(np.linalg.norm(obs["achieved_goal"] - obs["desired_goal"]))
            )
        score = dict(
            harness=kind,
            seed=seed,
            actions=len(actions),
            initial_cm=100 * initial,
            final_cm=100 * errors[-1],
            held_success=all(held),
            hold_steps=5,
        )
        (out / "score.json").write_text(json.dumps(score, indent=2))
    finally:
        (out / "trace.json").write_text(json.dumps(trace, indent=2))
        renderer.close()
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=["rhizome", "rhizome-full", "rhizome-graph", "rhizome-node", "stock"])
    parser.add_argument("seed", type=int)
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    asyncio.run(run(a.kind, a.seed, a.out.resolve()))
