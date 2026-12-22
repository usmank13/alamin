"""`stock-sdk` arm: the Claude Agent SDK with the Claude Code preset prompt and the
task's tools, outside the node altogether. The routine baseline is `stock`, the
node with its harness switched off (arms/node.py); this one remains to check that
the node's plumbing itself costs nothing."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

from .. import protocol

BRIEF = (
    "You are the on-board agent of a robot in a simulated work site. The operator's request "
    "arrives as the user message. Use the robot's tools to sense and act; their descriptions "
    "say how. A mission takes many steps: keep working until it is done or you cannot "
    "continue, then end your turn with a short report to the operator."
)


def mcp_content(blocks: list[dict]) -> list[dict]:
    return [
        {"type": "image", "data": b["source"]["data"], "mimeType": b["source"]["media_type"]}
        if b["type"] == "image" else b
        for b in blocks
    ]


def config_dir(run: Path) -> Path:
    """A Claude config directory used by this run only, so its journal lands in
    the run directory and nothing from the workstation's sessions leaks in."""
    root = run / "runtime" / "claude"
    root.mkdir(parents=True, exist_ok=True)
    link = root / ".credentials.json"
    if not link.exists():
        link.symlink_to(Path.home() / ".claude" / ".credentials.json")
    return root


async def _run(run: Path, model: str, spec, describe: dict) -> dict:
    from claude_agent_sdk import ClaudeAgentOptions, ClaudeSDKClient, create_sdk_mcp_server, tool

    def serve(d):
        @tool(d["name"], d["description"], d["input_schema"])
        async def handler(args):
            blocks = await asyncio.get_running_loop().run_in_executor(
                None, protocol.call_tool, run, d["name"], args)
            return {"content": mcp_content(blocks)}

        return handler

    defs = describe["tools"]
    append = BRIEF + (" " + describe["prompt"] if describe.get("prompt") else "")
    if describe.get("procedure"):
        append += "\n\nProcedure for this job:\n" + describe["procedure"]
    work = run / "work"
    work.mkdir(exist_ok=True)
    options = ClaudeAgentOptions(
        model=model,
        system_prompt={"type": "preset", "preset": "claude_code", "append": append},
        tools=[],
        setting_sources=[],
        strict_mcp_config=True,
        skills=[],
        mcp_servers={"rover": create_sdk_mcp_server("rover", tools=[serve(d) for d in defs])},
        allowed_tools=["mcp__rover__" + d["name"] for d in defs],
        permission_mode="dontAsk",
        max_turns=spec.limits.get("max_turns", 200),
        cwd=str(work),
        thinking={"type": "adaptive", "display": "summarized"},  # as the node's SdkConversation
        # As the node's SdkConversation: without these the CLI adds the advisor tool and a
        # deferred-tool placeholder to every request whatever `tools` says.
        env={"CLAUDE_CONFIG_DIR": str(config_dir(run)), "CLAUDE_CODE_DISABLE_ADVISOR_TOOL": "1",
             "ENABLE_TOOL_SEARCH": "false"},
    )
    reply, error, stop = None, None, None
    async with ClaudeSDKClient(options=options) as client:
        await client.query(describe["mission"])
        async for message in client.receive_response():
            if type(message).__name__ != "ResultMessage":
                continue
            reply = message.result
            stop = getattr(message, "subtype", None)
            if message.is_error:
                error = f"claude sdk error: {message.result or stop}"
    return {"reply": reply, "error": error, "stop_reason": None if stop in (None, "success") else stop}


def run(run_dir: Path, model: str, spec, describe: dict) -> dict:
    os.environ.pop("CLAUDECODE", None)  # a nested CLI must not think it is a subagent
    try:
        return asyncio.run(asyncio.wait_for(_run(run_dir, model, spec, describe),
                                            spec.limits.get("wall_s", 3600)))
    except asyncio.TimeoutError:
        return {"reply": None, "error": None, "stop_reason": "wall clock limit"}
    except Exception as e:
        return {"reply": None, "error": f"{type(e).__name__}: {e}", "stop_reason": "arm error"}
