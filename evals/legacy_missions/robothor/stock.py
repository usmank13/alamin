import asyncio
import sys
from pathlib import Path
from claude_agent_sdk import (
    ClaudeAgentOptions,
    ClaudeSDKClient,
    create_sdk_mcp_server,
    tool,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "rhizome/src"))
from ai_agent.conversation import mcp_content
from interface import call, DEFS


async def run(out):
    def serve(d):
        @tool(d["name"], d["description"], d["input_schema"])
        async def handler(args):
            return {"content": mcp_content(call(out, d["name"], **args))}

        return handler

    opts = ClaudeAgentOptions(
        model="sonnet",
        system_prompt={"type": "preset", "preset": "claude_code"},
        tools=[],
        setting_sources=[],
        mcp_servers={
            "rover": create_sdk_mcp_server("rover", tools=[serve(d) for d in DEFS])
        },
        allowed_tools=["mcp__rover__" + d["name"] for d in DEFS],
        max_turns=100,
        cwd=str(out),
        thinking={"type": "adaptive", "display": "summarized"},
    )
    async with ClaudeSDKClient(options=opts) as client:
        await client.query((out / "mission.txt").read_text())
        async for m in client.receive_response():
            if getattr(m, "is_error", False):
                raise RuntimeError(str(m))
            if getattr(m, "result", None):
                call(out, "finish", reply=m.result)
                return
        raise RuntimeError("No final result")


if __name__ == "__main__":
    asyncio.run(run(Path(sys.argv[1]).resolve()))
