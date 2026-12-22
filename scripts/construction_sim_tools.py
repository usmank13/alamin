"""Bind construction tools to an Alamin MuJoCo task process for one conversation.

Imports Rhizome's ai_agent: put the Rhizome checkout's src on sys.path first.
"""
import asyncio
import json
from pathlib import Path

from ai_agent.tools import ToolRegistry


def construction_registry(python: Path, backend: Path) -> ToolRegistry:
    """Launch tasks with host-selected executable paths; arguments carry only task data."""
    python = Path(python).expanduser().absolute()
    backend = Path(backend).expanduser().resolve()

    async def run(action: str, **params) -> str:
        request = json.dumps({"action": action, **params}, allow_nan=False).encode()
        proc = await asyncio.create_subprocess_exec(
            str(python), str(backend), cwd=backend.parent,
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(proc.communicate(request), timeout=150)
        except (asyncio.TimeoutError, asyncio.CancelledError) as exc:
            if proc.returncode is None:
                proc.kill()
                await proc.wait()
            if isinstance(exc, asyncio.TimeoutError):
                raise RuntimeError("MuJoCo task exceeded the 150 s timeout") from exc
            raise
        try:
            result = json.loads(stdout)
        except (UnicodeDecodeError, json.JSONDecodeError):
            detail = stderr.decode(errors="replace").strip()[-1000:]
            raise RuntimeError(f"MuJoCo task exited {proc.returncode} without a result: {detail}") from None
        if not isinstance(result, dict) or type(result.get("ok")) is not bool:
            raise RuntimeError("MuJoCo task returned an invalid result")
        if proc.returncode and result["ok"]:
            raise RuntimeError(f"MuJoCo task exited with status {proc.returncode}")
        return json.dumps(result, allow_nan=False)

    async def mark_partition(ctx, length_m: float, door_start_m: float, door_end_m: float):
        return await run("mark_partition", length_m=length_m, door_start_m=door_start_m,
                         door_end_m=door_end_m)

    async def place_rebar(ctx):
        return await run("place_rebar")

    definitions = [
        {"name": "mark_partition",
         "description": "Run the inboard dual-xArm6 MuJoCo chalk task. Mark two faces of a 92 mm partition, leaving the specified doorway open. Return measured contact geometry.",
         "input_schema": {"type": "object", "properties": {
             "length_m": {"type": "number", "description": "Length of the straight partition in metres (1 to 8).", "minimum": 1, "maximum": 8},
             "door_start_m": {"type": "number", "description": "First jamb in metres from the start. Leave at least 0.25 m of wall before the opening.", "minimum": 0.25},
             "door_end_m": {"type": "number", "description": "Second jamb in metres from the start. The opening spans at least 0.15 m, with at least 0.25 m of wall beyond it."},
         }, "required": ["length_m", "door_start_m", "door_end_m"], "additionalProperties": False}},
        {"name": "place_rebar",
         "description": "Run the inboard xArm6 MuJoCo task to pick a 600 mm steel crossbar from its rack and place it across two supports. Return simulated grasp, load and placement measurements.",
         "input_schema": {"type": "object", "properties": {}, "additionalProperties": False}},
    ]
    return ToolRegistry(definitions, {"mark_partition": mark_partition, "place_rebar": place_rebar})
