"""Turn a run's SDK journal into a trace fit for training data.

    trace/prompt.json   system prompt and the tool schemas the model was shown
    trace/steps.jsonl   one row per model call: what it was given since the last
                        call, its thinking, text and tool calls, each tool result,
                        and the simulator state and progress when the results came back
    trace/images/       every image the model saw, named by the tool call that returned it
    trace/meta.json     the episode's identity and outcome labels

Account identifiers and e-mail addresses are removed. Thinking is whatever the
SDK recorded, which is the summarized form (`thinking_display` says so).
"""

from __future__ import annotations

import base64
import json
import re
from datetime import datetime
from pathlib import Path

EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
ALLOWED_ADDRESSES = {"noreply@anthropic.com"}


def scrub(value):
    if isinstance(value, str):
        return EMAIL.sub(lambda m: m.group(0) if m.group(0) in ALLOWED_ADDRESSES else "<email>", value)
    if isinstance(value, list):
        return [scrub(v) for v in value]
    if isinstance(value, dict):
        return {k: scrub(v) for k, v in value.items()}
    return value


def _epoch(stamp: str | None) -> float | None:
    if not stamp:
        return None
    return datetime.fromisoformat(stamp.replace("Z", "+00:00")).timestamp()


def _result_blocks(content, tool_use_id: str, images: Path) -> list[dict]:
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    out = []
    for n, block in enumerate(content or []):
        if block.get("type") == "image":
            data = (block.get("source") or {}).get("data")
            if data:
                file = f"images/{tool_use_id}-{n}.jpg"
                (images.parent / file).write_bytes(base64.b64decode(data))
                out.append({"type": "image", "file": file})
            else:
                out.append({"type": "image", "file": None, "note": "image data not in journal"})
        elif block.get("type") == "text":
            out.append({"type": "text", "text": block.get("text", "")})
        else:
            out.append({"type": block.get("type", "unknown")})
    return out


def normalize(journal: Path, run: Path, meta: dict | None = None) -> dict:
    """Write `run/trace/`; returns counts. `meta` is stored as the outcome labels."""
    out = run / "trace"
    images = out / "images"
    images.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in journal.open()]

    shape = next((r["shape"] for r in rows if r.get("type") == "api-request-shape"), {})
    params = next((r.get("params") for r in rows if r.get("type") == "api-request"), {}) or {}
    (out / "prompt.json").write_text(json.dumps(scrub({
        "system": shape.get("system", []), "tools": shape.get("tools", []), "request_params": params,
    }), indent=2) + "\n")

    steps: list[dict] = []
    by_message: dict[str, dict] = {}
    by_tool: dict[str, dict] = {}
    pending_input: list[str] = []
    display = None
    for row in rows:
        if row.get("isSidechain"):
            continue
        message = row.get("message") or {}
        if row.get("type") == "user":
            content = message.get("content")
            if isinstance(content, str):
                pending_input.append(content)
                continue
            for block in content or []:
                if block.get("type") == "text":
                    pending_input.append(block.get("text", ""))
                elif block.get("type") == "tool_result":
                    step = by_tool.get(block.get("tool_use_id"))
                    if step is None:
                        continue
                    step["results"].append({
                        "tool_use_id": block["tool_use_id"],
                        "is_error": bool(block.get("is_error")),
                        "t": row.get("timestamp"),
                        "content": _result_blocks(block.get("content"), block["tool_use_id"], images),
                    })
        elif row.get("type") == "assistant":
            display = row.get("thinkingDisplay") or display
            step = by_message.get(message.get("id"))
            if step is None:
                step = {
                    "step": len(steps), "message_id": message.get("id"), "request_id": row.get("requestId"),
                    "t": row.get("timestamp"), "model": message.get("model"),
                    "input": pending_input, "thinking": [], "text": [], "tool_calls": [], "results": [],
                    "stop_reason": None, "usage": None,
                }
                pending_input = []
                steps.append(step)
                by_message[message.get("id")] = step
            step["stop_reason"] = message.get("stop_reason") or step["stop_reason"]
            use = message.get("usage") or {}
            step["usage"] = {k: use.get(k) for k in ("input_tokens", "cache_creation_input_tokens",
                                                     "cache_read_input_tokens", "output_tokens")}
            for block in message.get("content") or []:
                if block.get("type") == "thinking":
                    step["thinking"].append(block.get("thinking", ""))
                elif block.get("type") == "text":
                    step["text"].append(block.get("text", ""))
                elif block.get("type") == "tool_use":
                    step["tool_calls"].append({"id": block["id"], "name": block["name"],
                                               "input": block.get("input")})
                    by_tool[block["id"]] = step

    # The simulator's own log says where the robot was and how far the mission had
    # got when each step's results came back.
    calls = []
    calls_file = run / "calls.jsonl"
    if calls_file.exists():
        calls = [json.loads(line) for line in calls_file.open()]
    for step in steps:
        stamps = [_epoch(r["t"]) for r in step["results"] if r.get("t")]
        after = max(stamps) if stamps else _epoch(step["t"])
        state = None
        for call in calls:
            if after is not None and call["wall_end"] <= after + 0.5:
                state = call
        step["state_after"] = None if state is None else {
            k: state[k] for k in ("sim_time_s", "pose", "progress", "milestones")}

    with (out / "steps.jsonl").open("w") as f:
        for step in steps:
            f.write(json.dumps(scrub(step)) + "\n")
    summary = {
        "steps": len(steps),
        "tool_calls": sum(len(s["tool_calls"]) for s in steps),
        "images": len(list(images.iterdir())),
        "thinking_display": display or "summarized",
        "source_journal": str(journal.relative_to(run)) if journal.is_relative_to(run) else str(journal),
    }
    (out / "meta.json").write_text(json.dumps({**summary, **scrub(meta or {})}, indent=2) + "\n")
    return summary
