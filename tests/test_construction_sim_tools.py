"""Regression for per-session schema selection and host dispatch isolation."""
import asyncio
import json
import os
import sys
from pathlib import Path

import pytest

if not os.environ.get("RHIZOME_ROOT"):
    pytest.skip("Set RHIZOME_ROOT (a Rhizome checkout with ai_agent)", allow_module_level=True)
sys.path.insert(0, str(Path(os.environ["RHIZOME_ROOT"]) / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
tools = pytest.importorskip("ai_agent.tools")
from construction_sim_tools import construction_registry  # noqa: E402


def test_construction_registry_is_scoped_to_its_context(tmp_path):
    script = tmp_path / "backend.py"
    script.write_text(
        'import json, sys\n'
        'print(json.dumps({"ok": True, "request": json.load(sys.stdin)}))\n'
    )
    records = []
    sim = tools.ToolContext(None, None, None,
        registry=construction_registry(sys.executable, script),
        observe_tool=lambda name, args, result: records.append((name, args, result)))
    rover = tools.ToolContext(None, None, None)
    assert {d["name"] for d in sim.tool_defs} == {"mark_partition", "place_rebar"}
    assert "mark_partition" not in {d["name"] for d in rover.tool_defs}
    assert asyncio.run(tools.dispatch(sim, "aigen_cli", {})).startswith("[unknown tool")
    assert asyncio.run(tools.dispatch(rover, "place_rebar", {})).startswith("[unknown tool")
    args = {"length_m": 3.0, "door_start_m": 1.0, "door_end_m": 2.0}
    result = asyncio.run(tools.dispatch(sim, "mark_partition", args))
    assert json.loads(result)["request"] == {"action": "mark_partition", **args}
    assert records == [("mark_partition", args, result)]
