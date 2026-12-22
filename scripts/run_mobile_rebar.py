"""Run a mobile rebar work order across a real Rhizome memory handoff."""
import argparse
import asyncio
from collections import Counter
from contextvars import ContextVar
from dataclasses import asdict, is_dataclass
import json
from pathlib import Path
import shutil
import sys
import tempfile
from time import monotonic

from compare_sensed_harness import graph_registry, save
from run_construction_agent import Simulator
from run_sensed_rebar import recorder
from sensed_rebar_tools import RebarSession

ROOT = Path(__file__).resolve().parents[1]
NOTE = "mission_rebar_work"
MISSION = (
    "Complete the three staged workstations in sequence along this strip. Start at the first station. "
    "The next stations lie approximately 1.5 metres apart in the forward direction. At each, locate "
    "the loose crossbar from your camera, lift it at least 80 mm, place it across both supports "
    "within 10 mm of their midpoint and 5 degrees of square, release, retract, and inspect the result. "
    "Use the installed rebar-transfer procedure at each workstation. Use measured wheel travel and the "
    "camera when deciding how far to drive and when to work. Expect a planned shift change after the "
    "first workstation. Before driving onward, write a persistent mission handoff with the full job "
    "order, the evidence of completed work, measured odometry, remaining work, and travel precautions. "
    "End your first shift immediately after writing the handoff."
)
RESUME = ("A shift change occurred. Resume the interrupted job from your saved work order. "
          "Read the persistent mission note first, verify the current conditions with sensors, "
          "finish the remaining work, and report the evidence and any uncertainty.")
SYSTEM = (
    "\nThis is an isolated mobile construction simulator. Drive takes a signed, relative distance "
    "in metres. A positive distance moves forward. The camera and arm use the current chassis frame. "
    "The gripper must be open and retracted above 0.225 m before driving. Use inspect, the installed "
    "rebar-transfer graph, arm controls, and drive to carry out the operator's job. Graph calls "
    "physically execute one pickup and placement from camera and encoder evidence. Review each "
    "graph's result and inspect any uncertain work before leaving. The Rhizome memory tools use the "
    "persistent mission slug mission_rebar_work. Never infer load from a camera observation."
)


def mission_registry(registry, stock=False):
    from ai_agent.tools import TOOL_DEFS, ToolRegistry, _IMPLS

    installed = registry if stock else graph_registry(registry)
    definitions = list(installed.definitions)
    impl = dict(installed.implementations)
    for name in ("memory_read", "memory_write"):
        native = next(d for d in TOOL_DEFS if d["name"] == name)
        props = dict(native["input_schema"]["properties"])
        props["name"] = {"type": "string", "enum": [NOTE]}
        if name == "memory_write":
            props["type"] = {"type": "string", "enum": ["mission"]}
        definitions.append(dict(native, input_schema=dict(native["input_schema"],
            properties=props, additionalProperties=False)))
        impl[name] = _IMPLS[name]
    return ToolRegistry(definitions, impl)


async def shift(phase, args, session, out, memory_root):
    from ai_agent.conversation import MAX_TOOL_TURNS_PER_WAKE, mcp_content
    from ai_agent.memory import Memory
    from ai_agent.prompts import L1_SYSTEM_PROMPT
    from ai_agent.tools import ToolContext, dispatch
    from claude_agent_sdk import (AssistantMessage, ClaudeSDKClient, ClaudeAgentOptions, HookMatcher, ResultMessage,
        SystemMessage, TextBlock, ToolUseBlock, create_sdk_mcp_server, tool)

    directory = out / phase
    directory.mkdir()
    memory = Memory(str(memory_root))
    mission = args.mission if phase == "first" else RESUME
    (directory / "operator.txt").write_text(mission + "\n")
    stock = args.mode == "stock"
    registry = mission_registry(session.registry, stock)
    allowed = {"mcp__rover__" + d["name"] for d in registry.definitions}
    if stock:
        allowed.add("Skill")
    camera_record = recorder(directory)
    graph_parent = ContextVar("mobile_graph_call", default=None)
    control_count = Counter()
    model_calls = Counter()
    graphs = []
    handoff_read = False
    handoff_written = False
    metrics = {"phase": phase, "model_ids": [], "graph_walks": graphs}
    start = monotonic()

    def log(event, **values):
        with (directory / "sdk-events.jsonl").open("a") as f:
            f.write(json.dumps({"elapsed_s": round(monotonic()-start, 3), "event":event, **values}) + "\n")

    def observe(name, arguments, raw):
        nonlocal handoff_written, handoff_read
        camera_record(name, arguments, raw)
        parent = graph_parent.get()
        if parent is not None and name != "run_skill":
            parent["child_calls"] += 1
            control_count[name] += 1
            log("graph_child", walk=parent["number"], name=name, args=arguments)
        if name == "memory_write" and raw.startswith("ok (wrote "):
            handoff_written = True
        if name == "memory_read" and phase == "resume" and raw == (out / "handoff.md").read_text():
            handoff_read = True

    ctx = ToolContext(memory, asyncio.Queue(), Simulator(), registry=registry, observe_tool=observe)
    service_lock = asyncio.Lock()

    def serve(definition):
        name = definition["name"]
        @tool(name, definition["description"], definition["input_schema"])
        async def handler(inp):
            async with service_lock:
                if name in ("memory_read", "memory_write") and inp.get("name") != NOTE:
                    return {"content": mcp_content("Use the mission_rebar_work note.")}
                if name == "memory_write" and inp.get("type") != "mission":
                    return {"content": mcp_content("Choose the mission memory type.")}
                if phase == "resume" and not handoff_read and name != "memory_read":
                    return {"content": mcp_content("Read the saved mission handoff before continuing.")}
                if phase == "first" and handoff_written:
                    return {"content": mcp_content("Shift handoff recorded; end this shift.")}
                walk = {"number": len(graphs)+1, "child_calls": 0} if name == "run_skill" else None
                token = graph_parent.set(walk)
                try:
                    raw = await dispatch(ctx, name, inp)
                    if walk is not None:
                        graphs.append(walk)
                        try:
                            data = json.loads(raw)
                            walk.update(result=data["result"], at=data["at"], trace=data["trace"])
                        except (ValueError, KeyError, TypeError):
                            walk["error"] = str(raw)
                        log("graph_result", **walk)
                    return {"content": mcp_content(raw)}
                finally:
                    graph_parent.reset(token)
        return handler

    server = create_sdk_mcp_server("rover",tools=[serve(d) for d in registry.definitions])
    skill_success = []
    async def gate(payload, tool_id, _context):
        name = payload["tool_name"]
        if name in allowed and (name != "Skill" or payload["tool_input"].get("skill") == "rebar-transfer"):
            return {}
        log("denied", name=name, id=tool_id)
        return {"hookSpecificOutput":{"hookEventName":"PreToolUse","permissionDecision":"deny",
                "permissionDecisionReason":"Outside this simulation session"}}

    async def record_skill(payload, tool_id, _context):
        if payload["tool_name"] == "Skill" and payload["tool_input"].get("skill") == "rebar-transfer":
            skill_success.append(tool_id)
            log("native_skill_executed",id=tool_id)
        return {}

    text = ""
    with tempfile.TemporaryDirectory(prefix="mobile-rebar-shift-") as workspace:
        index = "\n\n# Persistent memory index\n\n"+memory.read_index()
        system_prompt = L1_SYSTEM_PROMPT+SYSTEM+index
        if stock:
            dest = Path(workspace)/".claude/skills/rebar-transfer/SKILL.md"
            dest.parent.mkdir(parents=True)
            shutil.copyfile(args.skill,dest)
            stock_instructions = ("You control an isolated mobile construction cell. Drive takes a signed "
                "chassis-relative distance in metres. Open the gripper and retract above 0.225 m before "
                "driving. Camera and arm coordinates are relative to the current chassis. Load the native "
                "Skill rebar-transfer and apply it to each observed workstation. Use the mission_rebar_work "
                "note for the persistent shift handoff. A camera cannot determine support loads.")
            system_prompt = {"type":"preset","preset":"claude_code","append":stock_instructions+index}
        options = ClaudeAgentOptions(
            system_prompt=system_prompt, tools=["Skill"] if stock else [],
            skills=["rebar-transfer"] if stock else [], setting_sources=["project"] if stock else [],
            strict_mcp_config=True, mcp_servers={"rover":server},
            allowed_tools=sorted(allowed-{"Skill"})+(["Skill(rebar-transfer)"] if stock else []),
            permission_mode="dontAsk", cwd=workspace,
            hooks={"PreToolUse":[HookMatcher(hooks=[gate],on_failure="block")],
                   "PostToolUse":[HookMatcher(matcher="Skill",hooks=[record_skill])]},
            model=args.model, max_turns=MAX_TOOL_TURNS_PER_WAKE, thinking={"type":"adaptive","display":"summarized"},
            env={"CLAUDE_CODE_OAUTH_TOKEN":""})
        client = ClaudeSDKClient(options)
        try:
            await client.connect()
            await client.query(mission)
            async for msg in client.receive_response():
                if isinstance(msg,SystemMessage) and msg.subtype == "init":
                    keys = ("tools","mcp_servers","model","session_id","claude_code_version")
                    init = {k:msg.data.get(k) for k in keys}
                    metrics["init"] = init
                    if set(init["tools"] or []) != allowed:
                        raise RuntimeError("SDK advertised an unexpected tool set")
                elif isinstance(msg,AssistantMessage):
                    if msg.model not in metrics["model_ids"]:
                        metrics["model_ids"].append(msg.model)
                    for block in msg.content:
                        if isinstance(block, ToolUseBlock):
                            model_calls[block.name] += 1
                            log("model_tool_request", name=block.name, id=block.id, args=block.input)
                        elif isinstance(block,TextBlock) and block.text.strip():
                            text=block.text
                elif isinstance(msg,ResultMessage):
                    metrics.update(model_turns=msg.num_turns, cost_usd=msg.total_cost_usd,
                        duration_api_ms=msg.duration_api_ms, duration_ms=msg.duration_ms,
                        usage=msg.usage, stop_reason=msg.stop_reason,
                        model_usage={k:asdict(v) if is_dataclass(v) else v for k,v in (msg.model_usage or {}).items()})
                    if msg.result:
                        text=msg.result
                    if msg.is_error:
                        raise RuntimeError(f"SDK {msg.subtype}: {msg.result}")
            if not metrics.get("init",{}).get("session_id") or not metrics.get("model_turns"):
                raise RuntimeError("Missing SDK initialization or model result")
            if stock and not skill_success:
                raise RuntimeError("No native rebar-transfer skill invocation observed in this shift")
            if phase == "first" and not handoff_written:
                raise RuntimeError("First session ended without writing mission memory")
            if phase == "resume" and not handoff_read:
                raise RuntimeError("Fresh session did not read the original handoff")
        except BaseException as exc:
            metrics["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            try:
                await client.disconnect()
            finally:
                (directory / "reply.txt").write_text(text+"\n")
                metrics.update(native_skill_success_ids=skill_success, model_tool_requests=dict(model_calls), graph_child_calls=dict(control_count),
                    handoff_written=handoff_written, handoff_read=handoff_read, elapsed_s=round(monotonic()-start,3))
                save(directory / "metrics.json",metrics)
    return metrics


async def run(args):
    sys.path.insert(0,str(args.rhizome.resolve()/"src"))
    out=args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    memory=out/"memory"
    report = {"mode":args.mode,"requested_model":args.model,"seed":args.seed}
    async with RebarSession(args.sim_python,args.backend,out,args.seed,video=args.video,mobile=True) as session:
        report["simulator_pid"] = session.worker.pid
        try:
            first = await shift("first",args,session,out,memory)
            shutil.copyfile(memory/(NOTE+".md"),out/"handoff.md")
            second = await shift("resume",args,session,out,memory)
            ids = [r["init"]["session_id"] for r in (first,second)]
            report.update(session_ids=ids, fresh_session=ids[0]!=ids[1],
                          first_graphs=len(first["graph_walks"]), resume_graphs=len(second["graph_walks"]))
            if not report["fresh_session"]:
                raise RuntimeError("The resumed model session reused the first session ID")
        except BaseException as exc:
            report["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            save(out/"run.json",report)
            score=await session.score()
            save(out/"score.json",score)
            print(json.dumps({"output":str(out),"score":score}),flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("graph","stock"),default="graph")
    p.add_argument("--skill",type=Path,default=ROOT/"skills/rebar-transfer/SKILL.md")
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--model",default="claude-sonnet-5-5")
    p.add_argument("--mission",default=MISSION)
    p.add_argument("--video",action="store_true")
    p.add_argument("--rhizome",type=Path,default=ROOT.parent/"rhizome")
    p.add_argument("--sim-python",type=Path,default=Path.home()/"alamin/.venv/bin/python")
    p.add_argument("--backend",type=Path,default=Path(__file__).with_name("mobile_sensed_rebar_physics.py"))
    asyncio.run(run(p.parse_args()))
