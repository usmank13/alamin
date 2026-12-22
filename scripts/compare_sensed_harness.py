"""Compare Claude Agent SDK harnesses on an isolated, persistent RGB-D rebar cell."""
import argparse
import asyncio
from collections import Counter
from contextvars import ContextVar
from dataclasses import asdict, dataclass
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from time import monotonic
from typing import Callable

from sensed_rebar_tools import RebarSession

from run_sensed_rebar import MISSION, Simulator, recorder

ROOT = Path(__file__).resolve().parents[1]
SKILL = "rebar-transfer"
ROBOT = {"mcp__rover__"+name for name in ("inspect","move","close","open")}
SIM_INSTRUCTIONS = (
    "\nThe operator has enabled the parked inboard xArm construction simulator. "
    "Use only the advertised sensor and arm tools. One scene persists for the entire mission. "
    "Perform one motion at a time. Use the documented angle convention and sensor units. "
    "The navigation tools and field skills do not apply to this workstation."
)


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")


def graph_registry(registry):
    """Expose the native Rhizome dispatcher with one fixed, host-selected skill."""
    from ai_agent.tools import TOOL_DEFS, ToolRegistry, _IMPLS

    native = next(defn for defn in TOOL_DEFS if defn["name"] == "run_skill")
    definition = dict(native, description="Run the installed rebar-transfer decision graph from its start "
                      "using only the same camera and arm controls available in this trial. "
                      "The walk returns done or escalate with sensor evidence.",
                      input_schema={"type": "object", "properties": {
                          "name": {"type": "string", "enum": [SKILL]}},
                          "required": ["name"], "additionalProperties": False})

    async def run_installed(ctx, name):
        if name != SKILL:
            raise ValueError("Select the installed rebar-transfer graph.")
        return await _IMPLS["run_skill"](ctx, name)

    return ToolRegistry([*registry.definitions, definition],
                        {**registry.implementations, "run_skill": run_installed})


@dataclass(frozen=True)
class Trial:
    mission: str = MISSION
    skill: str = SKILL
    robot_tools: frozenset = frozenset(ROBOT)
    simulator_prompt: str = SIM_INSTRUCTIONS
    graph_prompt: str = ("\nThe installed Rhizome decision graph rebar-transfer carries out this procedure "
                         "using the cell's sensors and controls. Call run_skill with name rebar-transfer. "
                         "If it escalates, inspect the reason and use the available tools to handle it.")
    session_type: type = RebarSession
    graph_registry: Callable = graph_registry
    graph_input_allowed: Callable = lambda inp: inp == {"name": SKILL}


async def run(args, trial=Trial()):
    sys.path.insert(0,str(args.rhizome.resolve()/"src"))
    from ai_agent.conversation import Conversation, MAX_TOOL_TURNS_PER_WAKE, mcp_content
    from ai_agent.memory import Memory
    from ai_agent.prompts import L1_SYSTEM_PROMPT
    from ai_agent.tools import ToolContext, dispatch
    from claude_agent_sdk import (
        AssistantMessage, ClaudeAgentOptions, ClaudeSDKClient, HookMatcher, ResultMessage,
        SystemMessage, TextBlock, ToolUseBlock, create_sdk_mcp_server, tool,
    )

    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    start=monotonic()
    stock=args.mode=="stock"
    graph=args.mode=="graph"
    graph_tool="mcp__rover__run_skill"
    graph_calls = []
    child_counts = Counter()
    active_walk = ContextVar("active_graph_walk", default=None)
    allowed=set(trial.robot_tools)|({"Skill"} if stock else set())
    if graph:
        allowed.add(graph_tool)
    metrics=dict(mode=args.mode, requested_model=args.model, seed=args.seed,
                 miss_first_close=args.miss_first_close, skill_success_ids=[], denied_calls=[],
                 model_ids=[], tool_calls={}, init=None, sdk_version=importlib.metadata.version("claude-agent-sdk"))
    tool_counts=Counter()
    def log(event,**kwargs):
        with (out/"sdk-events.jsonl").open("a") as f:
            f.write(json.dumps(dict(elapsed_s=round(monotonic()-start,3),event=event,**kwargs))+"\n")
    async def gate(payload,tool_id,_context):
        name=payload["tool_name"]; inp=payload["tool_input"]
        permit=name in allowed and (name!="Skill" or inp.get("skill")==trial.skill)
        if name == graph_tool:
            permit = graph and trial.graph_input_allowed(inp)
        log("pre_tool",name=name,id=tool_id,allowed=permit)
        if not permit:
            metrics["denied_calls"].append(name)
            return {"hookSpecificOutput":{"hookEventName":"PreToolUse","permissionDecision":"deny",
                                          "permissionDecisionReason":"Outside the trial tool set"}}
        return {}
    async def after(payload,tool_id,_context):
        if payload["tool_name"]=="Skill" and payload["tool_input"].get("skill")==trial.skill:
            metrics["skill_success_ids"].append(tool_id)
            log("skill_executed",id=tool_id,skill=trial.skill)
        return {}

    memory=Memory(str(out/"memory"))
    with TemporaryDirectory(prefix="rebar-cell-") as workspace:
        if stock:
            source=args.skill.resolve()
            dest=Path(workspace)/".claude"/"skills"/trial.skill/"SKILL.md"
            dest.parent.mkdir(parents=True)
            shutil.copyfile(source,dest)
            metrics["skill_sha256"]=hashlib.sha256(dest.read_bytes()).hexdigest()
        async with trial.session_type(args.sim_python,args.backend,out,args.seed,args.video,args.miss_first_close) as session:
            registry = trial.graph_registry(session.registry) if graph else session.registry
            record = recorder(out)
            def observe(name, arguments, raw):
                record(name, arguments, raw)
                walk = active_walk.get()
                if walk is not None and name != "run_skill":
                    child_counts[name] += 1
                    walk["children"] += 1
                    log("graph_child", walk=walk["number"], name=name, arguments=arguments)

            ctx=ToolContext(memory,asyncio.Queue(),Simulator(),registry=registry,observe_tool=observe)
            action_lock = asyncio.Lock()
            def serve(definition):
                async def perform(inp):
                    if definition["name"] == "run_skill":
                        walk = {"number": len(graph_calls)+1, "children": 0}
                        graph_calls.append(walk)
                        token = active_walk.set(walk)
                        try:
                            result = await dispatch(ctx, "run_skill", inp)
                            parsed = json.loads(result)
                            walk.update(result=parsed["result"], stop_node=parsed["at"],
                                        trace_steps=len(parsed["trace"]))
                        finally:
                            active_walk.reset(token)
                            log("graph_finished", **walk)
                    else:
                        result=await dispatch(ctx,definition["name"],inp)
                    return {"content":mcp_content(result)}

                @tool(definition["name"],definition["description"],definition["input_schema"])
                async def handler(inp):
                    # A graph and its nested actions own the cell until the walk returns.
                    async with action_lock:
                        return await perform(inp)
                return handler
            server=create_sdk_mcp_server("rover",tools=[serve(d) for d in ctx.tool_defs])
            conv=Conversation(None,args.model,"",memory,ctx)
            await conv.add_user_event(dict(event="operator_msg",details=dict(text=trial.mission,source="simulator")))
            mission=conv.messages[-1]["content"]
            (out/"mission.txt").write_text(mission+"\n")
            prompt=({"type":"preset","preset":"claude_code"} if stock else
                    L1_SYSTEM_PROMPT+trial.simulator_prompt+"\n\n# Persistent memory index\n\n"+memory.read_index())
            if graph:
                from ai_agent import graph as graph_engine
                from ai_agent.memory import SKILLS_DIR
                text = memory.read(f"skills/{trial.skill}")
                if graph_engine.load(text) is None:
                    raise RuntimeError("Installed rebar-transfer skill has no executable graph")
                checks = Path(SKILLS_DIR) / f"{trial.skill}.py"
                metrics["graph_sources_sha256"] = {
                    "skill": hashlib.sha256(text.encode()).hexdigest(),
                    "checks": hashlib.sha256(checks.read_bytes()).hexdigest()}
                prompt += trial.graph_prompt
            options=ClaudeAgentOptions(system_prompt=prompt, tools=["Skill"] if stock else [],
                allowed_tools=sorted(allowed-{"Skill"})+([f"Skill({trial.skill})"] if stock else []),
                skills=[trial.skill] if stock else [], setting_sources=["project"] if stock else [],
                strict_mcp_config=True, mcp_servers={"rover":server}, permission_mode="dontAsk",
                cwd=workspace, model=args.model, max_turns=MAX_TOOL_TURNS_PER_WAKE,
                thinking={"type":"adaptive","display":"summarized"},
                hooks={"PreToolUse":[HookMatcher(hooks=[gate],on_failure="block")],
                       "PostToolUse":[HookMatcher(matcher="Skill",hooks=[after])]},
                env={"CLAUDE_CODE_OAUTH_TOKEN":""})
            client=ClaudeSDKClient(options)
            final=""
            try:
                await client.connect()
                await client.query(mission)
                async for msg in client.receive_response():
                    if isinstance(msg,SystemMessage) and msg.subtype=="init":
                        init={k:msg.data.get(k) for k in ("tools","mcp_servers","skills","model","session_id","claude_code_version")}
                        metrics["init"]=init
                        log("init",**init)
                        external=set(init["tools"] or [])-allowed
                        if external:
                            raise RuntimeError(f"Unexpected tools advertised: {sorted(external)}")
                        if graph and graph_tool not in set(init["tools"] or []):
                            raise RuntimeError("Missing native run_skill tool")
                        if not trial.robot_tools<=set(init["tools"] or []):
                            raise RuntimeError(f"Missing robot tools: {sorted(trial.robot_tools-set(init['tools'] or []))}")
                    elif isinstance(msg,AssistantMessage):
                        if msg.model not in metrics["model_ids"]:metrics["model_ids"].append(msg.model)
                        for block in msg.content:
                            if isinstance(block,TextBlock) and block.text.strip(): final=block.text
                            if isinstance(block,ToolUseBlock):
                                tool_counts[block.name]+=1
                                log("tool_request",id=block.id,name=block.name,args=block.input)
                    elif isinstance(msg,ResultMessage):
                        metrics.update(turns=msg.num_turns,cost_usd=msg.total_cost_usd,
                            duration_api_ms=msg.duration_api_ms,duration_ms=msg.duration_ms,
                            usage=msg.usage,model_usage={k:asdict(v) if hasattr(v,"__dataclass_fields__") else v
                                                        for k,v in (msg.model_usage or {}).items()},
                            stop_reason=msg.stop_reason,result_subtype=msg.subtype)
                        if msg.result:final=msg.result
                        if msg.is_error:raise RuntimeError(f"SDK {msg.subtype}: {msg.result}")
                if not metrics["init"] or not metrics.get("turns"):
                    raise RuntimeError("Missing SDK initialization or result")
                if graph and not (tool_counts[graph_tool] and any(
                        walk.get("result") in ("done", "escalate") and walk["children"] > 0
                        for walk in graph_calls)):
                    raise RuntimeError("No model-initiated Rhizome graph walk with recorded child tools")
                if stock and not metrics["skill_success_ids"]:
                    raise RuntimeError(f"No successful native {trial.skill} Skill invocation")
            except BaseException as e:
                metrics["error"]=f"{type(e).__name__}: {e}"
                raise
            finally:
                try:
                    await client.disconnect()
                finally:
                    (out/"reply.txt").write_text(final+"\n")
                    if graph:
                        metrics.update(graph_walks=graph_calls, graph_child_tool_calls=dict(child_counts),
                                       model_turns=metrics.get("turns"),
                                       model_tool_requests=sum(tool_counts.values()),
                                       controller_calls=sum(child_counts.values()))
                    metrics["tool_calls"]=dict(tool_counts)
                    metrics["elapsed_s"]=round(monotonic()-start,3)
                    save(out/"metrics.json",metrics)
                    score=await session.score()
                    save(out/"score.json",score)
                    metrics["score"]=score
                    save(out/"metrics.json",metrics)
                    print(json.dumps({"mode":args.mode,"success":score.get("success"),"output":str(out)}),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("stock","rhizome","graph"),required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--model",default="claude-sonnet-5-5")
    p.add_argument("--miss-first-close",action="store_true")
    p.add_argument("--video",action="store_true")
    p.add_argument("--skill",type=Path,default=ROOT/"skills"/SKILL/"SKILL.md")
    p.add_argument("--rhizome",type=Path,default=ROOT.parent/"rhizome")
    p.add_argument("--sim-python",type=Path,default=Path.home()/"alamin/.venv/bin/python")
    p.add_argument("--backend",type=Path,default=Path(__file__).with_name("sensed_rebar_physics.py"))
    asyncio.run(run(p.parse_args()))
