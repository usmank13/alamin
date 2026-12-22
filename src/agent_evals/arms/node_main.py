"""Inside the node sandbox: the real Rhizome `AiAgent` with the task's tools, a
relay, and an operator that enables it and sends the mission over its services.
On a task with a stack of its own (`bus` in node.json) there is no relay: the node
and the operator are on the stack's bus, which gives the node its robot description,
/odom and obstacle topics.

    node_main.py supervise RUN   start relay and agent, send the mission, wait for the reply
    node_main.py agent RUN       the ai_agent node itself
    node_main.py relay RUN       the pub/sub relay

Run by `agent_evals.arms.node` under the native host Python; `RUN/node.json`
carries what the task spec says about the node arm.
"""

import asyncio
import base64
import importlib.util
import json
import math
import os
import subprocess
import sys
import threading
import time
from contextlib import ExitStack
from pathlib import Path

from pyzome import core

from agent_evals import protocol

out = Path(sys.argv[2])
cfg = json.loads((out / "node.json").read_text())
BUS = cfg.get("bus")


class Scripted:
    """Probes only (`scripted_calls` in node.json): in the model's place, a fixed list of tool
    calls through the node's own dispatch, in the first turn. No model is called. Everything
    else is the node: its bus, its events, its queue, its reply."""

    def __init__(self, ctx, calls):
        self.ctx, self.calls = ctx, calls

    async def add_user_event(self, ev):
        with (out / "scripted-turns.jsonl").open("a") as f:
            f.write(json.dumps({"t": time.time(), "opened_by": ev}) + "\n")

    def add_text(self, text):
        pass

    async def run_until_quiescent(self):
        from ai_agent.tools import dispatch

        async def one(step):
            if "after_s" in step:  # within `together`: this long after the others began
                await asyncio.sleep(step["after_s"])
            await dispatch(self.ctx, step["tool"], step.get("args") or {})

        calls, self.calls = self.calls, []
        for step in calls:
            if "pause_s" in step:  # the model deliberating
                await asyncio.sleep(step["pause_s"])
            elif "together" in step:  # tool calls of one model message, in flight at once
                await asyncio.gather(*(one(s) for s in step["together"]))
            else:
                await one(step)
        return f"scripted: {len(calls)} steps"


def launch_agent():
    from ai_agent.tools import ACTIONS, TOOL_DEFS, _IMPLS, ToolRegistry

    spec = importlib.util.spec_from_file_location(
        "eval_agent_node", Path(cfg["rhizome"]) / "src/ai_agent/ai_agent.main.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    describe = protocol.request(out, "describe")

    class EvalNode(module.AiAgent):
        async def _agent_loop(self, ctx):
            seen = {}
            node = self
            flying = []  # the machine's own acting tools in flight (a blocking leg)

            def said(ctx, text):
                # A task hands the operator's words back in a tool result. On the machine they are an
                # event: a walking plan is held for the model to read them, and a leg's seed keeps them.
                try:
                    message = json.loads(text).get("operator_message")
                except (ValueError, AttributeError):
                    return
                plan, legs = getattr(ctx, "plan", None), getattr(ctx, "legs", None)
                if not message:
                    return
                if getattr(ctx, "from_plan", False) and plan is not None:
                    plan.operator(message)
                elif legs is not None:
                    legs.operator.append(message)

            def sim_tool(d):
                async def serve(ctx, **params):
                    if d["acts"] and not ctx.agent.is_enabled():
                        return "[refused: agent disabled]"
                    cancelled = None
                    if BUS and d["acts"] and d["name"] != "set_drum":
                        # One thing moves the machine at a time: the node's own goals end
                        # here, through its own `stop`, before the machine's tool takes over.
                        if node._goals_active:
                            driving = node.progress.goal is not None  # not yet arrived
                            cancelled = await _IMPLS["stop"](ctx)
                            cancelled = cancelled if driving else None
                        flying.append(d["name"])
                    try:
                        blocks = await asyncio.get_running_loop().run_in_executor(
                            None, protocol.call_tool, out, d["name"], params)
                    finally:
                        if d["name"] in flying:
                            flying.remove(d["name"])
                    if cancelled:  # first: a skill graph reads a tool's last text block as its data
                        blocks = [protocol.text(
                            f"[the waypoints you had pushed were cancelled for this {d['name']}: {cancelled}]")] + blocks
                    for block in blocks:
                        if block.get("type") == "image":
                            seen["jpeg"] = base64.b64decode(block["source"]["data"])
                        elif "operator_message" in block.get("text", ""):
                            said(ctx, block["text"])
                    if d["observes"] and ctx.world is not None and getattr(ctx, "digest", True):
                        # The digest goes first: a skill graph reads a tool's last text block as its data.
                        blocks = [protocol.text(ctx.world.digest())] + blocks
                    if len(blocks) == 1 and blocks[0]["type"] == "text":
                        return blocks[0]["text"]  # a bare refusal or error stays recognisable
                    return blocks

                return serve

            # The node has no camera here: its decision model looks at the last image the task showed.
            ctx.agent.grab_frame = lambda: {"jpeg_bytes": seen["jpeg"]}
            defs = [{k: d[k] for k in ("name", "description", "input_schema")} for d in describe["tools"]]
            impls = {d["name"]: sim_tool(d) for d in describe["tools"]}
            if BUS:
                # On the machine's own bus the node keeps its own tools, as on the rover (the
                # task names them): they read the node's subscriptions and the stack's camera
                # streams, and its pushes go to the stack's local_control. Gemini's scene
                # question is asked of the last camera image any tool returned, the machine's
                # camera tools included.
                loop = asyncio.get_running_loop()
                grab = node.grab_frame

                def grab_frame(position="front"):
                    frame = grab(position)
                    seen["jpeg"] = frame["jpeg_bytes"]
                    return frame

                ctx.agent.grab_frame = grab_frame

                async def gemini_describe(ctx, prompt):
                    if "jpeg" not in seen:
                        return "[no camera image yet: look through a camera tool first]"
                    try:
                        return await ctx.agent.gemini_describe(seen["jpeg"], prompt)
                    except Exception as e:
                        return f"[gemini call failed: {e}]"

                async def turn_by(bearing_deg):
                    """The node's turn on this machine: the tool controller's pivot, through
                    the task (`services`), in the node's own result."""
                    replaced = node._goals_active and node.progress.goal is not None
                    if node._goals_active:  # as the rover's arcs replace the goals that were out
                        await _IMPLS["stop"](ctx)
                    flying.append("turn")
                    try:
                        blocks = await loop.run_in_executor(
                            None, protocol.call_tool, out, "turn", {"bearing_deg": float(bearing_deg)})
                    finally:
                        flying.remove("turn")
                    try:
                        state = json.loads(blocks[-1]["text"])
                    except ValueError:
                        return {"turned_deg": 0, "arcs": 0, "stopped": blocks[-1]["text"]}
                    if "turned_deg" not in state:
                        return {"turned_deg": 0, "arcs": 0, "stopped": state.get("reason") or state.get("error")}
                    result = {k: state[k] for k in ("turned_deg", "arcs", "stopped", "grid_stop", "heading_deg",
                                                    "chassis_xy_m", "time_left_s") if k in state}
                    if replaced:
                        result["waypoints_cancelled"] = True
                    return result

                ctx.agent.turn_by = turn_by

                def own_tool(name, impl):
                    acts = name in ACTIONS

                    async def serve(ctx, **params):
                        if acts and name != "stop" and flying:
                            return (f"[refused: {flying[0]} is running and moves the machine until it returns; "
                                    "one motion command at a time]")
                        if not flying:  # (while a machine tool runs, the task is busy with it)
                            # The task hears of every tool call: the mission clock starts with
                            # the first, and a call after the episode's limits is not made.
                            gate = await loop.run_in_executor(
                                None, protocol.call_tool, out, "node_tool",
                                {"name": name, "acts": acts and name not in ("turn", "scan")})
                            text = gate[-1].get("text", "")
                            try:
                                verdict = json.loads(text)
                            except ValueError:
                                return text  # the episode has ended
                            if not verdict.get("proceed"):
                                return f"[refused: {verdict.get('reason')}]"
                        return await impl(ctx, **params)

                    return serve

                own = [name for name in BUS.get("robot_tools", []) if name in _IMPLS]
                described = BUS.get("descriptions") or {}
                for d in TOOL_DEFS:
                    if d["name"] in own:
                        d = dict(d, description=described.get(d["name"], d["description"]).replace(
                            "the last grab_frame's JPEG", "the last camera image a tool returned"))
                        defs.append(d)
                impls.update({name: own_tool(name, gemini_describe if name == "gemini_describe" else _IMPLS[name])
                              for name in own})
            # The harness's own tools the arm's switches turn on, where this checkout has them.
            harness = set(cfg["harness_tools"]) & set(_IMPLS)
            defs += [d for d in TOOL_DEFS if d["name"] in harness]
            impls.update({name: _IMPLS[name] for name in harness})

            if "run_skill" in harness:
                defaults, keep, kept = cfg.get("skill_defaults", {}), cfg.get("skill_keep", {}), {}
                walk = _IMPLS["run_skill"]

                async def run_skill(ctx, name, args=None, start_at=None):
                    merged = {**defaults.get(name, {}), **kept.get(name, {}), **(args or {})}
                    result = await walk(ctx, name, merged, start_at)
                    try:
                        found = json.loads(result).get("vars", {})
                    except (TypeError, ValueError):
                        found = {}
                    kept[name] = {k: found[k] for k in keep.get(name, []) if k in found}
                    return result

                impls["run_skill"] = run_skill
            ctx.registry = ToolRegistry(defs, impls)
            # A walking plan keeps the task's acting tools from the model (ai_agent/plan.py).
            ctx.acting = {d["name"] for d in describe["tools"] if d["acts"]}

            def record(tool, args, result):
                shown = result if isinstance(result, str) else [
                    b.get("text", "[image]") if b.get("type") == "text" else "[image]" for b in result]
                with (out / "node-tools.jsonl").open("a") as f:
                    f.write(json.dumps({"t": time.time(), "tool": tool, "args": args, "result": shown}) + "\n")
                if cfg.get("scripted_calls") and not isinstance(result, str):  # probes: what was shown
                    (out / "node-frames").mkdir(exist_ok=True)
                    for block in result:
                        if block.get("type") == "image":
                            count = len(list((out / "node-frames").iterdir()))
                            (out / "node-frames" / f"{count:03d}-{tool}.jpg").write_bytes(
                                base64.b64decode(block["source"]["data"]))

            ctx.observe_tool = record
            # A non-rover body already has the task's description in its prompt (embodiment_brief).
            extra = "" if cfg.get("task_prompt_in_brief") else " ".join(
                filter(None, [describe.get("prompt"), (BUS or {}).get("prompt"), cfg.get("prompt")]))
            if describe.get("procedure") and not cfg.get("skill"):
                extra += "\n\nProcedure for this job:\n" + describe["procedure"]
            if extra:
                self._conversation.system_prompt += (" " if cfg.get("stock_prompt") else "\n\n") + extra.strip()
            if cfg.get("scripted_calls"):
                self._conversation = Scripted(ctx, list(cfg["scripted_calls"]))
            return await super()._agent_loop(ctx)

    EvalNode().Run()


def supervise():
    describe = protocol.request(out, "describe")

    class Operator(core.BaseNode):
        def Tick(self):
            pass

    with ExitStack() as stack:

        def start(name, role, env=None):
            proc = subprocess.Popen(
                [sys.executable, "-u", __file__, role, str(out)], env=env,
                stdout=stack.enter_context((out / (name + ".log")).open("w")), stderr=subprocess.STDOUT)

            def clean():
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(4)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()

            stack.callback(clean)
            return proc

        if BUS:  # the stack's proxy, in this (its device's) directory
            if not Path("build/host/aigen-proxy-req").exists():
                raise RuntimeError("the task's stack has no proxy in " + os.getcwd())
        else:
            relay = start("relay", "relay")
            end = time.monotonic() + 20
            while not Path("build/host/aigen-proxy-req").exists():
                if relay.poll() is not None or time.monotonic() > end:
                    raise RuntimeError("relay startup")
                time.sleep(0.1)
        node = Operator(core.NodeConfig("eval_operator"))
        latest = {}
        node.Subscribe("/agent/transcript", None,
                       lambda msg: latest.__setitem__("entries", json.loads(str(msg))["entries"]))
        node.Subscribe("/agent/busy", None, lambda msg: latest.__setitem__("busy", bool(msg.busy)))
        if BUS:  # the node can leave the machine driving when its turn ends: the episode waits for rest
            node.Subscribe("/odom", None, lambda msg: latest.__setitem__(
                "pose", (float(msg.pose.x), float(msg.pose.y), float(msg.pose.getYaw()))))
        length, width = describe["body_size"]
        # ground z: the node requires it for its own camera grabs, which a tool-socket
        # task does not use (its cameras are the task's tools); 0 is a placeholder.
        desc = core.RobotDescriptionMsg(json.dumps({"description": json.dumps(
            {"chassis": {"body": {"length": length, "width": width}, "ground": {"z": 0.0}}})}))
        stop = threading.Event()

        def spin():
            while not stop.is_set():
                if not BUS:  # on a stack's bus its robot_description and /odom are the stack's own
                    node.Publish("/robot/description", desc)
                pose = out / "pose.json"
                if pose.exists() and not BUS:
                    x, y, yaw = json.loads(pose.read_text())
                    node.Publish("/odom", core.OdometryMsg({"pose": {
                        "frame": "odom", "x": x, "y": y, "qw": math.cos(yaw / 2), "qz": math.sin(yaw / 2)}}))
                node.Run(True)
                stop.wait(0.05)

        thread = threading.Thread(target=spin, daemon=True)
        thread.start()
        stack.callback(lambda: (stop.set(), thread.join(2)))
        agent = start("ai-agent", "agent", dict(os.environ, NODE_NAME="ai_agent"))

        def wait(check, seconds, what):
            end = time.monotonic() + seconds
            while not check():
                if agent.poll() is not None:
                    raise RuntimeError("agent exited; see ai-agent.log")
                if time.monotonic() > end:
                    raise TimeoutError(what)
                time.sleep(0.15)

        wait(lambda: "entries" in latest and "claude auth: local_cli" in (out / "ai-agent.log").read_text(),
             90, "node startup")

        def request(name, msg):
            responses = [json.loads(str(m)) for _, m in core.sendRequest(name, msg, 3) if m]
            if not responses:
                raise RuntimeError(name + " returned no reply")
            return responses

        enabled = request("agent-enable", core.AgentEnableMsg({"enabled": True}))
        mission = describe["mission"].strip()
        accepted = request("agent-send", core.AgentChatMsg(
            {"entry": {"role": "operator", "source": "portal", "text": mission}}))

        heard, rested, replies = [], [], []

        def answered():
            rows = latest.get("entries", [])
            # An enabled node replies only once it has processed the operator's message. The
            # transcript keeps its last 200 entries, so a long mission scrolls that message out.
            if not heard and any(r["role"] == "operator" and r["text"] == mission for r in rows):
                heard.append(True)
            done = bool(heard and rows and rows[-1]["role"] == "agent")
            if not BUS:
                return done
            # On a stack's bus a robot event can start another turn after a reply. The answer
            # is the mission's: the first reply the node gives with its turn over. The episode
            # still ends only once the node rests (not busy for a few seconds) and the machine
            # stands still, as the rover's operator waits, and what it says in a later turn is
            # kept beside the answer.
            if not done or latest.get("busy"):
                rested.clear()
                return False
            if not replies or replies[-1]["ts"] != rows[-1]["ts"]:
                replies.append(rows[-1])
            pose = latest.get("pose")
            if rested and pose and (math.dist(pose[:2], rested[0][1][:2]) > 0.05
                                    or abs(math.remainder(pose[2] - rested[0][1][2], math.tau)) > 0.03):
                rested.clear()  # still moving on goals it left out
            rested.append((time.monotonic(), pose or (0.0, 0.0, 0.0)))
            return rested[-1][0] - rested[0][0] > 3.0

        try:
            wait(answered, cfg["reply_timeout_s"], "wall clock limit")
            status = {"reply": latest["entries"][-1]["text"]}
        except TimeoutError as e:
            status = {"reply": None, "stop_reason": str(e)}
        if replies:
            status.update(reply=replies[0]["text"], later_replies=[r["text"] for r in replies[1:]])
        (out / "transcript.json").write_text(json.dumps(latest.get("entries", []), indent=2))
        (out / "node-evidence.json").write_text(json.dumps(
            {"entry": "AiAgent.Run", "pid": agent.pid, "enable": enabled, "send": accepted, **status}, indent=2))


if sys.argv[1] == "agent":
    launch_agent()
elif sys.argv[1] == "relay":
    relay = core.Relay("")
    relay.start()
    threading.Event().wait()
else:
    supervise()
