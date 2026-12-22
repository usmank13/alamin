"""Bind Fetch cameras and actuators to AiAgent and submit a portal mission over IPC."""

import importlib.util
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

from pyzome import core

here = Path(__file__).resolve().parent
root = here.parents[1]
out = Path(sys.argv[2])
seed = int(out.name.rsplit("-", 1)[1])
sock = out / "bench.sock"


def rpc(op, **fields):
    with socket.socket(socket.AF_UNIX) as s:
        s.settimeout(180 if op == "finish" else 20)
        s.connect(str(sock))
        with s.makefile("rwb") as wire:
            wire.write(json.dumps(dict(op=op, **fields)).encode() + b"\n")
            wire.flush()
            return json.loads(wire.readline())


def launch_node():
    from ai_agent.tools import TOOL_DEFS, _IMPLS, ToolRegistry
    from sensed_rebar_tools import definition

    path = root / "rhizome/src/ai_agent/ai_agent.main.py"
    spec = importlib.util.spec_from_file_location("fetch_agent_node", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    class FetchNode(module.AiAgent):
        async def _agent_loop(self, ctx):
            async def inspect(ctx):
                return rpc("inspect") + [dict(type="text", text=ctx.world.digest())]

            async def move(ctx, x, y, z):
                if not ctx.agent.is_enabled():
                    return "[refused: agent disabled]"
                result = rpc("move", args=dict(x=x, y=y, z=z))
                return (
                    "[refused: " + result + "]" if isinstance(result, str) else result
                )

            names = {"run_skill", "memory_read", "memory_write", "remember"}
            defs = [d for d in TOOL_DEFS if d["name"] in names]
            defs.append(
                definition("inspect", "Inspect the overhead and side RGB images.")
            )
            ctx.registry = ToolRegistry(
                defs, dict({n: _IMPLS[n] for n in names}, inspect=inspect, move=move)
            )

            def record(tool, args, result):
                with (out / "node-tools.jsonl").open("a") as f:
                    f.write(
                        json.dumps(
                            dict(
                                tool=tool,
                                args=args,
                                result=(
                                    result
                                    if isinstance(result, str)
                                    else "camera observation"
                                ),
                            )
                        )
                        + "\n"
                    )

            ctx.observe_tool = record
            self._conversation.system_prompt += (
                " This embodiment is a fixed-base Fetch arm. Use memory_read to read skills/fetch-reach. "
                "Use run_skill to move and inspect after each graph move. Read fetch-camera if indexed. "
                "Save transferable lessons with memory_write at the end. Each target is new."
            )
            return await super()._agent_loop(ctx)

    FetchNode().Run()


def supervise(agent_script=__file__, publish_sensors=None, *, operator_name="fetch_operator", body_size=(0.6, 0.6)):
    import threading
    from contextlib import ExitStack

    class Operator(core.BaseNode):
        def Tick(self):
            pass

    with ExitStack() as stack:

        def start(name, cmd, env=None):
            proc = subprocess.Popen(
                cmd,
                env=env,
                stdout=stack.enter_context((out / (name + ".log")).open("w")),
                stderr=subprocess.STDOUT,
            )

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

        relay = start("relay", [sys.executable, __file__, "relay", str(out)])
        end = time.monotonic() + 20
        while not Path("build/host/aigen-proxy-req").exists():
            if relay.poll() is not None or time.monotonic() > end:
                raise RuntimeError("relay startup")
            time.sleep(0.1)
        node = Operator(core.NodeConfig(operator_name))
        latest = {}

        def receive(msg):
            latest["entries"] = json.loads(str(msg))["entries"]

        node.Subscribe("/agent/transcript", None, receive)
        desc = core.RobotDescriptionMsg(
            json.dumps(
                {
                    "description": json.dumps(
                        {"chassis": {"body": {"length": body_size[0], "width": body_size[1]}}}
                    )
                }
            )
        )
        stop = threading.Event()

        def spin():
            while not stop.is_set():
                node.Publish("/robot/description", desc)
                if publish_sensors:
                    publish_sensors(node)
                node.Run(True)
                stop.wait(0.05)

        thread = threading.Thread(target=spin, daemon=True)
        thread.start()
        stack.callback(lambda: (stop.set(), thread.join(2)))
        agent = start(
            "ai-agent",
            [sys.executable, "-u", agent_script, "agent", str(out)],
            dict(os.environ, NODE_NAME="ai_agent"),
        )

        def wait(check, seconds):
            end = time.monotonic() + seconds
            while not check():
                if agent.poll() is not None:
                    raise RuntimeError("Agent exited. See ai-agent.log")
                if time.monotonic() > end:
                    raise TimeoutError("Node or reply deadline")
                time.sleep(0.15)

        wait(
            lambda: "entries" in latest
            and "claude auth: local_cli" in (out / "ai-agent.log").read_text(),
            60,
        )

        def request(name, msg):
            responses = [
                json.loads(str(m)) for _, m in core.sendRequest(name, msg, 3) if m
            ]
            if not responses:
                raise RuntimeError(name + " returned no reply")
            return responses

        enabled = request("agent-enable", core.AgentEnableMsg(dict(enabled=True)))
        text = (out / "mission.txt").read_text().strip()
        accepted = request(
            "agent-send",
            core.AgentChatMsg(
                dict(entry=dict(role="operator", source="portal", text=text))
            ),
        )

        def answered():
            rows = latest.get("entries", [])
            # An enabled node only replies after it processes the operator message.
            return bool(
                rows
                and rows[-1]["role"] == "agent"
                and any(r["role"] == "operator" and r["text"] == text for r in rows)
            )

        wait(answered, int(os.environ.get("MISSION_REPLY_TIMEOUT", "420")))
        rows = latest["entries"]
        (out / "transcript.json").write_text(json.dumps(rows, indent=2))
        (out / "node-evidence.json").write_text(
            json.dumps(
                dict(
                    entry="AiAgent.Run",
                    pid=agent.pid,
                    enable=enabled,
                    send=accepted,
                    seed=seed,
                ),
                indent=2,
            )
        )
        rpc("finish", reply=rows[-1]["text"])


if __name__ != "__main__":
    pass
elif sys.argv[1] == "agent":
    launch_node()
elif sys.argv[1] == "relay":
    import threading

    relay = core.Relay("")
    relay.start()
    threading.Event().wait()
else:
    supervise()
