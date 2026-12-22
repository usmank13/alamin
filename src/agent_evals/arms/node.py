"""Node and stock arms: the real Rhizome ai_agent node (`AiAgent.Run`), reached
the way an operator reaches it, in a `bwrap` sandbox that gives it the rover's
filesystem layout and a Claude config directory of its own.

`node` is the harness as designed: its prompt, working memory, persistent memory
and skill graphs. `stock` is the same process, services and task tools with the
node's `harness: stock` switch: Claude Code's preset prompt plus a one-paragraph
brief and the procedure as text, no world digest, no memory, no skill graphs. The
two differ only in what the harness adds.

A task whose machine runs a Rhizome stack names its bus (`describe()["bus"]`:
forest-t2). The node then joins that bus, as the rover's does its stack's
(arms/native_rover.py): /robot/description, /odom, /vision/obstacle and
nav_model's outputs come from the stack's own nodes, and the node's `obstacle`
events and robot state with them, and the node keeps its own driving and camera tools
there (the task names them, and what of the stack's the node finds under its /tmp). A task without one gets a relay of the
node's own, with the body size and the pose the task reports."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from .. import spec as specs
import shutil

from .stock import BRIEF

SRC = Path(__file__).resolve().parents[2]


def command(run: Path, rhizome: Path, bus: dict | None = None) -> tuple[list[str], dict]:
    station = specs.station()
    rt = run / "runtime"
    memory = rt / "data/agent/memory"
    (rt / "claude").mkdir(parents=True, exist_ok=True)
    memory.mkdir(parents=True, exist_ok=True)
    mounts: list[str] = []
    for path in sorted(Path("/").iterdir()):
        if path.name not in ("dev", "proc", "etc", "tmp", "data"):
            mounts += ["--ro-bind", str(path), str(path)]
    for path in sorted(Path("/etc").iterdir()):
        if path.name != "aigen":
            mounts += ["--ro-bind", str(path), str(path)]
    pythonpath = [SRC, rhizome / "src", specs.host_build() / "py", station / "agent-sdk312",
                  station / "native-deps/py", station / "agent-native-deps", station / "agent-genai312"]
    env = {
        "PYTHONPATH": ":".join(map(str, pythonpath)),
        "GST_PLUGIN_PATH": str(station / "native-deps/gst"),
        "AIGEN_CONFIG_PATH": f"/tmp/conf:{rhizome / 'src'}",
        "AIGEN_DEVICE": "dev_machine",
        "AIGEN_HOST_ROVER_ADDRESS": "127.0.0.1",
        "CLAUDE_CONFIG_DIR": "/tmp/claude",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }
    joined: list[str] = []
    where = "/tmp"
    if bus:
        # The stack's device directory holds its proxy's sockets: the node is one more
        # node of the rover device, with the machine's config ahead of the checkout's
        # (as scripts/run_isaac_weeding.sh starts the rover's ai_agent).
        stack = Path(bus["stack"]).resolve()
        where = str(stack / bus["device"])
        joined = ["--bind", str(stack), str(stack)]
        # What the node reads under its own /tmp that is the stack's (its camera streams,
        # nav_model's elevation image): linked there, as on the rover they are one /tmp.
        for name, target in (bus.get("tmp") or {}).items():
            if not (rt / name).is_symlink():
                (rt / name).symlink_to(target)
        env.update(AIGEN_DEVICE="rover", AIGEN_HOST_DEVICE_INDEX="0",
                   AIGEN_CONFIG_PATH=f"{bus['config']}:/tmp/conf:{rhizome / 'src'}")
    cmd = ["bwrap", "--die-with-parent", "--unshare-pid", "--unshare-ipc", *mounts,
           "--dev-bind", "/dev", "/dev", "--proc", "/proc",
           "--bind", str(rt / "etc"), "/etc/aigen", "--bind", str(rt), "/tmp",
           "--bind", str(rt / "data"), "/data", "--bind", str(rt / "opt"), "/opt/aigen",
           "--bind", str(run), str(run), "--bind", str(memory), "/data/agent/memory", *joined,
           "--ro-bind", str(Path.home() / ".claude/.credentials.json"), "/tmp/claude/.credentials.json",
           "--chdir", where, "/usr/bin/python3.12", "-u",
           str(Path(__file__).with_name("node_main.py")), "supervise", str(run)]
    return cmd, env


def stock(run_dir: Path, model: str, spec, describe: dict) -> dict:
    return run(run_dir, model, spec, describe, harness="stock")


def run(run_dir: Path, model: str, spec, describe: dict, harness="full") -> dict:
    """`harness` is the node's `harness:` value: a preset name or a mapping of switches."""
    import os

    from scene_pipeline.rhizome_agent import stage

    rhizome = specs.rhizome_root()
    wall = spec.limits.get("wall_s", 3600)
    try:
        bus = describe.get("bus")
        config = {"claude_auth": "local_cli", "models": {"claude": model}, "enable_default": True}
        if not bus:
            # The task reports its pose once per tool call, so one step can be a whole drive.
            # (On a stack's bus the pose is the stack's /odom, as on the rover.)
            config["working_memory"] = {"jump_m": 1e6}
        else:  # the node's config where this machine differs from the rover (speed, camera)
            config.update(bus.get("node_config") or {})
        switches = specs.harness(harness)
        full = switches["prompt"] == "node"  # the node's own prompt, which carries the task's skill
        graphs = switches["graphs"] != "off"
        embodiment = spec.node.get("embodiment", "machine")
        if not full:  # the task's prompt and procedure follow the brief (node_main)
            config.update(harness=harness, embodiment_brief=BRIEF)
        elif embodiment != "rover":  # the rover's driving and nav-source sections do not describe this body
            brief = " ".join(filter(None, [describe.get("prompt"), (bus or {}).get("prompt"),
                                           spec.node.get("prompt", "")]))
            config.update(embodiment=embodiment, embodiment_brief=brief)
        keys = specs.keys()
        if keys:
            config["keys"] = keys
        if switches["memory"] == "site":  # one store per task, kept across the run directory's episodes
            config["site"] = spec.id
        if "jev" in keys and graphs:  # a graph's `ask` nodes and `until` waits need the decision model
            config["decision"] = {"backend": "jev"}
        stage(rhizome, run_dir, "dual-agent", config)
        earlier = specs.earlier_visit(run_dir)
        if switches["memory"] == "site" and earlier is not None:
            # Trial n of a site arm is the nth visit: it starts from what trial n-1 left.
            sites = earlier / "runtime/data/agent/memory/sites"
            if sites.exists():
                shutil.copytree(sites, run_dir / "runtime/data/agent/memory/sites")
        (run_dir / "node.json").write_text(json.dumps({
            "rhizome": str(rhizome),
            "keys": sorted(keys),
            "harness": switches,
            "stock_prompt": not full,
            "harness_tools": spec.harness_tools() if full else switches["tools"],
            "prompt": spec.node.get("prompt", "") if (full and embodiment == "rover") or (not full and graphs) else "",
            "task_prompt_in_brief": full and embodiment != "rover",
            "skill": spec.node.get("skill") if graphs else None,
            "skill_defaults": {**spec.node.get("skill_defaults", {}), **describe.get("skill_defaults", {})},
            "skill_keep": spec.node.get("skill_keep", {}),
            "reply_timeout_s": wall,
            "bus": bus,
        }, indent=2))
        cmd, env = command(run_dir, rhizome, bus)
        with (run_dir / "supervisor.log").open("w") as log:
            code = subprocess.run(cmd, env={**os.environ, **env}, stdout=log, stderr=subprocess.STDOUT,
                                  timeout=wall + 180).returncode
    except subprocess.TimeoutExpired:
        return {"reply": None, "error": None, "stop_reason": "wall clock limit"}
    except Exception as e:
        return {"reply": None, "error": f"{type(e).__name__}: {e}", "stop_reason": "arm error"}
    evidence = run_dir / "node-evidence.json"
    if code or not evidence.exists():
        tail = (run_dir / "supervisor.log").read_text()[-600:]
        return {"reply": None, "error": f"node supervisor exited {code}: {tail}", "stop_reason": "arm error"}
    status = json.loads(evidence.read_text())
    reply = status.get("reply")
    error = reply if reply and reply.startswith("[internal error") else None
    return {"reply": reply, "error": error, "stop_reason": status.get("stop_reason")}
