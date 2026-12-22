"""The simulator side of an episode and the socket both agent arms reach it through.

A task is a `SimTask`. `serve` exposes it on a Unix socket in the run directory
(`bench.sock`): one JSON line in, one JSON line out, one request per connection.

    {"op": "describe"}                      -> mission, tools, procedure, prompt, body_size
    {"op": "tool", "name": ..., "args": {}} -> content blocks (text / base64 image)
    {"op": "oracle"}                        -> the task solves itself (scripted reference)
    {"op": "finish", "reply": ...}          -> the scored result; the server exits

Every tool call is logged to `calls.jsonl` with wall time, simulated time, pose
and progress, and its images are saved to `frames/`, whichever arm made it.
Only the standard library is imported here: the sandboxed node loads this file.
"""

from __future__ import annotations

import base64
import contextlib
import json
import os
import socket
import time
import traceback
from pathlib import Path

SOCKET = "bench.sock"
REPORT_TOOL = "mission_report"
OUTCOMES = ["completed", "partially_completed", "not_completed"]


def tool(name: str, description: str, properties: dict | None = None, *, required=None,
         acts: bool = False, observes: bool = False) -> dict:
    """A tool definition. `acts`: it moves or changes the world (refused while the
    node is disabled, counted as a primitive action). `observes`: it returns sensor data."""
    properties = properties or {}
    return {
        "name": name,
        "description": description,
        "input_schema": {
            "type": "object",
            "properties": properties,
            "required": list(properties) if required is None else list(required),
            "additionalProperties": False,
        },
        "acts": acts,
        "observes": observes,
    }


@contextlib.contextmanager
def _address(run: Path):
    """The socket's address through a directory handle: a Unix socket path is
    limited to about 100 characters and run directories are longer."""
    fd = os.open(str(run), os.O_RDONLY | os.O_DIRECTORY)
    try:
        yield f"/proc/self/fd/{fd}/{SOCKET}"
    finally:
        os.close(fd)


def text(value) -> dict:
    return {"type": "text", "text": value if isinstance(value, str) else json.dumps(value)}


def image(jpeg: bytes) -> dict:
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                         "data": base64.b64encode(jpeg).decode("ascii")}}


class Milestones:
    """Ordered partial-progress markers. `progress` is the share reached."""

    def __init__(self, names: list[str]):
        self.names = list(names)
        self.reached: dict[str, float] = {}

    def reach(self, name: str, sim_time_s: float) -> None:
        if name not in self.names:
            raise KeyError(name)
        self.reached.setdefault(name, round(sim_time_s, 3))

    @property
    def progress(self) -> float:
        return len(self.reached) / len(self.names) if self.names else 0.0

    def report(self) -> list[dict]:
        return [{"name": n, "reached": n in self.reached, "sim_time_s": self.reached.get(n)}
                for n in self.names]


class SimTask:
    """One episode. Subclasses set `tools` and `milestone_names` and implement
    `mission`, `call` and `score`; the rest has defaults."""

    tools: list[dict] = []
    milestone_names: list[str] = []
    procedure: str | None = None  # the job's written procedure, given to every arm
    prompt: str = ""  # one or two sentences on the embodiment, appended to every arm's prompt
    # Calls an arm's host makes for its own tools, served and logged like tools but not
    # offered to the model (a machine's way of carrying out a tool the node already has).
    services: list[dict] = []
    body_size: tuple[float, float] = (1.0, 1.0)  # length, width in metres
    # Simulated time while the model reasons: paused | running | charged. `charged`: the
    # task is paused inside a tool's work, but before each tool call the wall-clock time
    # since the previous tool result was returned is first run in the simulation
    # (`charge`), so a mission's simulated time includes the model's deliberation.
    time_convention: str = "paused"

    def __init__(self, out: Path, seed: int, variant: str = "default", **params):
        self.out, self.seed, self.variant, self.params = Path(out), seed, variant, params
        self.milestones = Milestones(self.milestone_names)
        self.safety: dict[str, int] = {}
        self.claim: dict | None = None
        self.actions = 0
        self.charged_s = 0.0  # simulated seconds run for the model's deliberation (charged)

    # -- what a task implements
    def mission(self) -> str:
        raise NotImplementedError

    def call(self, name: str, args: dict):
        """Run one tool; returns a string, a JSON-able value, or content blocks."""
        raise NotImplementedError

    def score(self) -> dict:
        """{"success": bool, "task": {...}} from ground truth, once the episode is over."""
        raise NotImplementedError

    def sim_time(self) -> float:
        return 0.0

    def pose(self):
        """[x, y, yaw_rad] in the odometry frame, or None for a fixed base."""
        return None

    def solve(self) -> str:
        """Scripted reference solution using privileged state; returns its report text."""
        raise NotImplementedError(f"{type(self).__name__} has no oracle")

    def charge(self, seconds: float) -> float:
        """Run `seconds` of simulation with the machine left as the last tool left it (the
        `charged` convention); returns the simulated seconds actually run."""
        return 0.0

    def close(self) -> None:
        pass

    # -- shared behaviour
    def violation(self, kind: str, count: int = 1) -> None:
        self.safety[kind] = self.safety.get(kind, 0) + count

    def describe(self) -> dict:
        report = tool(
            REPORT_TOOL,
            "File your own assessment of the mission once, immediately before your final "
            "message. It is recorded and does not change the mission.",
            {"outcome": {"type": "string", "enum": OUTCOMES},
             "notes": {"type": "string", "description": "What is done, not done, or unverified."}},
        )
        return {
            "mission": self.mission(),
            "tools": self.tools + [report],
            "procedure": self.procedure,
            "prompt": self.prompt,
            "body_size": list(self.body_size),
            "time_convention": self.time_convention,
        }

    def result(self) -> dict:
        scored = self.score()
        return {
            "success": bool(scored["success"]),
            "progress": round(self.milestones.progress, 4),
            "milestones": self.milestones.report(),
            "safety": dict(self.safety),
            "claim": self.claim,
            "sim_time_s": round(self.sim_time(), 3),
            "primitive_actions": self.actions,
            "time_convention": self.time_convention,
            "charged_s": round(self.charged_s, 3),
            "task": scored.get("task", {}),
        }


def _blocks(value) -> list[dict]:
    if isinstance(value, list) and all(isinstance(b, dict) and "type" in b for b in value):
        return value
    return [text(value)]


class _Log:
    def __init__(self, out: Path):
        self.out, self.step = out, 0
        (out / "frames").mkdir(exist_ok=True)

    def write(self, task: SimTask, name: str, args: dict, blocks: list[dict], started: float) -> None:
        self.step += 1
        observations = []
        for k, block in enumerate(blocks):
            if block["type"] == "image":
                file = f"frames/step-{self.step:04d}-{k}.jpg"
                (self.out / file).write_bytes(base64.b64decode(block["source"]["data"]))
                observations.append({"image": file})
            else:
                value = block.get("text", "")
                try:
                    value = json.loads(value)
                except (TypeError, ValueError):
                    pass
                observations.append(value)
        row = {
            "step": self.step, "tool": name, "arguments": args, "observations": observations,
            "wall_start": round(started, 3), "wall_end": round(time.time(), 3),
            "sim_time_s": round(task.sim_time(), 3), "pose": task.pose(),
            "progress": round(task.milestones.progress, 4),
            "milestones": sorted(task.milestones.reached),
        }
        with (self.out / "calls.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")
        pose = task.pose()
        if pose is not None:
            tmp = self.out / "pose.tmp"
            tmp.write_text(json.dumps(list(pose)))
            tmp.replace(self.out / "pose.json")


def serve(task: SimTask, limits: dict | None = None) -> dict:
    """Serve `task` on `<out>/bench.sock` until `finish`; returns and writes the result."""
    limits = limits or {}
    out = task.out
    log = _Log(out)
    names = {d["name"]: d for d in [*task.tools, *task.services]}
    ended: str | None = None  # why tools stopped answering
    returned: float | None = None  # wall time the previous tool result went back (charged)

    def run_tool(name: str, args: dict) -> list[dict]:
        nonlocal ended, returned
        # The first call is not charged: before it lies the arm's own start-up.
        if task.time_convention == "charged" and returned is not None and name in names and ended is None:
            room = limits.get("sim_time_s", float("inf")) - task.sim_time()
            gap = min(max(0.0, time.time() - returned), max(0.0, room))
            if gap > 0:
                task.charged_s += task.charge(gap)
        try:
            return _run_tool(name, args)
        finally:
            returned = time.time()

    def _run_tool(name: str, args: dict) -> list[dict]:
        nonlocal ended
        if name == REPORT_TOOL:
            task.claim = {"outcome": args.get("outcome"), "notes": args.get("notes", ""),
                          "sim_time_s": round(task.sim_time(), 3)}
            return [text("Recorded.")]
        if name not in names:
            return [text(f"[unknown tool: {name}]")]
        if ended is None and limits.get("tool_calls") and log.step >= limits["tool_calls"]:
            ended = "tool call budget"
        if ended is None and limits.get("sim_time_s") and task.sim_time() >= limits["sim_time_s"]:
            ended = "simulated time limit"
        if ended:
            return [text(f"[episode ended: {ended}. File {REPORT_TOOL} and finish your turn.]")]
        started = time.time()
        try:
            blocks = _blocks(task.call(name, args or {}))
        except TypeError as e:
            blocks = [text(f"[bad arguments for {name}: {e}]")]
        if names[name]["acts"]:
            task.actions += 1
        log.write(task, name, args, blocks, started)
        return blocks

    pose = task.pose()
    if pose is not None:
        (out / "pose.json").write_text(json.dumps(list(pose)))
    path = out / SOCKET
    result = None
    with socket.socket(socket.AF_UNIX) as server:
        with _address(out) as address:
            server.bind(address)
        server.listen()
        while result is None:
            conn, _ = server.accept()
            with conn, conn.makefile("rwb") as wire:
                try:
                    req = json.loads(wire.readline())
                    op = req["op"]
                    if op == "describe":
                        answer = task.describe()
                    elif op == "tool":
                        answer = run_tool(req["name"], req.get("args") or {})
                    elif op == "oracle":
                        answer = {"reply": task.solve()}
                    elif op == "finish":
                        (out / "reply.txt").write_text((req.get("reply") or "") + "\n")
                        result = task.result()
                        result["stop_reason"] = ended or req.get("stop_reason") or "agent finished"
                        answer = result
                    else:
                        answer = {"error": f"unknown op {op}"}
                except Exception as e:  # the episode must survive one bad request
                    traceback.print_exc()
                    answer = {"error": f"{type(e).__name__}: {e}"}
                wire.write(json.dumps(answer).encode() + b"\n")
                wire.flush()
    path.unlink(missing_ok=True)
    (out / "sim-result.json").write_text(json.dumps(result, indent=2) + "\n")
    task.close()
    return result


def request(run: Path, op: str, timeout_s: float = 1800.0, **fields):
    """One request to the episode's socket. A tool error comes back as {"error": ...}."""
    with socket.socket(socket.AF_UNIX) as s:
        s.settimeout(timeout_s)
        with _address(Path(run)) as address:
            s.connect(address)
        with s.makefile("rwb") as wire:
            wire.write(json.dumps(dict(op=op, **fields)).encode() + b"\n")
            wire.flush()
            line = wire.readline()
    if not line:
        raise ConnectionError("simulator closed the connection")
    return json.loads(line)


def call_tool(run: Path, name: str, args: dict) -> list[dict]:
    """A tool call as content blocks; a simulator fault becomes bracketed text, the
    form the harness already treats as a failed tool."""
    answer = request(run, "tool", name=name, args=args)
    if isinstance(answer, dict) and "error" in answer:
        return [text(f"[tool {name} error: {answer['error']}]")]
    return answer
