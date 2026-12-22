import json
import socket

ACTIONS = ["MoveAhead", "RotateLeft", "RotateRight", "LookUp", "LookDown", "Stop"]
DEFS = [
    dict(
        name="inspect",
        description="Read the front RGB camera and odometer.",
        input_schema=dict(type="object", properties={}),
    ),
    dict(
        name="drive",
        description="Execute one to four identical RoboTHOR actions. Return the new front camera, odometry and contact feedback. Stop declares the current object reached.",
        input_schema=dict(
            type="object",
            properties=dict(
                action=dict(type="string", enum=ACTIONS),
                count=dict(type="integer", minimum=1, maximum=4),
            ),
            required=["action"],
        ),
    ),
]
PROCEDURE = (
    "Inspect nearby objects and track where you saw them. For blocked paths, turn and look for an opening. "
    "MoveAhead drives 0.25 m. Rotation is 30 degrees. Stop only when the requested target is visible and within 1 m. "
    "Read the next instruction after Stop. When the episode ends, summarize."
)


def call(out, op, **kw):
    with socket.socket(socket.AF_UNIX) as s:
        s.settimeout(30)
        s.connect(str(out / "bench.sock"))
        with s.makefile("rwb") as f:
            f.write(json.dumps(dict(op=op, **kw)).encode() + b"\n")
            f.flush()
            return json.loads(f.readline())
