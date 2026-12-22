"""Kit entry point for the dump truck under the Rhizome stack: the truck simulator run
continuously on the wall clock, presenting the interfaces sim_harness.runtime gives the
forest carrier's stack (scripts/run_isaac_haul.sh starts it; cwd is the site's scene).

    python haul_stack_boot.py STACK_DIR

    STACK_DIR/ipc/setpoints.sock     in: drive_control's wheel references, from the simulated
                                     motor bus ("wheels" packets, scene_pipeline.isaac_drive_bus)
    STACK_DIR/ipc/feedback-*.sock    out: wheel speeds and the chassis pose, every step
    STACK_DIR/ipc/rover/combo/nav/*  out: the four nav cameras as RGB-D shared-memory streams
    STACK_DIR/ipc/truck.sock         the machine's own controls: request_load, set_hoist,
                                     state, finish (one JSON line each way)
    STACK_DIR/articulation.jsonl     the chassis track (scoring and probes)
    STACK_DIR/snapshot/              every camera's frame when asked (a file `request`)

The drive train is the truck's: the four wheel references become a speed and a yaw rate,
then a speed and a steering angle on the simulator's bicycle model, with the simulator's
own acceleration limits (scene_pipeline.truck_machine). The bed interlock stays with the
machine: no travel with the bed raised.

Environment: HAUL_MISSION_DIR, HAUL_SITE_PACKAGES, HAUL_STATION, HAUL_PHYSICS as
evals/isaac/haul_boot.py; HAUL_RENDER (JSON: SimulationApp `app` overrides and carb
`settings`, the transit profile's renderer); HAUL_CAPTURE_FPS (default 8) and
HAUL_CAPTURE_FPS_AWAKE (default 4): camera frames per second of wall time while the
material sleeps (the truck may travel) and while it is stepped (the truck stands; the
renderer otherwise takes most of the time the material needs).
"""

import json
import math
import os
import socket
import sys
import time
from pathlib import Path

out = Path(sys.argv[1])
sys.argv = sys.argv[:1]
mission_dir = os.environ["HAUL_MISSION_DIR"]
sys.path.insert(0, mission_dir)
os.environ["HAUL_STACK"] = "1"
os.environ.setdefault("HAUL_RT_SUBFRAMES", "1")
os.environ.setdefault("HAUL_SOIL_MESH_EVERY", "5")
from isaacsim import SimulationApp

render = json.loads(os.getenv("HAUL_RENDER") or "{}")
app = SimulationApp({
    "headless": True, "renderer": "RaytracedLighting", "multi_gpu": False,
    "active_gpu": int(os.getenv("ISAAC_RENDER_GPU", "0")),
    "disable_viewport_updates": True, "fast_shutdown": True, **(render.get("app") or {}),
})
import carb

for key, value in (render.get("settings") or {}).items():
    carb.settings.get_settings().set(key, value)
site = os.environ["HAUL_SITE_PACKAGES"]
sys.path.insert(0, site)
import mujoco  # noqa: F401  the truck asset is read with its MJCF schema

sys.path.remove(site)
sys.path.append(site)
import numpy as np
import omni.kit.app

omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate("isaacsim.physics.newton", True)
import isaac_truck
import isaac_truck_views
from mixed_sim import core, encode_scalar
from scene_pipeline import truck_machine as tm
from scene_pipeline.rhizome_camera import ShmCamera
from sim_harness.runtime import FramePusher

isaac_truck_views.TruckViews.record = lambda self: None  # no sensor archive on the stack
here = Path(mission_dir)
rock_contact = json.loads((here / "rock_material.json").read_text())
soil_material = json.loads((here / "soil_material.json").read_text())
soil_material.update(core.vehicle.definition["backends"]["isaac"].get("soil_contact", {}))
physics = {"sleep": True, "settle_s": 3.0, "coupling_stride": 2, **json.loads(os.getenv("HAUL_PHYSICS") or "{}")}
truck = isaac_truck.IsaacTruck(out, app, rock_contact=rock_contact, soft_start=True, soil_material=soil_material,
                               **physics)
for key, value in (render.get("settings") or {}).items():  # again now the stage is built
    carb.settings.get_settings().set(key, value)

ipc = out / "ipc"
ipc.mkdir(parents=True, exist_ok=True)
fps = float(os.getenv("HAUL_CAPTURE_FPS") or 8)
fps_awake = float(os.getenv("HAUL_CAPTURE_FPS_AWAKE") or 4)
NAV = ("front", "rear", "left", "right")
WHEELS = ("front_left", "front_right", "rear_left", "rear_right")
writers = {}
for position in NAV:
    path = ipc / "rover/combo/nav" / position
    path.mkdir(parents=True, exist_ok=True)
    writers[position] = ShmCamera(str(path / "shm"), 640, 480, fps=int(fps))
pusher = FramePusher()
snapshots = out / "snapshot"
snapshots.mkdir(exist_ok=True)

setpoints = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
setpoints.setblocking(False)
(ipc / "setpoints.sock").unlink(missing_ok=True)
setpoints.bind(str(ipc / "setpoints.sock"))
feedback = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
feedback.setblocking(False)
controls = socket.socket(socket.AF_UNIX)
(ipc / "truck.sock").unlink(missing_ok=True)
controls.bind(str(ipc / "truck.sock"))
controls.listen()
controls.setblocking(False)
trace = (out / "articulation.jsonl").open("w", buffering=1)
timing = (out / "timing.jsonl").open("w", buffering=1)

state = dict(refs=None, refs_at=-math.inf, steer=0.0, angles={w: 0.0 for w in WHEELS}, yaw=truck.yaw,
             next_capture=time.monotonic(), start=None, captures=0, render_s=0.0, rig_s=0.0,
             window=(0.0, time.monotonic()), interlock=False)
CATCH_UP_S = 0.25


def drain():
    """Take what the motor bus has sent. Every step, also while the machine works standing
    still: a sender must never find this socket full."""
    while True:
        try:
            packet = json.loads(setpoints.recv(8192))
        except BlockingIOError:
            break
        if packet["name"] == "wheels":
            state["refs"], state["refs_at"] = packet["value"], time.monotonic()


def command():
    """The drive train: the motors' latest references as the truck's speed and steering."""
    drain()
    if state["refs"] is None or time.monotonic() - state["refs_at"] > 0.5:
        return 0.0, 0.0  # the motors' watchdog
    v, steer = tm.steer(*tm.twist(state["refs"]), truck.wheelbase)
    state["interlock"] = bool(truck.d.qpos[truck.hoist] > 0.09 and abs(v) > 0)
    if state["interlock"]:
        return 0.0, 0.0  # no travel with the bed raised
    return v, steer


def service():
    """After every simulator step: the sample, the cameras when due, and the pace."""
    d = truck.d
    drain()
    sim_s, now = float(d.time), time.monotonic()
    dt = core.dt
    v = float(truck.rolling_speed)
    w = math.atan2(math.sin(truck.yaw - state["yaw"]), math.cos(truck.yaw - state["yaw"])) / dt
    state["yaw"] = truck.yaw
    speeds = tm.wheel_speeds(v, w, WHEELS)
    for name, rate in speeds.items():
        state["angles"][name] += rate * dt
    xyz = [float(c) for c in d.xpos[truck.body]]
    quat = [float(c) for c in d.xquat[truck.body]]
    sample = dict(time=now, wheels=speeds, wheel_angles=state["angles"], wheel_torques={k: 0.0 for k in WHEELS},
                  chassis=dict(sim_s=sim_s, xyz=xyz, quat_wxyz=quat))
    data = json.dumps(sample).encode()
    for name in ("0", "bus"):
        try:
            feedback.sendto(data, str(ipc / f"feedback-{name}.sock"))
        except (FileNotFoundError, ConnectionRefusedError, BlockingIOError):
            pass
    if truck.steps % 2 == 0:
        trace.write(json.dumps(dict(time=now, wall=time.time(), simulation_s=sim_s, xyz=xyz, quat_wxyz=quat,
                                    drive=[v, w], hoist_rad=float(d.qpos[truck.hoist]), asleep=truck.asleep)) + "\n")
    if now >= state["next_capture"]:
        began = time.perf_counter()
        capture_ns = time.time_ns()
        frames = truck.rs.capture()
        for position, writer in writers.items():
            f = frames[position]
            pusher.put(writer, f.rgb, np.nan_to_num(f.depth_m, nan=0.0, posinf=0.0), capture_ns)
        if (snapshots / "request").exists():
            arrays = {}
            for name, f in frames.items():
                arrays[name + "_rgb"] = f.rgb
                arrays[name + "_depth_m"] = np.asarray(f.depth_m, np.float32)
            np.savez(snapshots / "frames.tmp.npz", simulation_s=sim_s, wall_ns=capture_ns, **arrays)
            (snapshots / "frames.tmp.npz").replace(snapshots / "frames.npz")
            (snapshots / "request").unlink(missing_ok=True)
        state["captures"] += 1
        state["render_s"] += time.perf_counter() - began
        period = 1 / (fps if truck.asleep else fps_awake)
        state["next_capture"] = max(state["next_capture"] + period, time.monotonic() + period - 1 / fps)
    # Never faster than real time; a stall is dropped, not made up.
    if state["start"] is None:
        state["start"] = time.monotonic() - sim_s
    late = time.monotonic() - (state["start"] + sim_s)
    if late > CATCH_UP_S:
        state["start"] += late - CATCH_UP_S
    elif late < 0:
        time.sleep(-late)
    sim0, wall0 = state["window"]
    if sim_s - sim0 >= 5.0:
        wall = time.monotonic()
        timing.write(json.dumps(dict(simulation_s=round(sim_s, 2), rtf=round((sim_s - sim0) / (wall - wall0), 3),
                                     captures=state["captures"], render_s=round(state["render_s"], 2),
                                     renderer_s=round(state["rig_s"], 2),
                                     asleep=truck.asleep)) + "\n")
        state["window"] = (sim_s, wall)
        state["captures"], state["render_s"], state["rig_s"] = 0, 0.0, 0.0


rig_capture = truck.rs.rig.capture


def timed_rig_capture(**kwargs):  # the renderer's share of a capture, for timing.jsonl
    began = time.perf_counter()
    try:
        return rig_capture(**kwargs)
    finally:
        state["rig_s"] += time.perf_counter() - began


truck.rs.rig.capture = timed_rig_capture
sample_ = truck._sample


def sampled():
    sample_()
    service()


truck._sample = sampled


def machine_state():
    d = truck.d
    return dict(time_s=round(float(d.time), 2), speed_m_s=round(float(truck.rolling_speed), 2),
                hoist_deg=round(math.degrees(float(d.qpos[truck.hoist])), 1),
                load_cell_kg=round(max(0.0, float(np.mean(truck.weigh))) if truck.weigh else 0.0, 1),
                bed_interlock=state["interlock"])


def control(op, args):
    if op == "state":
        return machine_state()
    if op == "request_load":
        result = truck.load()
    elif op == "set_hoist":
        result = truck.set_hoist(args["action"])
    elif op == "finish":
        return truck.finish()
    else:
        raise ValueError(f"unknown control {op!r}")
    truck.events.append(dict(op=op, args=args, time=float(truck.d.time), result=result))
    return dict(result=result, **machine_state())


print(json.dumps({"ready": True}), flush=True)
done = False
while not done and not (out / "stop").exists():
    try:
        conn, _ = controls.accept()
    except BlockingIOError:
        conn = None
    if conn is not None:
        conn.setblocking(True)
        with conn, conn.makefile("rwb") as wire:
            try:
                request = json.loads(wire.readline())
                answer = control(request["op"], request.get("args") or {})
                done = request["op"] == "finish"
            except Exception as error:  # the machine answers, the loop goes on
                import traceback

                traceback.print_exc()
                answer = {"error": f"{type(error).__name__}: {error}"}
            wire.write(json.dumps(answer, default=encode_scalar, allow_nan=False).encode() + b"\n")
            wire.flush()
        continue
    truck.step(*command())
pusher.close()
for writer in writers.values():
    writer.close()
trace.close()
app.close()
