"""Replay saved Newton particles and vehicle poses through the mission RTX renderer."""
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

run, out = map(lambda s: Path(s).resolve(), sys.argv[1:3])
record_sensors = "--sensors" in sys.argv[3:]
sys.argv = sys.argv[:1]
from isaacsim import SimulationApp
app = SimulationApp(dict(headless=True, renderer="RaytracedLighting", multi_gpu=False))
import numpy as np
site = str(Path(__file__).resolve().parents[2] / ".venv/lib/python3.12/site-packages")
sys.path.insert(0, site)
import mujoco as mj
sys.path.remove(site)
sys.path.append(site)
import omni.kit.app
omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate("isaacsim.physics.newton", True)
from mixed_sim import core
from bed_profile import BedProfile
from isaac_truck_views import TruckViews

out.mkdir(exist_ok=True)
vehicle = core.vehicle
d, m = core.d, core.m
states = np.load(run / "playback.npz")
steps = states["steps"] + 1
dt = float(states["dt"])
xyz = np.load(run / "soil-playback.npz")["pos"]
q, mp, mq = (states[key] for key in ("qpos", "mocap_pos", "mocap_quat"))
earth = SimpleNamespace(profile=BedProfile(vehicle.definition["bed_interior"]),
                        mass=np.load(run / "scene/mixed-seeds.npz")["mass"])
truck = SimpleNamespace(out=out, vehicle=vehicle, body=m.body("truck").id,
                        hoist=m.joint("hoist").qposadr[0], bed=core.bed, f=core.field, earth=earth)
views = TruckViews(truck, record=record_sensors)
records = [json.loads(line) for line in (run / "sensors/frames.jsonl").read_text().splitlines()]
# First archived playback pose is 80 ms after spawn. Restore the exact spawn
# surface and transforms from the original USD for the initial video sample.
from pxr import Usd, UsdGeom
initial = Usd.Stage.Open(str(run / "site.usdc"))
writer = subprocess.Popen(["ffmpeg","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24",
    "-s","640x480","-r","5","-i","-","-an","-c:v","libx264","-crf","16","-threads","3",
    "-pix_fmt","yuv420p","-movflags","+faststart",str(out/"exterior-yellow.mp4")],stdin=subprocess.PIPE)
for index, rec in enumerate(records):
    t = rec["t"]
    step = round(t / dt)
    k = int(np.searchsorted(steps, step))
    if index and steps[k] != step:
        raise ValueError(f"Missing recorded physics step {step}")
    d.qpos[:], d.mocap_pos[:], d.mocap_quat[:] = q[k], mp[k], mq[k]
    d.time = t
    mj.mj_forward(m, d)
    earth.pos = xyz[k]
    frames = views.capture()
    if index == 0:
        for body, pair in views.ops.items():
            initial_ops = UsdGeom.Xformable(initial.GetPrimAtPath(f"/World/B{body}")).GetOrderedXformOps()
            for op, src in zip(pair, initial_ops, strict=True):
                op.Set(src.Get())
        views.exterior.Set(initial.GetPrimAtPath("/World/Follow").GetAttribute("xformOp:translate").Get())
        dirt = initial.GetPrimAtPath("/World/Dirt")
        for key in ("points","normals","faceVertexCounts","faceVertexIndices"):
            views.soil.GetPrim().GetAttribute(key).Set(dirt.GetAttribute(key).Get())
        frames = views.rig.capture(rt_subframes=4)
    if record_sensors:
        views.archive.write_frames(frames)
    writer.stdin.write(np.ascontiguousarray(frames["exterior"].rgb[:,:,:3]).tobytes())
writer.stdin.close()
if writer.wait():
    raise RuntimeError("Exterior encode failed")
views.close()
app.close()
