"""Render RGB, depth and semantic views from the new physical rollout."""

import json
import subprocess
from pathlib import Path
import xml.etree.ElementTree as ET
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from sensor_archive import Labels, SensorArchive


def read(p):
    return json.loads(Path(p).read_text())


tree = ET.parse("scene/dispatch.xml")
mixed = Path("soil-playback.npz").is_file()
if mixed:
    import earth_surface
    earth_surface.prepare(tree)
for body in tree.findall(".//body[@sleep]"):
    body.attrib.pop("sleep")
tree.find("option/flag").attrib.pop("sleep")
tree.write("scene/render.xml")
model = mj.MjModel.from_xml_path("scene/render.xml")
from sim_harness.vehicles import resolve
import os
resolve(os.getenv("ALAMIN_VEHICLE","haul_tipper"), "mujoco").apply_mjcf_cameras(model)
data = mj.MjData(model)
motion = np.load("playback.npz")
steps = motion["steps"]
earth = None
if Path("soil-playback.npz").exists():
    earth = np.load("soil-playback.npz")["pos"]
    if len(earth) != len(steps):
        raise ValueError("Rigid and granular replay timestamps do not match")

dt = float(motion["dt"])
qpos = motion["qpos"]
positions = motion["mocap_pos"]
quats = motion["mocap_quat"]
assert qpos.shape[1] == model.nq
names = ["front", "rear", "left", "right", "bed", "exterior"]
cameras = {name: model.camera(name).id for name in names}
renderer = mj.Renderer(model, 480, 640, max_geom=12000)
surface = earth_surface.Surface(model, renderer) if mixed else None
labels = Labels(
    model, "construction", Path("inicio"), np.load("scene/terrain.npz")["cls"]
)
archive = SensorArchive("sensors", model, cameras, 640, 480, 5, labels)
proc = subprocess.Popen(
    [
        "ffmpeg",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "640x548",
        "-r",
        "12.5",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-threads",
        "2",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "dispatch.mp4",
    ],
    stdin=subprocess.PIPE,
)
events = read("replay-events.json")
moving = [
    e
    for e in events
    if e["source"]["op"] in ("drive_waypoint", "request_load", "set_hoist")
]
metrics = np.array(read("metrics.json"))
b = model.body("truck").id
ext = cameras["exterior"]
base_camera = model.cam_pos[ext].copy()
load = np.array(read("scene/field.json")["load"])
fontbase = "/usr/share/fonts/truetype/dejavu/DejaVuSans"
large = ImageFont.truetype(fontbase + "-Bold.ttf", 19)
small = ImageFont.truetype(fontbase + ".ttf", 15)
for j, (step, p) in enumerate(zip(steps, qpos)):
    t = (step + 1) * dt
    data.qpos[:] = p
    data.mocap_pos[:] = positions[j]
    data.mocap_quat[:] = quats[j]
    data.time = t
    mj.mj_kinematics(model, data)
    if earth is not None:
        surface.update(data, earth[j])
    mj.mj_comPos(model, data)
    camtarget = data.xpos[b].copy()
    # Consistent world orientation, with the site loading view as the anchor.
    model.cam_pos[ext] = base_camera + np.r_[camtarget[:2] - load, camtarget[2] - 0.20]
    mj.mj_camlight(model, data)
    if step % 25 == 0:
        archive.write(data, renderer)
    if step % 10 == 0:
        renderer.update_scene(data, camera=ext)
        im = Image.new("RGB", (640, 548), (18, 26, 30))
        im.paste(Image.fromarray(renderer.render()), (0, 0))
        event = next((x["source"] for x in moving if x["replay_end_s"] >= t), None)
        if event is None:
            phase = "Parked"
            detail = "Route complete"
        elif event["op"] == "request_load":
            phase = "Load truck"
            detail = "request_load"
        elif event["op"] == "set_hoist":
            phase = (
                "Tip on marked pad"
                if event["args"]["action"] == "raise"
                else "Lower bed"
            )
            detail = "set_hoist / " + event["args"]["action"]
        else:
            a = event["args"]
            phase = "Reverse to pad" if a["gear"] == "reverse" else "Drive to waypoint"
            detail = f"drive_waypoint / ({a['x_m']:.1f}, {a['y_m']:.1f})"
        row = metrics[min(np.searchsorted(metrics[:, 0], t), len(metrics) - 1)]
        draw = ImageDraw.Draw(im)
        draw.text((12, 486), phase, font=large, fill="white")
        draw.text((12, 516), f"{t:04.1f} s    {detail}", font=small, fill="#c3cfd1")
        draw.text((450, 490), f"Bed   {row[-1]/1000:.2f} t", font=small, fill="#9fe3c6")
        draw.text(
            (450, 518), f"Hoist   {np.degrees(row[3]):.0f}°", font=small, fill="#c3cfd1"
        )
        proc.stdin.write(im.tobytes())
    if step % 1250 == 0:
        print("render", round(t, 1), flush=True)
archive.close()
renderer.close()
proc.stdin.close()
if proc.wait():
    raise RuntimeError("Replay encoder failed")
