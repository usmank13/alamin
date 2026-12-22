"""Verify the live Isaac capture and package films, calibrated sensors, trace and states."""

import json
import tarfile
import sys
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

root = Path.cwd()
mission = Path(__file__).resolve().parent
meta = json.loads(Path("sensors/manifest.json").read_text())
frames = [
    json.loads(line) for line in Path("sensors/frames.jsonl").read_text().splitlines()
]
if not meta["complete"] or meta["renderer"] != "Isaac Sim 6.1 RTX" or not frames:
    raise ValueError("Incomplete Isaac sensor capture")
if not np.allclose(np.diff([f["t"] for f in frames]), 0.2):
    raise ValueError("Camera timestamps are not spaced at 5 Hz")
vehicle = json.loads(Path("vehicle.json").read_text())
expected = {c["name"] for c in vehicle["cameras"]} | {"exterior"}
if set(meta["K"]) != expected:
    raise ValueError("Recorded cameras differ from the vehicle and exterior rig")
for camera in expected:
    base = Path("sensors") / camera
    stream = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=nb_frames,width,height",
                "-of",
                "json",
                str(base / "rgb.mp4"),
            ]
        )
    )["streams"][0]
    if (stream["width"], stream["height"], int(stream["nb_frames"])) != (
        640,
        480,
        len(frames),
    ):
        raise ValueError(f"RGB frame count mismatch for {camera}")
    for modality in ["depth", "semantic"]:
        files = sorted((base / modality).glob("*.png"))
        if len(files) != len(frames):
            raise ValueError(f"{camera} {modality} lost frames")
        if any(
            Image.open(files[i]).size != (640, 480) for i in (0, len(files) // 2, -1)
        ):
            raise ValueError(f"{camera} {modality} frame shape mismatch")
Path("verification.log").write_text(
    f"Verified {len(expected)} RTX RGB-D and semantic streams with {len(frames)} frames each.\n"
)
for name in ("audit.py", "audit_mixture.py", "audit_bed_motion.py"):
    subprocess.run([sys.executable, str(mission / name)], check=True)
events = json.loads(Path("events.json").read_text())
if any(e["op"] == "request_load" for e in events):
    subprocess.run([sys.executable, str(mission / "mixed_review.py")], check=True)
# Keep the first sustained drive after pickup available for inspecting the load.
loaded_at = next((e["time"] for e in events if e["op"] == "request_load"
                  and "complete" in str(e.get("result", "")).lower()), None)
if loaded_at is not None:
    tipped_at = next((e["time"] for e in events if e["op"] == "set_hoist"
                      and e["args"]["action"] == "raise"), frames[-1]["t"])
    length = min(16., tipped_at - loaded_at, frames[-1]["t"] - loaded_at)
    if length > 1:
        command = ["ffmpeg", "-y", "-loglevel", "error"]
        for view in ("exterior", "bed"):
            command += ["-ss", str(loaded_at), "-i", f"sensors/{view}/rgb.mp4"]
        subprocess.run(command + ["-t", str(length), "-filter_complex", "hstack",
                       "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
                       "-movflags", "+faststart", "haul.mp4"], check=True)
items = [
    "sensors",
    "site.usdc",
    "agent-calls.jsonl",
    "reply.txt",
    "mission.txt",
    "result.json",
    "material-audit.json",
    "bed-motion.json",
    "route-audit.json",
    "events.json",
    "metrics.json",
    "playback.npz",
    "soil-playback.npz",
    "replay-events.json",
    "verification.log",
    "vehicle.json",
    "credits.txt",
]
if vehicle.get("bed_interior"):
    subprocess.run([sys.executable, str(mission / "audit_bed_fit.py")], check=True)
    items.append("bed-fit.json")
    if Path("bed-comparison.jpg").exists():
        items.append("bed-comparison.jpg")
if vehicle["id"] == "rivera_adt":
    import shutil
    from pxr import Sdf, UsdUtils

    # Keep the archived stage usable on a machine without the source FBX.
    stage_layer = Sdf.Layer.FindOrOpen(str(root / "site.usdc"))
    def local_texture(path):
        source = Path(path)
        if not source.is_absolute():
            return path
        dest = Path("textures") / source.name
        dest.parent.mkdir(exist_ok=True)
        shutil.copy2(source, dest)
        return dest.as_posix()

    UsdUtils.ModifyAssetPaths(stage_layer, local_texture)
    stage_layer.Save()
    evidence = json.loads(Path("node-evidence.json").read_text())
    assert evidence["entry"] == "AiAgent.Run"
    result = json.loads(Path("result.json").read_text())
    rivera = vehicle["backends"]["isaac"].get("equipment") == "rivera_pair"
    result.update(controller="Native Rhizome AiAgent.Run, Sonnet, planner + haul-spot",
                  visual_assets=["Phil Rivera Articulated Dump Truck", "Phil Rivera Excavator" if rivera else "VMC CET200"],
                  terrain="Inicio excavator bench with graded apron",
                  asset_kinematics="Newton haul and bucket collision proxies with commanded visual links")
    Path("result.json").write_text(json.dumps(result,indent=2))
    items.extend(["node-evidence.json","transcript.json","usage.json"])
    Path("credits.txt").write_text(
        "Rendered truck: Phil Rivera, Articulated Dump Truck, purchased ArtStation asset.\n"
        + ("Rendered excavator: Phil Rivera Excavator, purchased ArtStation asset.\n" if rivera else "Rendered excavator: VMC Motion CET200, Apache-2.0. See CET200-NOTICE and CET200-LICENSE.\n") +
        "Terrain: Inicio construction site, with the excavator bench regraded.\n"
        "Legacy soil-contact geometry and haul trajectory infrastructure credits follow.\n" +
        Path("credits.txt").read_text())
    cet = root.parent / "equipment-candidates/cet200"
    for name in (() if rivera else ("LICENSE","NOTICE")):
        target = "CET200-" + name
        shutil.copy2(cet / name,target)
        items.append(target)
if Path("haul.mp4").exists():
    items.append("haul.mp4")
if Path("textures").exists():
    items.append("textures")
if Path("load-and-tip.mp4").exists():
    items.append("load-and-tip.mp4")
# Older hardware asset credits also described a separate replay.
credits = Path("credits.txt")
credits.write_text(credits.read_text().replace(
    " Playback transfers the original rock-haul-firm trace and particle trajectory.", ""
))
with tarfile.open("sensor-archive.partial", "w:gz", compresslevel=1) as t:
    for n in items:
        t.add(n, arcname="agent-trace.jsonl" if n == "agent-calls.jsonl" else n)
    for f in sorted(root.glob("camera-*.jpg")):
        t.add(f, arcname="agent-observations/" + f.name)
Path("sensor-archive.partial").replace("sensor-archive.tar.gz")
