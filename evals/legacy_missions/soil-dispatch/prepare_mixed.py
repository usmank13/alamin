"""Build an isolated mixed-material scene from the articulated rock truck."""

import json
import sys
import shutil
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation

source, dest = map(Path, sys.argv[1:])
dest.mkdir(parents=True, exist_ok=False)
scene = dest / "scene"
shutil.copytree(source / "scene", scene)
base = Path(__file__).resolve().parent
for name in (
    "excavator.json",
    "source",
    "inicio",
    "credits.txt",
):
    (dest / name).symlink_to((base / name).resolve())
# Lower the cutting pass through the settled granular pile and slow the loaded lift.
trace = json.loads((base / "scripted-trace.json").read_text())
for sample in trace:
    t = sample["time_s"]
    if t in (3.3, 5.4, 7.4):
        sample["pin_world_z_m"] -= 0.28
    sample["time_s"] = {9.8: 11.3, 14: 15.0, 15.2: 16.0}.get(t, t)
(dest / "scripted-trace.json").write_text(json.dumps(trace, indent=2))
tree = ET.parse(scene / "dispatch.xml")
world = tree.find("worldbody")
rng = np.random.default_rng(782)
pos, mass, mound = [], [], []
for body in list(world.findall("body")):
    if not body.get("name", "").startswith("parcel"):
        continue
    if rng.random() < 0.20:
        # Use rock density rather than the prior deliberately overweight parcels.
        collision = body.findall("geom")[1]
        collision.set(
            "mass",
            str(2600 * 8 * np.prod(np.fromstring(collision.get("size"), sep=" "))),
        )
        body.set("sleep", "never")
        continue
    center = np.fromstring(body.get("pos"), sep=" ")
    half = np.fromstring(body.findall("geom")[1].get("size"), sep=" ")
    rotation = Rotation.from_quat(np.roll(np.fromstring(body.get("quat"), sep=" "), -1))
    dims = np.maximum(1, np.ceil(2 * half / 0.125).astype(int))
    spacing = 2 * half / dims
    grid = np.indices(dims).reshape(3, -1).T
    pts = (
        rotation.apply(
            (grid + 0.5 + rng.uniform(-0.07, 0.07, grid.shape)) * spacing - half
        )
        + center
    )
    for point in pts:
        pos.append(point)
        mass.append(1650 * np.prod(spacing))
        mound.append(body.find("geom").get("mesh").startswith("mound"))
    world.remove(body)
# Visual-only tracers share the solved particle positions in every camera modality.
for i, (point, kg) in enumerate(zip(pos, mass)):
    tint = rng.uniform(0.89, 1.11)
    ET.SubElement(
        world,
        "geom",
        name=f"soil_mpm_{i}",
        type="sphere",
        size=str(0.65 * (kg / 1650) ** (1 / 3)),
        pos=" ".join(map(str, point)),
        rgba=" ".join(map(str, [0.37 * tint, 0.255 * tint, 0.16 * tint, 1])),
        contype="0",
        conaffinity="0",
        mass="0",
    )
tree.write(scene / "dispatch.xml")
np.savez(scene / "mixed-seeds.npz", pos=pos, mass=mass, mound=mound)
print(len(pos), "material points;", sum(mass), "kg of soil")
