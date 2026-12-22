"""Create a dispatch scene variant by extending only the north paint boundary."""
import argparse
import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import numpy as np
from scipy.ndimage import map_coordinates

def extend(source, output, meters):
    if meters <= 0:
        raise ValueError("North extension must be positive")
    output.mkdir()
    for name in ("inicio", "source", "excavator.json", "scripted-trace.json"):
        (output / name).symlink_to((source / name).resolve())
    scene = output / "scene"
    shutil.copytree(source / "scene", scene)
    field_path = scene / "field.json"
    field = json.loads(field_path.read_text())
    center, half = field["pad"][1], field["pad_half"][1]
    south = center - half
    z = np.load(scene / "terrain.npz")["z"]
    def elevation(points):
        return map_coordinates(z, [(points[:,1]+28)/.2, (points[:,0]+40)/.2], order=1)
    path = scene / "dispatch.xml"
    tree = ET.parse(path)
    paint = [m for m in tree.findall("asset/mesh") if m.get("name","").startswith("padmark_")]
    if len(paint) != 6:
        raise ValueError("Expected four paint edges and two center lines")
    for mesh in paint:
        vertices = np.fromstring(mesh.get("vertex"), sep=" ").reshape(-1,3)
        original = elevation(vertices)
        name = mesh.get("name")
        if name.endswith("edge2"):
            vertices[:,1] += meters
        elif name.endswith(("edge1","edge3")):
            vertices[:,1] += meters*(vertices[:,1]-south)/(2*half)
        elif "center" in name:
            vertices[:,1] += meters/2
        vertices[:,2] += elevation(vertices) - original
        mesh.set("vertex", " ".join(f"{v:.8g}" for v in vertices.ravel()))
    tree.write(path)
    field["pad"][1] += meters/2
    field["pad_half"][1] += meters/2
    field_path.write_text(json.dumps(field, indent=2))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("meters", type=float)
    args = parser.parse_args()
    extend(args.source, args.output, args.meters)
