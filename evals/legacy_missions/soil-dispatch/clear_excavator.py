"""Build a dispatch site with a level excavator bench in the loading berm."""

import argparse
import shutil
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import trimesh


def build(source, output):
    source = source.resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        kit = Path(tmp) / "kit"
        scene = kit / "scene"
        shutil.copytree(source / "scene", scene)
        for name in ("inicio", "source", "excavator.json", "scripted-trace.json"):
            (kit / name).symlink_to((source / name).resolve(strict=True))
        tree = ET.parse(scene / "dispatch.xml")
        body = tree.find(".//body[@name='loading_excavator_base']")
        geom = body.find("geom")
        mesh = tree.find(f".//mesh[@name='{geom.attrib['mesh']}']")
        lower, upper = trimesh.load(scene / mesh.attrib["file"]).bounds
        pos = np.fromstring(body.attrib["pos"], sep=" ")
        rot = Rotation.from_quat(
            np.roll(np.fromstring(body.attrib["quat"], sep=" "), -1)
        )
        h = tree.find(".//hfield[@name='site']")
        half_x, half_y, *_ = map(float, h.attrib["size"].split())
        with np.load(scene / "terrain.npz") as data:
            terrain = dict(data)
        old = terrain["z"]
        x, y = np.meshgrid(
            np.linspace(-half_x, half_x, old.shape[1]),
            np.linspace(-half_y, half_y, old.shape[0]),
        )
        local = rot.inv().apply(
            np.column_stack((x.ravel() - pos[0], y.ravel() - pos[1], np.zeros(x.size)))
        )[:, :2]
        distance = np.linalg.norm(
            np.maximum(0.0, np.maximum(lower[:2] - local, local - upper[:2])), axis=1
        ).reshape(x.shape)
        grade = pos[2] + lower[2]
        # Level both tracks and a 0.8 m apron. Grade the remaining bank at 2H:1V.
        apron = 0.8
        beyond = np.maximum(0.0, distance - apron)
        level = np.minimum(old, grade + beyond / 2)
        # Feather the small amount of fill where the original surface was lower.
        fill = np.maximum(grade - old, 0.0) * np.clip(1.0 - beyond / apron, 0.0, 1.0)
        terrain["z"] = (level + fill).astype(old.dtype)
        np.savez(scene / "terrain.npz", **terrain)
        for path in scene.glob("*.xml"):
            tree = ET.parse(path)
            hf = tree.find(".//hfield[@name='site']")
            if hf is None:
                continue
            origin_z = float(
                tree.find(".//geom[@hfield='site']").attrib["pos"].split()[2]
            )
            z_scale = float(hf.attrib["size"].split()[2])
            authored = np.fromstring(hf.attrib["elevation"], sep=" ").reshape(
                old.shape
            )[::-1]
            if not np.allclose(authored * z_scale + origin_z, old, atol=2e-6):
                raise ValueError(f"Unexpected heightfield in {path}")
            hf.set(
                "elevation",
                " ".join(
                    "%.8g" % v
                    for v in ((terrain["z"][::-1] - origin_z) / z_scale).ravel()
                ),
            )
            tree.write(path)
        kit.rename(output)
    on_tracks = distance == 0
    print(
        f"Under tracks: original high point {old[on_tracks].max()-grade:.3f} m above sole; corrected high point {terrain['z'][on_tracks].max()-grade:.4f} m above sole."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.source, args.output)
