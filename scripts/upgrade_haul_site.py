"""Upgrade a generated Inicio haul scene with a textured tipper and crushed aggregate."""

import argparse
import json
import shutil
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np
from scipy.spatial import ConvexHull


def vec(values):
    return " ".join(f"{v:.6g}" for v in values)


def upgrade(source, parts, out):
    shutil.copytree(source, out)
    shutil.copytree(parts, out / "tipper")
    tree = ET.parse(out / "truck.xml")
    asset, world = tree.find("asset"), tree.find("worldbody")
    truck = world.find("body[@name='truck']")
    for geom in truck.iter("geom"):
        geom.set("group", "3")
        geom.set("rgba", "0 0 0 0")
    textures = set()
    for item in json.loads((parts / "parts.json").read_text()):
        name, tex = item["name"], item["texture"]
        if tex and tex not in textures:
            ET.SubElement(asset, "texture", name=tex, type="2d", file="tipper/" + tex)
            ET.SubElement(
                asset,
                "material",
                name=tex,
                texture=tex,
                specular=".12",
                shininess=".14",
            )
            textures.add(tex)
        ET.SubElement(
            asset, "mesh", name=name, file="tipper/" + name + ".obj", inertia="shell"
        )
        body = {
            "chassis": truck,
            "bed_body": truck.find("body[@name='bed_body']"),
            "tailgate": truck.find(".//body[@name='tailgate']"),
        }[item["body"]]
        offset = {
            "chassis": [0, 0, 0],
            "bed_body": [4.42, 0, -1.70],
            "tailgate": [4.42, 0, -3.04],
        }[item["body"]]
        geom = ET.SubElement(
            body,
            "geom",
            name="skin_" + name,
            type="mesh",
            mesh=name,
            pos=vec(offset),
            contype="0",
            conaffinity="0",
            mass="0",
        )
        if tex:
            geom.set("material", tex)
        else:
            geom.set("rgba", ".38 .48 .50 .35")
    field = json.loads((out / "field.json").read_text())
    z = np.load(out / "terrain.npz")["z"]

    def elevation(x, y):
        col, row = (np.array([x, y]) + [40, 28]) / 0.2
        ix, iy = int(col), int(row)
        u, v = col - ix, row - iy
        return (1 - v) * ((1 - u) * z[iy, ix] + u * z[iy, ix + 1]) + v * (
            (1 - u) * z[iy + 1, ix] + u * z[iy + 1, ix + 1]
        )

    for g in list(world.findall("geom")):
        if g.get("name", "").startswith("padmark"):
            world.remove(g)

    def stripe(key, p, q, width, color):
        a, b = np.array(p), np.array(q)
        direction = b - a
        normal = (
            np.array([-direction[1], direction[0]])
            / np.linalg.norm(direction)
            * width
            / 2
        )
        v = []
        for c in np.linspace(a, b, 1 + int(np.ceil(np.linalg.norm(direction) / 0.18))):
            for x, y in [c - normal, c + normal]:
                v.append((x, y, elevation(x, y) + 0.018))
        faces = [
            face
            for i in range(0, len(v) - 2, 2)
            for face in [(i, i + 2, i + 1), (i + 1, i + 2, i + 3)]
        ]
        ET.SubElement(
            asset,
            "mesh",
            name=key,
            vertex=vec(np.ravel(v)),
            face=" ".join(map(str, np.ravel(faces))),
            inertia="shell",
        )
        ET.SubElement(
            world,
            "geom",
            name=key,
            type="mesh",
            mesh=key,
            rgba=color,
            contype="0",
            conaffinity="0",
        )

    center = np.array(field["pad"])
    half = np.array(field["pad_half"])
    corners = center + half * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    for i, p in enumerate(corners):
        stripe("padmark_edge" + str(i), p, corners[(i + 1) % 4], 0.28, ".05 .92 .98 1")
    for n, delta in enumerate(([0.9, 0.65], [0.9, -0.65])):
        stripe(
            "padmark_center" + str(n),
            center - delta,
            center + delta,
            0.16,
            "1 .95 .38 1",
        )
    for body in list(world.findall("body")):
        if body.get("name", "").startswith("parcel"):
            world.remove(body)
    rng = np.random.default_rng(734)
    for j in range(12):
        dirs = rng.normal(size=(22, 3))
        dirs /= np.linalg.norm(dirs, axis=1)[:, None]
        vertices = (
            dirs * rng.uniform(0.85, 1.12, (22, 1)) * np.array([0.128, 0.113, 0.097])
        )
        hull = ConvexHull(vertices)
        faces = hull.simplices.copy()
        for f in faces:
            tri = vertices[f]
            if np.cross(tri[1] - tri[0], tri[2] - tri[0]) @ tri.mean(0) < 0:
                f[1], f[2] = f[2], f[1]
        ET.SubElement(
            asset,
            "mesh",
            name=f"aggregate{j}",
            vertex=vec(vertices.ravel()),
            face=" ".join(map(str, faces.ravel())),
        )
    for i in range(180):
        b = ET.SubElement(
            world,
            "body",
            name=f"parcel{i}",
            pos=vec([80 + i * 0.35, 0, 15]),
            gravcomp="1",
        )
        ET.SubElement(b, "freejoint")
        shade = rng.uniform(0.72, 1.25)
        ET.SubElement(
            b,
            "geom",
            type="mesh",
            name=f"soil{i}",
            mesh=f"aggregate{i%12}",
            mass="5",
            rgba=vec([*(np.array([0.37, 0.30, 0.225]) * shade), 1]),
            friction=".82 .04 .005",
            condim="4",
        )
    tree.write(out / "truck.xml", encoding="unicode")
    field.update(parcel_count=180, parcel_mass_kg=5, loading_interval_s=0.032)
    (out / "field.json").write_text(json.dumps(field, indent=2))
    attribution = "Dump Truck by ElectroNick, CC BY 4.0, https://sketchfab.com/3d-models/781c616da8f44982a59cb3fc3fa67f98 . Scaled, extracted materials and split articulated parts. https://creativecommons.org/licenses/by/4.0/"
    (out / "tipper" / "ATTRIBUTION.txt").write_text(attribution)
    path = out / "provenance.json"
    meta = json.loads(path.read_text())
    meta.update(
        truck=attribution,
        material="180 five-kilogram irregular convex aggregate parcels, 12 seeded shapes",
        marking="Terrain-following cyan boundary and center X",
    )
    path.write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("source", "parts", "out"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    upgrade(a.source, a.parts, a.out)
