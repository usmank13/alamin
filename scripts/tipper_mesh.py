"""Convert ElectroNick's CC-BY Objaverse tipper to aligned material-grouped OBJ files using Blender."""

import json
import bpy
import numpy as np
import sys
from pathlib import Path

path, out = map(Path, sys.argv[sys.argv.index("--") + 1 :])
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(path.resolve()))
out.mkdir(parents=True, exist_ok=True)
objects = [o for o in bpy.context.scene.objects if o.type == "MESH"]


def xyz(o):
    co = np.array([list(v.co) for v in o.data.vertices])
    transform = np.array(o.matrix_world)
    world = co @ transform[:3, :3].T + transform[:3, 3]
    return world[:, [1, 0, 2]] * [-1, 1, 1]


all_v = np.vstack([xyz(o) for o in objects])
lo, hi = all_v.min(0), all_v.max(0)
entries = []
for o in objects:
    v = (xyz(o) - lo) / (hi - lo) * [9.6, 3.6, 3.6] - [4.8, 1.8, 0]
    f = np.array([tuple(p.vertices) for p in o.data.polygons])
    _, ix = np.unique(v.round(4), axis=0, return_inverse=True)
    parent = list(range(len(ix)))

    def root(a):
        while a != parent[a]:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b, c in ix[f]:
        parent[root(a)] = root(b)
        parent[root(b)] = root(c)
    labels = np.array([root(i) for i in ix[f[:, 0]]])

    material = o.data.materials[0]
    bsdf = next(n for n in material.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    inputs = bsdf.inputs["Base Color"].links
    img = (
        inputs[0].from_node.image
        if inputs and inputs[0].from_node.type == "TEX_IMAGE"
        else None
    )
    if img:
        data = img.packed_file.data
        tex = img.name + (".png" if data[:4] == b"\x89PNG" else ".jpg")
        (out / tex).write_bytes(data)
    else:
        tex = None
    groups = {}
    for k in np.unique(labels):
        ids = np.where(labels == k)[0]
        sub = v[f[ids]].reshape(-1, 3)
        part = "chassis"
        if "_A_01_" in o.name:
            part = (
                "tailgate"
                if sub[:, 0].max() < -4.3 and sub[:, 2].min() > 1.60
                else "bed_body"
            )
        groups.setdefault(part, []).extend(ids)
    uv = o.data.uv_layers.active.data
    for part, ids in groups.items():
        key = part + "_" + str(objects.index(o))
        with (out / (key + ".obj")).open("w") as fp:
            for x, y, z in v:
                fp.write(f"v {x:.6f} {y:.6f} {z:.6f}\n")
            for row in uv:
                fp.write("vt %.7f %.7f\n" % tuple(row.uv))
            for i in ids:
                poly = o.data.polygons[i]
                fp.write(
                    "f "
                    + " ".join(
                        f"{a+1}/{b+1}" for a, b in zip(poly.vertices, poly.loop_indices)
                    )
                    + "\n"
                )
        entries.append(dict(name=key, body=part, texture=tex))
(out / "parts.json").write_text(json.dumps(entries, indent=2))
