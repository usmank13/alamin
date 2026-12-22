"""Convert the CC0 row-crop tractor GLB and retain the calibrated eight-arm implement."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import zipfile
from xml.etree import ElementTree as E

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation
from boom_tractor import msh
from scene_pipeline.agriculture import vector

PARTS = {"FL": "front_left", "FR": "front_right", "RL": "rear_left", "RR": "rear_right"}
ASSET_URL = "https://mistystormrain.itch.io/row-crop-tractor"


def geometry(path):
    raw = path.read_bytes()
    length = struct.unpack_from("<I", raw, 12)[0]
    doc = json.loads(raw[20 : 20 + length])
    binary = raw[28 + length :]

    def array(i):
        a = doc["accessors"][i]
        v = doc["bufferViews"][a["bufferView"]]
        dt = np.dtype(
            {5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}[a["componentType"]]
        )
        cols = {"SCALAR": 1, "VEC3": 3}[a["type"]]
        return np.ndarray(
            (a["count"], cols),
            dt,
            buffer=binary,
            offset=v.get("byteOffset", 0) + a.get("byteOffset", 0),
            strides=(v.get("byteStride", dt.itemsize * cols), dt.itemsize),
        )

    def walk(idx, parent):
        n = doc["nodes"][idx]
        t = np.eye(4)
        t[:3, 3] = n.get("translation", [0, 0, 0])
        t[:3, :3] = Rotation.from_quat(
            n.get("rotation", [0, 0, 0, 1])
        ).as_matrix() @ np.diag(n.get("scale", [1, 1, 1]))
        t = parent @ t
        if "mesh" in n:
            for p in doc["meshes"][n["mesh"]]["primitives"]:
                xyz = array(p["attributes"]["POSITION"]) @ t[:3, :3].T + t[:3, 3]
                yield n["name"], xyz[:, [2, 0, 1]], array(p["indices"]), doc[
                    "materials"
                ][p["material"]]["pbrMetallicRoughness"].get("baseColorFactor", [1] * 4)
        for child in n.get("children", []):
            yield from walk(child, t)

    return [item for n in doc["scenes"][0]["nodes"] for item in walk(n, np.eye(4))]


def build(base, glb, out):
    profile = json.loads((base / "robot_profile.json").read_text())
    with zipfile.ZipFile(base / "robot.mjz") as z:
        xml = E.fromstring(z.read(next(n for n in z.namelist() if n.endswith(".xml"))))
        files = {
            n: z.read(n)
            for n in z.namelist()
            if n.endswith(".msh") and not n.startswith("jd_")
        }
    asset = xml.find("asset")
    ch = xml.find("./worldbody/body")
    act = xml.find("actuator")
    xml.set("model", "wheeled_row_crop_toolbar")
    for parent in (asset, ch):
        for e in list(parent):
            if e.get("name", "").startswith("jd_"):
                parent.remove(e)
    ch.find("inertial").attrib.update(
        pos="-0.8 0 .14", mass="5350", diaginertia="3000 7200 7600"
    )
    ch.find("geom[@name='tractor_hull']").attrib.update(
        size="1.75 .39 .28", pos="-.65 0 -.05"
    )
    parts = geometry(glb)
    pivot = {}
    bodies = {}
    widths = {}
    radii = {}
    xshift = -0.655829
    for code, name in PARTS.items():
        vv = np.concatenate(
            [v for n, v, _, _ in parts if n == f"Wheel_{code}__tire_rubber"]
        )
        middle = (vv.max(0) + vv.min(0)) / 2
        pivot[code] = middle
        width = 0.38 if code[0] == "F" else 0.42
        radius = float(np.ptp(vv[:, 2]) / 2)
        widths[code] = width / np.ptp(vv[:, 1])
        radii[code] = radius
        center = [
            middle[0] + xshift,
            (1 if code[1] == "L" else -1) * 1.143,
            radius - 1.0,
        ]
        w = next(w for w in profile["wheels"] if w["id"] == name)
        w.update(center_m=center, half_width_m=width / 2, radius_m=radius)
        body = ch.find(f"body[@name='{name}']")
        for child in list(body.findall("body")):
            body.remove(child)
        body.set("pos", vector(center))
        bodies[code] = body
        body.find("geom").attrib.update(
            size=vector([radius, width / 2]),
            mass="130",
            contype="0",
            conaffinity="1",
            friction=".9 .004 .0001",
        )
        act.find(f"*[@name='{name}']").attrib.update(
            gainprm="6000", biasprm="0 0 -6000", forcerange="-3600 3600"
        )
        if code[0] == "F":
            joint = name + "_steer"
            knuckle = E.SubElement(ch, "body", name=joint, pos=vector(center))
            E.SubElement(
                knuckle, "inertial", pos="0 0 0", mass="15", diaginertia=".2 .2 .2"
            )
            E.SubElement(
                knuckle,
                "joint",
                name=joint,
                type="hinge",
                axis="0 0 1",
                range="-.56 .56",
                damping="700",
            )
            ch.remove(body)
            knuckle.append(body)
            body.set("pos", "0 0 0")
            E.SubElement(
                act,
                "position",
                name=joint,
                joint=joint,
                kp="18000",
                forcerange="-6000 6000",
                ctrlrange="-.56 .56",
            )
        # Extend the existing axle to each widened wheel hub.
        E.SubElement(
            ch,
            "geom",
            type="capsule",
            fromto=vector([center[0], 0, center[2], *center]),
            size=".055",
            rgba=".18 .18 .18 1",
            mass="0",
            contype="0",
            conaffinity="0",
        )
    for idx, (n, v, f, color) in enumerate(parts):
        name = f"rowcrop_{idx}"
        if n.startswith("Wheel_"):
            code = n.split("_")[1]
            verts = v - pivot[code]
            verts[:, 1] *= widths[code]
            parent = bodies[code]
        else:
            verts = v + [xshift, 0, -1]
            parent = ch
        files[name + ".msh"] = msh(verts, f)
        E.SubElement(
            asset,
            "mesh",
            name=name,
            file=name + ".msh",
            inertia="shell",
            maxhullvert="32",
        )
        E.SubElement(
            parent,
            "geom",
            name=name,
            mesh=name,
            type="mesh",
            rgba=vector(color),
            group="2",
            mass="0",
            contype="0",
            conaffinity="0",
        )
    for sign in (-1, 1):
        E.SubElement(
            ch,
            "geom",
            type="capsule",
            size=".05",
            fromto=vector([-2.40, sign * 0.31, -0.24, -3.56, sign * 0.18, 0.14]),
            rgba=".37 .37 .34 1",
            group="1",
        )
        E.SubElement(
            ch,
            "geom",
            type="capsule",
            size=".055",
            fromto=vector([-2.37, sign * 0.42, -0.31, -3.38, sign * 0.46, -0.21]),
            rgba=".37 .37 .34 1",
            group="1",
        )
    spec = mj.MjSpec.from_string(E.tostring(xml, encoding="unicode"), assets=files)
    spec.compile()
    out.mkdir(parents=True, exist_ok=False)
    spec.to_zip(str(out / "robot.mjz"))
    old = profile["provenance"]
    profile.update(
        robot_type="wheeled_row_crop_8_RAPTOR",
        drive_model="ackermann",
        wheelbase_m=float(pivot["FL"][0] - pivot["RL"][0]),
        steering_limit_rad=0.55,
        chassis_mass_kg=5350.0,
        wheel_mass_kg=130.0,
        friction=[0.9, 0.004, 0.0001],
        max_wheel_torque_nm=3600.0,
        velocity_gain=6000.0,
        chassis_inertial_position_m=[-0.8, 0, 0.14],
        chassis_diaginertia_kg_m2=[3000, 7200, 7600],
        footprint_xy_m=[[-5.26, -3.085], [2.5, 3.085]],
        limitations=[
            "Estimated chassis mass, inertia, tire contact and linkage geometry; rigid soil and implement. Tire widths reference a 6120M configuration. The GLB is an unbranded tractor."
        ],
        provenance=dict(
            visual=ASSET_URL,
            license="CC0",
            glb_sha256=hashlib.sha256(glb.read_bytes()).hexdigest(),
            tire_source="https://edge.machinefinderpro.deere.com/ww/en-US/machines/2024-john-deere-6120m-tractor-11482503",
            payload=old["payload"],
            payload_source_files_sha256=old["payload_source_files_sha256"],
            working_swath_m=6.096,
        ),
    )
    (out / "robot_profile.json").write_text(json.dumps(profile, indent=2) + "\n")
    (out / "tractor_LICENSE.txt").write_text(
        f"Row-Crop Tractor by MistyStormRain, CC0. {ASSET_URL}\nModified tire widths, wheel centres and added simulated front steering and rear toolbar.\n"
    )
    print([(w["id"], w["center_m"], w["radius_m"]) for w in profile["wheels"]])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "glb", "output"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    build(args.base, args.glb, args.output)
