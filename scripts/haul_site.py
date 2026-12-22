"""Build the trench-side delivery work zone directly from Inicio's metric construction scene."""

import json, math, sys, subprocess
from pathlib import Path
from xml.etree import ElementTree as E
import numpy as np
from PIL import Image


def vec(a):
    return " ".join(f"{v:.7g}" for v in a)


def save(path, v):
    path.write_text(json.dumps(v, indent=2) + "\n")


def axes(direction, down):
    v = np.array(
        [
            math.cos(down) * math.cos(direction),
            math.cos(down) * math.sin(direction),
            -math.sin(down),
        ]
    )
    right = np.array([math.sin(direction), -math.cos(direction), 0])
    return vec([*right, *np.cross(right, v)])


def build(root, inicio):
    sys.path.insert(0, str(inicio / "src/site"))
    import site_layout as layout, site_assets as assets

    root.mkdir(parents=True, exist_ok=False)
    site = layout.Site(7)
    road = site.paths["R"]
    X, Y, yaw = road.at(160)
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s], [s, c]])

    def local(x, y):
        return (np.array([x, y]) - [X, Y]) @ R

    def point(st, lat):
        return local(*road.at(st, lat)[:2])

    def height(x, y):
        return site._h(site.H, X + c * x - s * y, Y + s * x + c * y)

    # Preserve measured Inicio heights and terrain classes in a rotated 80 x 56 m crop.
    x, y = np.meshgrid(np.linspace(-40, 40, 401), np.linspace(-28, 28, 281))
    Z = height(x, y)
    ix = np.rint((X + c * x - s * y + 100) * 10).astype(int)
    iy = np.rint((Y + s * x + c * y + 100) * 10).astype(int)
    cls = site.cls[iy, ix]
    np.savez_compressed(root / "terrain.npz", z=Z, cls=cls)
    palette = np.array(
        [
            [160, 134, 105],
            [152, 124, 92],
            [138, 116, 87],
            [105, 88, 66],
            [79, 97, 104],
            [164, 138, 100],
            [168, 142, 102],
            [110, 88, 68],
            [144, 115, 88],
            [89, 103, 68],
        ]
    )
    noise = np.random.default_rng(7).normal(0, 5, cls.shape)
    colour = np.clip(palette[cls] + noise[:, :, None], 0, 255).astype("uint8")
    Image.fromarray(colour[::-1]).save(root / "ground.png")
    scene = E.Element("mujoco", model="Inicio trench backfill haul")
    E.SubElement(scene, "compiler", angle="radian")
    E.SubElement(
        scene,
        "option",
        timestep=".008",
        gravity="0 0 -9.81",
        integrator="implicitfast",
        iterations="40",
    )
    vis = E.SubElement(scene, "visual")
    E.SubElement(vis, "global", offwidth="960", offheight="540")
    E.SubElement(vis, "headlight", ambient=".45 .45 .45", diffuse=".45 .45 .45")
    asset = E.SubElement(scene, "asset")
    E.SubElement(
        asset,
        "texture",
        name="sky",
        type="skybox",
        builtin="gradient",
        rgb1=".34 .53 .72",
        rgb2=".82 .85 .80",
        width="256",
        height="1536",
    )
    E.SubElement(asset, "texture", name="dirt", type="2d", file="ground.png")
    E.SubElement(asset, "material", name="earth", texture="dirt", texuniform="false")
    # MuJoCo elevation rows specified bottom to top in the XML.
    E.SubElement(
        asset,
        "hfield",
        name="site",
        nrow=str(Z.shape[0]),
        ncol=str(Z.shape[1]),
        size=vec([40, 28, np.ptp(Z), 1]),
        elevation=vec(((Z[::-1] - Z.min()) / np.ptp(Z)).ravel()),
    )
    world = E.SubElement(scene, "worldbody")
    E.SubElement(
        world,
        "light",
        pos="-12 -8 25",
        dir=".3 .2 -1",
        directional="true",
        castshadow="true",
    )
    E.SubElement(
        world,
        "geom",
        name="terrain",
        type="hfield",
        hfield="site",
        pos=vec([0, 0, Z.min()]),
        material="earth",
        friction=".95 .04 .01",
    )

    def box(body, name, pos, size, rgba, physical=False, **kwargs):
        return E.SubElement(
            body,
            "geom",
            name=name,
            type="box",
            pos=vec(pos),
            size=vec(size),
            rgba=rgba,
            contype="1" if physical else "0",
            conaffinity="1" if physical else "0",
            **kwargs,
        )

    def mesh(name, kind, pose, rgba, t=0):
        o = {"seed": 7}
        parts = assets.build(kind, o)
        mat = assets.part_matrices(kind, {"t": t, "dist": 0}, o)
        parent = E.SubElement(
            world,
            "body",
            name=name,
            pos=vec([*pose[:2], height(*pose[:2])]),
            euler=vec([0, 0, pose[2]]),
        )
        turret = (
            E.SubElement(parent, "body", name="loader_swing", euler="0 0 1.40")
            if kind == "excavator"
            else None
        )
        for part, (v, faces) in parts.items():
            M = mat.get(part, np.eye(4))
            v = v @ M[:3, :3].T + M[:3, 3]
            key = name + "_" + part
            triangles = [
                (f[0], f[k], f[k + 1]) for f in faces for k in range(1, len(f) - 1)
            ]
            E.SubElement(
                asset,
                "mesh",
                name=key,
                vertex=vec(v.ravel()),
                face=" ".join(str(n) for f in triangles for n in f),
            )
            E.SubElement(
                turret if turret is not None and part != "base" else parent,
                "geom",
                name=key,
                type="mesh",
                mesh=key,
                rgba=rgba,
                contype="0",
                conaffinity="0",
            )

    fixtures = []
    load = point(140, 0)
    a = road.at(140)[2] - yaw
    # Pose the excavator so its raised bucket is above the pickup bed.
    bucket = assets.part_matrices("excavator", {"t": 4.5, "dist": 0}, {})["bucket"][
        :3, 3
    ]
    target = load + np.array([-1.5 * math.cos(a), -1.5 * math.sin(a)])
    ex = target - bucket[:2]
    mesh("loading_excavator", "excavator", (*ex, 0), ".91 .57 .10 1", 4.5)
    fixtures.append(["excavator", *ex, 2.0])
    for o in site.objects:
        if (
            o["path"] != "R"
            or not (127 <= o["s"] <= 182)
            or o["kind"]
            not in ("cone", "barrier", "fence", "pipes", "pallets", "rebar")
        ):
            continue
        if o["kind"] == "cone" and o["s"] >= 161:
            continue
        st = site.object_state(o, 0)
        p = local(st["x"], st["y"])
        if np.linalg.norm(p - ex) < 4:
            continue
        mesh(
            o["name"],
            o["kind"],
            (*p, st["yaw"] - yaw),
            {
                "cone": ".96 .29 .04 1",
                "barrier": ".68 .67 .62 1",
                "pipes": ".32 .36 .38 1",
            }.get(o["kind"], ".45 .41 .34 1"),
        )
        fixtures.append(
            [
                o["kind"],
                *p,
                {"cone": 0.2, "barrier": 1.0, "fence": 1.2}.get(o["kind"], 1.0),
            ]
        )
    pad = np.array([9.0, -4.6])
    half = np.array([3.6, 2.55])
    for i, (dx, dy) in enumerate([(-1, -1), (-1, 1), (1, -1), (1, 1)]):
        q = pad + half * [dx, dy]
        # Flat survey paint leaves the receiving area open to wheels.
        box(
            world,
            "padmark" + str(i),
            [*q, height(*q) + 0.045],
            [0.46, 0.13, 0.025],
            ".22 .80 .91 1",
        )
    truck = E.SubElement(world, "body", name="truck", mocap="true", pos="0 0 2")
    gold = ".93 .61 .11 1"
    dark = ".14 .17 .18 1"
    steel = ".42 .43 .40 1"
    box(truck, "chassis", [-0.1, 0, 1.17], [4.4, 1.1, 0.30], dark)
    box(truck, "cab", [3.28, 0, 2.43], [0.9, 1.29, 0.91], gold)
    box(truck, "glass", [3.29, 0, 2.88], [0.84, 1.302, 0.39], ".15 .29 .33 1")
    box(truck, "windscreen", [4.181, 0, 2.88], [0.013, 1.22, 0.39], ".15 .29 .33 1")
    box(truck, "hood", [4.51, 0, 1.85], [0.37, 1.15, 0.46], gold)
    box(truck, "canopy", [3.2, 0, 3.5], [1.12, 1.55, 0.10], gold)
    for j, ax in enumerate((3.0, -1.4, -3.1)):
        for sign in (-1, 1):
            wheel = E.SubElement(
                truck, "body", name=f"wheel{j}_{sign}", pos=vec([ax, 1.45 * sign, 0.85])
            )
            E.SubElement(
                wheel,
                "geom",
                type="cylinder",
                size=".85 .35",
                euler="1.570796 0 0",
                rgba=".115 .115 .11 1",
                contype="0",
                conaffinity="0",
            )
            E.SubElement(
                wheel,
                "geom",
                type="cylinder",
                pos=vec([0, sign * 0.356, 0]),
                size=".44 .017",
                euler="1.570796 0 0",
                rgba=gold,
                contype="0",
                conaffinity="0",
            )
    for name, pos, yaw_deg, pitch, fov in [
        ("front", (4.25, 0, 3.58), 0, 12, 78),
        ("rear", (-4.82, 0, 1.62), 180, 16, 85),
        ("left", (2.8, 1.56, 3.45), 112, 28, 88),
        ("right", (2.8, -1.56, 3.45), -112, 28, 88),
        ("bed", (2.32, 0, 3.95), 180, 30, 80),
    ]:
        E.SubElement(
            truck,
            "camera",
            name=name,
            pos=vec(pos),
            xyaxes=axes(math.radians(yaw_deg), math.radians(pitch)),
            fovy=str(fov),
        )
    bed = E.SubElement(truck, "body", name="bed_body", pos="-4.62 0 1.7")
    E.SubElement(
        bed, "joint", name="hoist", axis="0 -1 0", range="0 1.04", damping="1e4"
    )
    box(
        bed,
        "bed_floor",
        [3.36, 0, 0],
        [3.38, 1.78, 0.12],
        steel,
        True,
        mass="1700",
        friction=".65 .02 .008",
    )
    for sign in (-1, 1):
        box(
            bed,
            "bed_side" + str(sign),
            [3.36, sign * 1.73, 0.68],
            [3.38, 0.075, 0.7],
            gold,
            True,
            mass="300",
        )
    box(bed, "headboard", [6.65, 0, 0.70], [0.09, 1.70, 0.7], gold, True, mass="190")
    tail = E.SubElement(bed, "body", name="tailgate", pos="0 0 1.34")
    E.SubElement(
        tail, "joint", name="gate", axis="0 1 0", range="0 2.60", damping="140"
    )
    box(tail, "gate_door", [0, 0, -0.61], [0.065, 1.65, 0.64], gold, True, mass="98")
    acts = E.SubElement(scene, "actuator")
    for n, kp, kv in [("hoist", "4e6", "3e5"), ("gate", "4e4", "3e3")]:
        E.SubElement(acts, "position", name=n, joint=n, kp=kp, kv=kv)
    cont = E.SubElement(scene, "contact")
    E.SubElement(cont, "exclude", body1="bed_body", body2="tailgate")
    for i in range(36):
        b = E.SubElement(
            world, "body", name=f"parcel{i}", pos=vec([80 + i, 0, 15]), gravcomp="1"
        )
        E.SubElement(b, "freejoint")
        E.SubElement(
            b,
            "geom",
            name=f"soil{i}",
            type="ellipsoid",
            size=vec([0.27 + (0.015 * (i % 3)), 0.235, 0.18]),
            mass="25",
            rgba=vec([0.36 + 0.025 * (i % 4), 0.255 + 0.013 * (i % 5), 0.15, 1]),
            friction=".78 .09 .035",
            condim="6",
        )
    (root / "truck.xml").write_text(E.tostring(scene, encoding="unicode"))
    dispatch = dict(
        spawn=[*point(131, 0), road.at(131)[2] - yaw],
        load=load.tolist(),
        road_mid=point(153, 0).tolist(),
        pad=pad.tolist(),
        pad_half=half.tolist(),
        park=point(184, -1).tolist(),
        bucket=[*target, float(height(*ex) + bucket[2] + 0.3)],
        fixtures=fixtures,
    )
    save(root / "field.json", dispatch)
    save(
        root / "provenance.json",
        dict(
            inicio=str(inicio),
            revision=subprocess.check_output(
                ["git", "-C", str(inicio), "rev-parse", "HEAD"], text=True
            ).strip(),
            seed=7,
            road_station_origin=160,
            world_origin=[X, Y],
            world_yaw=yaw,
            terrain="Rotated 0.2 m sample of native 0.1 m ground heights, road, trench, spoil bank, pit and classes.",
            assets="Inicio excavator, cones, barriers and material stacks. Local articulated truck uses Inicio proxy dimensions.",
        ),
    )


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]).resolve())
