"""Build an RCU75-sized instrumented tracked carrier and BL2-sized forestry mulcher."""

import argparse
import json
import math
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.spatial import ConvexHull

ROOT_Z = 0.48
PRODUCT = "https://www.fae-group.com/en_US/products/land-clearing/tracked-carriers/compact-remote-controlled-tracked-carriers/rcu75"
DRAWING = "https://www.fae-group.com/en/media/download/2026/04/rcu75_remote_controlled_tracked_carriers_fae_en_2026_15086.pdf"
ORANGE = ".98 .37 .024 1"
DARK = ".074 .08 .084 1"
GRAPHITE = ".16 .17 .18 1"
RUBBER = ".041 .044 .045 1"
STEEL = ".36 .38 .39 1"


def vec(values):
    return " ".join(f"{v:.8g}" for v in values)


def add(parent, tag, **kwargs):
    return ET.SubElement(
        parent, tag, {k: v if isinstance(v, str) else str(v) for k, v in kwargs.items()}
    )


def build(out):
    xml = ET.Element("mujoco", model="instrumented_forestry_masticator")
    add(xml, "compiler", angle="radian")
    add(xml, "option", timestep=".002", integrator="implicitfast")
    assets = add(xml, "asset")
    scene = add(xml, "worldbody")
    ch = add(scene, "body", name="chassis")
    add(ch, "freejoint", name="root")
    add(ch, "inertial", pos="0 0 .22", mass="3150", diaginertia="700 1960 2200")
    motors = add(xml, "actuator")

    def visual(parent, name, kind, color, **kwargs):
        return add(
            parent,
            "geom",
            name=name,
            type=kind,
            rgba=color,
            group=2,
            mass=0,
            contype=0,
            conaffinity=0,
            **kwargs,
        )

    def box(name, xyz, half, color, parent=ch, **kwargs):
        return visual(
            parent, name, "box", color, pos=vec(xyz), size=vec(half), **kwargs
        )

    def link(name, a, b, r, color, parent=ch):
        return visual(parent, name, "capsule", color, fromto=vec([*a, *b]), size=str(r))

    def axle(name, xyz, r, half, color, parent=ch):
        return visual(
            parent,
            name,
            "cylinder",
            color,
            quat=".707107 .707107 0 0",
            size=vec([r, half]),
            pos=vec(xyz),
        )

    def prism(name, outline, y, half, color, parent=ch):
        verts = np.array([[x, dy, z] for dy in [-half, half] for x, z in outline])
        hull = ConvexHull(verts)
        faces = hull.simplices.copy()
        for f, e in zip(faces, hull.equations):
            a, b, c = verts[f]
            if np.dot(np.cross(b - a, c - a), e[:3]) < 0:
                f[1], f[2] = f[2], f[1]
        add(
            assets,
            "mesh",
            name=name,
            vertex=vec(verts.ravel()),
            face=" ".join(str(k) for k in faces.ravel()),
        )
        return visual(parent, name, "mesh", color, mesh=name, pos=vec([0, y, 0]))

    # Local coordinates are metres relative to chassis origin, 0.48 m above grade.
    prism(
        "lower_frame",
        [
            (-1.49, 0.01),
            (-1.34, -0.23),
            (0.90, -0.21),
            (1.49, 0.09),
            (1.22, 0.25),
            (-1.29, 0.24),
        ],
        0,
        0.54,
        ORANGE,
    )
    prism(
        "engine_cowl",
        [
            (-1.43, 0.23),
            (-1.40, 0.78),
            (-1.12, 0.99),
            (-0.65, 1.06),
            (0.36, 1.01),
            (0.94, 0.78),
            (1.14, 0.39),
            (0.92, 0.23),
        ],
        0,
        0.54,
        DARK,
    )
    prism(
        "service_cover",
        [
            (-1.41, 0.26),
            (-1.40, 0.78),
            (-1.16, 0.92),
            (-0.73, 0.94),
            (-0.64, 0.84),
            (-0.70, 0.29),
        ],
        0,
        0.554,
        GRAPHITE,
    )
    for side, suffix in ((-1, "r"), (1, "l")):
        y = side * 0.557
        for i in range(13):
            box(
                f"radiator_{suffix}_{i}",
                [-1.28 + i * 0.043, y, 0.62],
                [0.009, 0.012, 0.154],
                RUBBER,
            )
        for i in range(9):
            box(
                f"engine_louver_{suffix}_{i}",
                [0.19 + i * 0.061, y, 0.62],
                [0.019, 0.012, 0.11],
                GRAPHITE,
                euler="0 .23 0",
            )
        link(
            "side_rail_" + suffix,
            [-1.28, side * 0.56, 0.19],
            [1.26, side * 0.56, 0.19],
            0.033,
            ORANGE,
        )
    box("service_spine", [-0.21, 0, 1.03], [0.48, 0.043, 0.024], ORANGE)
    box("exhaust", [-0.95, -0.37, 0.99], [0.09, 0.08, 0.08], GRAPHITE)
    box("radiator_grille", [-1.426, 0, 0.54], [0.012, 0.40, 0.23], RUBBER)
    for i in range(11):
        box(
            f"rear_grille_{i}",
            [-1.445, 0, 0.34 + i * 0.043],
            [0.012, 0.405, 0.006],
            GRAPHITE,
        )
    add(
        ch,
        "geom",
        name="body_guard",
        type="box",
        pos="-.15 0 .38",
        size="1.26 .54 .44",
        group=3,
        rgba="0 0 0 0",
        contype=2,
        conaffinity=1,
    )

    wheels = []
    for side, suffix in ((-1, "right"), (1, "left")):
        y = side * 0.69
        outline = [
            (-1.35, -0.15),
            (-1.08, -0.44),
            (0.90, -0.44),
            (1.28, -0.20),
            (1.33, 0.04),
            (1.12, 0.26),
            (-1.09, 0.26),
            (-1.34, 0.06),
        ]
        prism("track_" + suffix, outline, y, 0.155, RUBBER)
        prism(
            "track_web_" + suffix,
            [(x * 0.954, (z + 0.09) * 0.74 - 0.09) for x, z in outline],
            y + side * 0.012,
            0.148,
            DARK,
        )
        for i, x in enumerate([-0.99, -0.63, -0.27, 0.09, 0.45, 0.81]):
            axle(
                f"bogie_{suffix}_{i}",
                [x, y + side * 0.11, -0.18],
                0.173,
                0.051,
                GRAPHITE,
            )
            axle(f"hub_{suffix}_{i}", [x, y + side * 0.157, -0.18], 0.081, 0.014, DARK)
        for i, x in enumerate(np.linspace(-1.05, 1.08, 24)):
            box(
                f"upper_grouser_{suffix}_{i}",
                [x, y, 0.265],
                [0.020, 0.16, 0.018],
                GRAPHITE,
            )
            box(
                f"lower_grouser_{suffix}_{i}",
                [x * 0.91, y, -0.442],
                [0.021, 0.16, 0.016],
                GRAPHITE,
            )
        for s in (-1, 1):
            for i in range(8):
                a = -math.pi / 2 + i * math.pi / 7
                x = s * (1.07 + 0.255 * math.cos(a))
                z = -0.086 + 0.337 * math.sin(a)
                box(
                    f"end_grouser_{suffix}_{s}_{i}",
                    [x, y, z],
                    [0.019, 0.16, 0.020],
                    GRAPHITE,
                    euler=vec([0, -s * a, 0]),
                )
        # Four independently driven contact axles and passive lateral rollers
        # approximate track shear on rigid terrain. Renderer shows fixed belts.
        for x, station in [(0.90, "front"), (-0.90, "rear")]:
            name = station + "_" + suffix
            radius = 0.29
            center = [x, y, radius - ROOT_Z]
            wheel = add(ch, "body", name=name, pos=vec(center))
            add(wheel, "joint", name=name, type="hinge", axis="0 1 0", damping=0.7)
            add(wheel, "inertial", pos="0 0 0", mass=37.6, diaginertia="1.1 1.6 1.1")
            for i in range(16):
                a = math.tau * i / 16
                norm = np.array([math.sin(a), 0, math.cos(a)])
                tan = np.array([math.cos(a), 0, -math.sin(a)])
                patch = add(
                    wheel,
                    "body",
                    name=f"{name}_roller_{i}",
                    pos=vec((radius - 0.060) * norm),
                )
                add(
                    patch,
                    "joint",
                    type="hinge",
                    axis=vec(tan),
                    damping=1.5,
                    frictionloss=3.0,
                )
                add(
                    patch,
                    "geom",
                    name=f"{name}_contact_{i}",
                    type="capsule",
                    fromto=vec([*(-0.017 * tan), *(0.017 * tan)]),
                    size=0.060,
                    mass=0.15,
                    group=3,
                    contype=0,
                    conaffinity=1,
                    friction=".95 .003 .0001",
                    rgba="0 0 0 0",
                )
            add(
                motors,
                "velocity",
                name=name,
                joint=name,
                kv=5000,
                forcerange="-1700 1700",
                ctrlrange="-6 6",
            )
            wheels.append(
                dict(
                    id=name,
                    center_m=center,
                    radius_m=radius,
                    half_width_m=0.16,
                    drive_sign=1,
                )
            )
        # The central bogie carries cross-slope load through a rubber contact.
        # A passive suspension keeps both belts loaded on the undulating floor.
        # The end stations permit lateral shear during differential steering.
        name = "centre_" + suffix
        radius = 0.225
        center = [0.22, y, radius - ROOT_Z - 0.055]
        carrier = add(ch, "body", name=name + "_suspension", pos=vec(center))
        add(carrier, "inertial", pos="0 0 0", mass=4, diaginertia=".02 .02 .02")
        add(
            carrier,
            "joint",
            name=name + "_travel",
            type="slide",
            axis="0 0 1",
            range="-.05 .12",
            stiffness=300000,
            damping=5500,
        )
        bogie = add(carrier, "body", name=name)
        add(bogie, "joint", name=name, type="hinge", axis="0 1 0", damping=0.3)
        add(
            bogie,
            "geom",
            name=name + "_contact",
            type="cylinder",
            size=vec([radius, 0.145]),
            quat=".707107 .707107 0 0",
            mass=31,
            group=3,
            contype=0,
            conaffinity=1,
            friction=".98 .002 .0001",
            rgba="0 0 0 0",
        )
        add(
            motors,
            "velocity",
            name=name,
            joint=name,
            kv=5000,
            forcerange="-1700 1700",
            ctrlrange="-6 6",
        )
        wheels.append(
            dict(
                id=name,
                center_m=center,
                radius_m=radius,
                half_width_m=0.16,
                drive_sign=1,
            )
        )
        add(
            ch,
            "geom",
            name="belt_side_guard_" + suffix,
            type="box",
            pos=vec([0, y, -0.03]),
            size="1.20 .157 .165",
            group=3,
            rgba="0 0 0 0",
            contype=2,
            conaffinity=1,
        )

    # Fixed working height, with cutter cassette, push frame and 28 staggered teeth.
    for s in (-1, 1):
        y = s * 0.44
        link("lift_arm_" + str(s), [0.63, y, 0.13], [1.91, y, -0.01], 0.067, GRAPHITE)
        link("lift_ram_" + str(s), [0.76, y, 0.44], [1.47, y, 0.15], 0.053, ORANGE)
        link("lift_rod_" + str(s), [1.44, y, 0.16], [1.77, y, 0.02], 0.030, STEEL)
    head = add(ch, "body", name="mulcher_head")
    add(head, "inertial", pos="2.09 0 -.035", mass=715, diaginertia="178 90 191")
    contour = [
        (1.59, -0.12),
        (1.77, 0.11),
        (2.00, 0.20),
        (2.37, 0.20),
        (2.52, 0.03),
        (2.50, -0.13),
    ]
    prism("head_shroud", contour, 0, 0.78, ORANGE, head)
    for s in (-1, 1):
        prism(
            "head_side_" + str(s),
            [
                (1.57, -0.12),
                (1.85, 0.15),
                (2.22, 0.20),
                (2.55, -0.09),
                (2.54, -0.32),
                (2.43, -0.41),
                (1.94, -0.40),
            ],
            s * 0.83,
            0.058,
            ORANGE,
            head,
        )
        link(
            "push_stanchion_" + str(s),
            [1.72, s * 0.68, 0.09],
            [2.33, s * 0.73, 0.78],
            0.047,
            GRAPHITE,
            head,
        )
        link(
            "push_brace_" + str(s),
            [2.13, s * 0.72, 0.14],
            [2.28, s * 0.73, 0.71],
            0.033,
            DARK,
            head,
        )
        axle(
            "bearing_" + str(s), [2.35, s * 0.873, -0.265], 0.117, 0.014, GRAPHITE, head
        )
        add(
            head,
            "geom",
            name="head_guard_" + str(s),
            type="box",
            pos=vec([2.09, s * 0.835, -0.105]),
            size=".44 .053 .19",
            group=3,
            rgba="0 0 0 0",
            contype=2,
            conaffinity=1,
        )
    link(
        "pusher_crossbar",
        [2.34, -0.874, 0.78],
        [2.34, 0.874, 0.78],
        0.056,
        GRAPHITE,
        head,
    )
    add(
        head,
        "geom",
        name="head_housing_guard",
        type="box",
        pos="2.04 0 .075",
        size=".43 .82 .123",
        group=3,
        rgba="0 0 0 0",
        contype=2,
        conaffinity=1,
    )
    drum = add(head, "body", name="rotor", pos="2.35 0 -.265")
    add(drum, "joint", name="drum", type="hinge", axis="0 1 0", damping=1.5)
    add(drum, "inertial", pos="0 0 0", mass=125, diaginertia="23 2 23")
    # The site stays aligned with the head as the drum spins about its Y axis.
    add(head, "site", name="cutter_center", pos="2.35 0 -.265", size=".008", group=4)
    add(
        drum,
        "geom",
        name="cutter",
        type="cylinder",
        size=".185 .74",
        quat=".707107 -.707107 0 0",
        contype=4,
        conaffinity=0,
        group=3,
        rgba="0 0 0 0",
    )
    axle("drum_shell", [0, 0, 0], 0.141, 0.735, GRAPHITE, drum)
    for i, y in enumerate(np.linspace(-0.696, 0.696, 28)):
        a = i * math.pi * 0.59
        box(
            f"rotor_tooth_{i}",
            [0.159 * math.sin(a), y, 0.159 * math.cos(a)],
            [0.040, 0.020, 0.022],
            STEEL,
            drum,
            euler=vec([0, a, 0]),
        )
    add(
        motors,
        "velocity",
        name="drum",
        joint="drum",
        kv=175,
        ctrlrange="0 90",
        forcerange="-500 500",
    )
    cameras = {}
    # Camera yaw and downward pitch are relative to +X forward, +Y left, +Z up.
    rig = (
        (
            "nav_front",
            1.31,
            0,
            1.72,
            0,
            9,
            65,
            "Forward navigation and obstacle mapping",
        ),
        (
            "nav_rear",
            -1.42,
            0,
            1.50,
            180,
            30,
            86,
            "Backing and rear obstacle clearance",
        ),
        (
            "nav_left",
            -0.16,
            0.61,
            1.47,
            90,
            34,
            86,
            "Left flank and swept-turn clearance",
        ),
        (
            "nav_right",
            -0.16,
            -0.61,
            1.47,
            -90,
            34,
            86,
            "Right flank and swept-turn clearance",
        ),
        (
            "tool_head",
            2.52,
            0,
            1.40,
            0,
            70,
            68,
            "Cutter intake, head leading edge and near-ground stems",
        ),
    )
    for name, x, y, z, yaw, pitch, fovy, purpose in rig:
        bearing, dip = map(math.radians, (yaw, pitch))
        look = np.array(
            [
                math.cos(bearing) * math.cos(dip),
                math.sin(bearing) * math.cos(dip),
                -math.sin(dip),
            ]
        )
        right = np.array([math.sin(bearing), -math.cos(bearing), 0])
        up = np.cross(right, look)
        pos = np.array([x, y, z - ROOT_Z])
        housing = pos - 0.095 * look
        box(
            name + "_housing",
            housing,
            [0.050, 0.058, 0.037],
            GRAPHITE,
            euler=vec([0, 0, bearing]),
        )
        mast_base = (
            [2.34, 0, 0.78] if name == "tool_head" else [x * 0.97, y * 0.80, 0.38]
        )
        link(name + "_mast", mast_base, housing, 0.021, DARK)
        add(ch, "camera", name=name, pos=vec(pos), xyaxes=vec([*right, *up]), fovy=fovy)
        cameras[name] = dict(
            position_m=pos.tolist(),
            fovy_deg=fovy,
            ground_height_m=z,
            yaw_deg=yaw,
            pitch_down_deg=pitch,
            purpose=purpose,
            modalities=["rgb", "metric_depth"],
            confidence="nominal simulation mount",
        )
    model = mj.MjSpec.from_string(ET.tostring(xml, encoding="unicode"))
    m = model.compile()
    for n, c in cameras.items():
        c["quaternion_wxyz"] = m.cam_quat[m.camera(n).id].tolist()
    profile = dict(
        schema_version=1,
        robot_type="forest_masticator",
        root_ground_height_m=ROOT_Z,
        footprint_xy_m=[[-1.498, -0.888], [2.552, 0.888]],
        max_forward_mps=0.85,
        max_yaw_rate_rps=0.60,
        track_width_m=1.38,
        wheels=wheels,
        arms=[],
        cameras=cameras,
        initial_controls={"drum": 0.0},
        cutter=dict(
            site="cutter_center",
            geom="cutter",
            joint="drum",
            actuator="drum",
            working_width_m=1.48,
            radius_m=0.185,
            ground_axis_height_m=0.215,
            working_speed_rad_s=36.0,
            maximum_nominal_stem_diameter_m=0.15,
        ),
        provenance=dict(
            source=PRODUCT,
            dimensional_drawing=DRAWING,
            geometry="Original procedural RCU75-class surrogate using published external dimensions. Fixed BL2/RCU75-150 head and narrow gauge. Camera mounts and dynamics are design assumptions.",
        ),
        assumptions=[
            "Simulated skid-steer uses six driven contact rollers with load-bearing suspended centre bogies, fixed belt visuals and estimated inertia/friction. Rigid ground, nominal carrier mass 3380 kg plus 840 kg mulching head.",
            "Nominal rotor speed is an integration setpoint. No calibrated hydraulic power, material fracture, engine heat or slope certification.",
            "Nav cameras and mast are proposed instrumentation.",
        ],
    )
    out.mkdir(parents=True, exist_ok=False)
    model.to_zip(str(out / "robot.mjz"))
    (out / "robot_profile.json").write_text(json.dumps(profile, indent=2) + "\n")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    build(parser.parse_args().out)
