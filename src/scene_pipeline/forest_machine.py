"""The forest carrier as a Rhizome machine: everything the stack is told about it.

Rhizome's nodes take their geometry and drive from the robot description
(`robot_description/robot_cad.yml`, found on AIGEN_CONFIG_PATH) and their behaviour
from node config. Putting the stack on another machine is writing those two for
it; this module writes them for the RCU75-class carrier of
scripts/forest_masticator.py, from its `robot_profile.json`. Nothing here is read
from a simulator at run time.

The robot frame's origin is the point the carrier turns about, which Rhizome's
odometry (a skid-steer model turning about the robot origin) takes it to be: the axle
of the centre stations. Those carry plain treads, while the front and rear stations
shear sideways on their rollers, so a turn on the spot is about that axle (0.22 m ahead
of the chassis body's own origin; fitted from pivots in both simulators: 0.22 m).
Everything below is in that frame; `origin_x` is where it sits in the chassis body's.
"""

from __future__ import annotations

import copy

CHASSIS = "forest-masticator"
PAYLOAD = "forest-none"
NAV_POSITIONS = ("front", "rear", "left", "right")

# The carrier's wheel torque, as scripts/forest_masticator.py builds its drive in MuJoCo.
WHEEL_TORQUE_NM = 1700.0
# drive_control speaks to its drive motors in the Gen 3's torques: its ODrive gains, its
# AUTONOMY integrator limit (42 N m) and the description's 42 N m torque limit are that
# robot's, the first two compiled in (controls.hpp DRIVE_VELOCITY_PARAMS_36V). The carrier's
# drive adapter (the simulated motor bus, scene_pipeline.isaac_drive_bus `torque_scale`)
# scales every torque by the ratio of the two machines' wheel torque, so drive_control
# runs the loop it runs on the robot, in proportion, and the description keeps the
# robot's drive motor block.
GEN3_TORQUE_NM = 42.0
TORQUE_SCALE = WHEEL_TORQUE_NM / GEN3_TORQUE_NM

# The nav grid's footprint settings (docs/forest_masticator.md): cells taller than this
# stop the machine, low brush goes under the drum; the sweep is this much wider than the
# body on each side; the stop margin of the MuJoCo task's grid.
CLEARANCE_HEIGHT_M = 0.75
LATERAL_STANDOFF_M = 0.40
STOP_MARGIN_M = 0.65

# LocalControl as the forest missions have always run it (scripts/forest_mission.py).
LOCAL_CONTROL = dict(auto_speed_max_ms=0.48, arrival_distance=0.09, lookahead_distance=0.65, max_turn_rate=0.45,
                     goals_stale_sec=0.0)
# The AUTONOMY source drive_mux listens to: the tool controller's output (LocalControl's
# command on a leg, its own on a stationary turn).
AUTONOMY_DRIVE_TOPIC = "/forest/drive"


def corner_wheels(profile):
    """The four contact stations drive_control's four drive motors stand for."""
    return [w for w in profile["wheels"] if not w["id"].startswith("centre_")]


def origin_x(profile):
    """The robot origin in the chassis body's frame: the centre stations' axle."""
    centre = [w["center_m"][0] for w in profile["wheels"] if w["id"].startswith("centre_")]
    return sum(centre) / len(centre)


def geometry(profile):
    lo, hi = profile["footprint_xy_m"]
    corners = corner_wheels(profile)
    xs = [w["center_m"][0] for w in corners]
    x0 = origin_x(profile)
    return dict(
        origin_x=x0, length=hi[0] - lo[0], width=hi[1] - lo[1], front=hi[0] - x0, rear=x0 - lo[0],
        half_width=(hi[1] - lo[1]) / 2,
        trackwidth=float(profile["track_width_m"]), wheelbase=max(xs) - min(xs),
        wheel_radius=max(w["radius_m"] for w in corners), wheel_width=2 * max(w["half_width_m"] for w in corners),
        ground_z=-float(profile["root_ground_height_m"]))


def optical_quaternion_wxyz(camera):
    """The camera's optical frame (x right, y down, z forward) in the chassis frame, from
    the profile's MuJoCo camera quaternion."""
    from scipy.spatial.transform import Rotation

    q = Rotation.from_quat(camera["quaternion_wxyz"], scalar_first=True) * Rotation.from_euler("x", 180, degrees=True)
    return [float(v) for v in q.as_quat(scalar_first=True)]


def cad(base, profile):
    """Rhizome's CAD (`base`, robot_cad.yml loaded) with the carrier added as a chassis
    configuration and a payload configuration that carries nothing."""
    out = copy.deepcopy(base)
    g = geometry(profile)
    chassis = copy.deepcopy(base["chassis_configurations"]["gen-3.0"])
    chassis["body"] = dict(width=g["width"], length=g["length"])
    chassis["wheel"] = dict(radius=g["wheel_radius"], compression=0.0, effective_radius=g["wheel_radius"],
                            width=g["wheel_width"])
    if float(chassis["drive"]["motor"]["config"]["max_torque"]) != GEN3_TORQUE_NM:
        raise ValueError("The carrier's torque scale assumes the Gen 3's 42 N m drive motor block")
    chassis["drive"] = dict(chassis["drive"], trackwidth=g["trackwidth"], track_offset=0.0)
    chassis["ground"] = dict(chassis["ground"], x=0.0, y=0.0, z=g["ground_z"])
    chassis["imu"] = dict(chassis["imu"], x=0.0, y=0.0, z=0.0)
    for name in list(chassis):
        if name.startswith("nav_"):
            del chassis[name]
    for name, camera in profile["cameras"].items():
        w, x, y, z = optical_quaternion_wxyz(camera)
        px, py, pz = (float(v) for v in camera["position_m"])
        chassis[name] = dict(frame="robot", x=px - g["origin_x"], y=py, z=pz, qx=x, qy=y, qz=z, qw=w)
    out["chassis_configurations"][CHASSIS] = chassis
    out["payload_configurations"][PAYLOAD] = dict(wheelbase=g["wheelbase"], payloads={})
    return out


def nav_model_config(profile, reflex_cameras=NAV_POSITIONS):
    """Node config for nav_model's obstacle grid on this machine: its cameras (side
    cameras look across, so no row-camera check), the clearance and its cap, the sweep's
    lateral stand-off, and a body that reaches further ahead of the robot origin than
    behind it."""
    g = geometry(profile)
    # The carrier's own body, for every camera: the package's built-in self-exclusion
    # box is the Gen 3's. [x_min, x_max, y_min, y_max, z_min, z_max], robot frame.
    body = [-g["rear"] - 0.015, g["front"] + 0.015, -g["half_width"] - 0.015, g["half_width"] + 0.015, -1.0, 2.2]
    return dict(
        cameras=list(reflex_cameras), row_camera_check=False, drive=False,
        obstacle_max_height_m=CLEARANCE_HEIGHT_M, obstacle_max_height_limit_m=CLEARANCE_HEIGHT_M,
        obstacle_stop_margin_m=STOP_MARGIN_M, obstacle_lateral_standoff_m=LATERAL_STANDOFF_M,
        body_front_m=g["front"], body_rear_m=g["rear"],
        belly_clearance_m=CLEARANCE_HEIGHT_M,
        belly_half_width_m=round((g["trackwidth"] - g["wheel_width"]) / 2, 4), wheel_margin_m=0.0,
        obstacle_exclude_arms=[], obstacle_exclude_boxes={p: [body] for p in reflex_cameras},
        seen_publish_hz=5.0)


def common_intrinsics(cameras):
    """One pinhole model for the nav cameras (nav_model's grid takes a single set of
    intrinsics): the widest of them, on the first camera's frame size. A narrower lens
    is resampled onto it (`resample_maps`), unobserved outside its own field of view,
    as the MuJoCo task's grid adapter does (scripts/forest_nav_grid.py)."""
    first = cameras[0]
    return dict(width=first["width"], height=first["height"], fx=min(c["fx"] for c in cameras),
                fy=min(c["fy"] for c in cameras), cx=(first["width"] - 1) / 2, cy=(first["height"] - 1) / 2)


def resample_maps(source, target):
    """Integer source pixel (row, column) for every target pixel, and where the target
    looks outside the source image. Nearest neighbour: depth must not be blended."""
    import numpy as np

    v, u = np.indices((target["height"], target["width"]), dtype=np.float64)
    x = (u - target["cx"]) / target["fx"] * source["fx"] + source["cx"]
    y = (v - target["cy"]) / target["fy"] * source["fy"] + source["cy"]
    cols, rows = np.rint(x).astype(np.int64), np.rint(y).astype(np.int64)
    outside = (cols < 0) | (cols >= source["width"]) | (rows < 0) | (rows >= source["height"])
    return np.clip(rows, 0, source["height"] - 1), np.clip(cols, 0, source["width"] - 1), outside


def bus_wheels(profile, motor_ids):
    """(CAN interface, motor id) -> wheel, for drive_control's four drive motors.
    `motor_ids`: wheel id -> pyzome MotorPosition value."""
    return {(0, int(motor_ids[w["id"]])): w["id"] for w in corner_wheels(profile)}


def track_references(profile):
    """The carrier's tracks, for the simulated motor bus: each side's centre station turns
    with that side's track, at its own radius. Returns a function taking the four motors'
    {wheel: [velocity_ref, torque_ref]} to all six stations'."""
    wheels = {w["id"]: w for w in profile["wheels"]}
    plan = {}
    for name, w in wheels.items():
        if not name.startswith("centre_"):
            continue
        side = name.split("_", 1)[1]
        mates = [n for n in wheels if n.endswith("_" + side) and n != name]
        plan[name] = (mates, sum(wheels[m]["radius_m"] for m in mates) / len(mates) / w["radius_m"])

    def expand(refs):
        out = dict(refs)
        for name, (mates, ratio) in plan.items():
            pairs = [refs.get(m, (0.0, 0.0)) for m in mates]
            out[name] = [sum(p[0] for p in pairs) / len(pairs) * ratio, sum(p[1] for p in pairs) / len(pairs)]
        return out

    return expand
