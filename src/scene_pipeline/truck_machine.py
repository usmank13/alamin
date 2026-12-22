"""The Rivera articulated dump truck as a Rhizome machine: what the stack is told about it.

The truck counterpart of `scene_pipeline.forest_machine`, with the same names, so the
node roles of scripts/forest_isaac_nodes.py serve both machines (launch.json `machine`).
Everything comes from the vehicle config (sim_harness/vehicle_configs/rivera_adt.json):
its body ends, its wheelbase and its retrofit nav cameras (`nav_cameras`: low on the
body and tilted down, where a retrofit would mount them so the obstacle grid sees the
ground past each end). Nothing here is read from a simulator at run time.

The robot origin is the truck's centre, the point its drive model steers about and its
waypoints name. The stack's drive interface is the Gen 3's (`/drive`: speed and yaw
rate; drive_control: four wheel speeds). The truck's drive train (`twist`, `wheel_speeds`,
`steer`) turns those wheel speeds back into a speed and a yaw rate and then into a
steering angle, so drive_mux and drive_control run unchanged above it.
"""

from __future__ import annotations

import math

from . import forest_machine as _fm
from .forest_machine import bus_wheels, common_intrinsics, corner_wheels, geometry, origin_x, resample_maps  # noqa: F401

CHASSIS = "rivera-adt"
PAYLOAD = "truck-none"
NAV_POSITIONS = ("front", "rear", "left", "right")
TORQUE_SCALE = 1.0  # the truck's simulated drive is kinematic: no torque is modelled
# The truck simulator does things besides stepping (it writes its account at the end of an
# episode): the simulated motor bus then drops packets rather than block on its socket.
BUS_DROPS_WHEN_FULL = True

# The nav grid on this machine (docs/eval_config_overrides.md, "Dump truck"): cells taller
# than this stop it (its wheels climb less than a rover's belly clears a crop), the sweep
# this much wider than the body, and the robot's own stop margin.
CLEARANCE_HEIGHT_M = 0.40
LATERAL_STANDOFF_M = 0.30
STOP_MARGIN_M = 1.0
BODY_TOP_M = 6.5  # the raised bed

# The truck's driver in local_control's place (scripts/haul_isaac_nodes.py `driver`): its
# speeds, how near counts as there, how far ahead on the path it aims, and its steering.
DRIVER = dict(forward_mps=1.2, reverse_mps=0.8, arrival_m=0.45, lookahead_m=3.0, steer_gain=1.5,
              max_steer_rad=0.55, slow_within_m=3.0, min_mps=0.35)
LOCAL_CONTROL = {}  # local_control does not run on this machine
AUTONOMY_DRIVE_TOPIC = "/truck/drive"

WHEEL_RADIUS_M = 0.9
TRACK_WIDTH_M = 2.9


def profile(vehicle: dict) -> dict:
    """The vehicle config as the profile the machine modules read (the fields of the
    forest carrier's robot_profile.json that they use)."""
    from scipy.spatial.transform import Rotation

    body, half_base = vehicle["body_m"], vehicle["drive"]["wheelbase_m"] / 2
    half_track = TRACK_WIDTH_M / 2
    wheels = [dict(id=f"{end}_{side}", center_m=[x, y, WHEEL_RADIUS_M], radius_m=WHEEL_RADIUS_M, half_width_m=0.4,
                   drive_sign=1.0)
              for end, x in (("front", half_base), ("centre", 0.0), ("rear", -half_base))
              for side, y in (("left", half_track), ("right", -half_track))]
    cameras = {}
    flip = Rotation.from_euler("x", 180, degrees=True)
    for c in vehicle["nav_cameras"]:
        # The profile carries MuJoCo camera quaternions (forest_machine.optical_quaternion_wxyz).
        q = Rotation.from_quat(c["quaternion_wxyz"], scalar_first=True) * flip.inv()
        cameras[c["name"]] = dict(position_m=list(c["position"]), quaternion_wxyz=[float(v) for v in q.as_quat(scalar_first=True)],
                                  fovy_deg=math.degrees(2 * math.atan(c["height"] / 2 / c["fy"])),
                                  **{k: c[k] for k in ("width", "height", "fx", "fy", "cx", "cy")})
    return dict(wheels=wheels, cameras=cameras, track_width_m=TRACK_WIDTH_M, root_ground_height_m=0.0,
                footprint_xy_m=[[-body["rear"], -body["half_width"]], [body["front"], body["half_width"]]],
                wheelbase_m=vehicle["drive"]["wheelbase_m"])


def cad(base, profile):
    """Rhizome's CAD with the truck added as a chassis and an empty payload configuration."""
    out = _fm.cad(base, profile)
    out["chassis_configurations"][CHASSIS] = out["chassis_configurations"].pop(_fm.CHASSIS)
    out["payload_configurations"][PAYLOAD] = out["payload_configurations"].pop(_fm.PAYLOAD)
    return out


def nav_model_config(profile, reflex_cameras=NAV_POSITIONS):
    """Node config for nav_model's obstacle grid on the truck: its four nav cameras, its
    clearance, and its own body for every camera."""
    g = geometry(profile)
    body = [-g["rear"] - 0.05, g["front"] + 0.05, -g["half_width"] - 0.05, g["half_width"] + 0.05, -1.0, BODY_TOP_M]
    return dict(
        cameras=list(reflex_cameras), row_camera_check=False, drive=False,
        obstacle_max_height_m=CLEARANCE_HEIGHT_M, obstacle_max_height_limit_m=CLEARANCE_HEIGHT_M,
        obstacle_stop_margin_m=STOP_MARGIN_M, obstacle_lateral_standoff_m=LATERAL_STANDOFF_M,
        body_front_m=g["front"], body_rear_m=g["rear"], belly_clearance_m=CLEARANCE_HEIGHT_M,
        belly_half_width_m=round((g["trackwidth"] - g["wheel_width"]) / 2, 4), wheel_margin_m=0.0,
        obstacle_exclude_arms=[], obstacle_exclude_boxes={p: [body] for p in reflex_cameras},
        seen_publish_hz=5.0)


def track_references(profile):
    return None  # drive_control's four motors are the four corner wheels


# -- the drive train: drive_control's wheel speeds to the truck's speed and steering ---------

def twist(refs: dict) -> tuple[float, float]:
    """Speed (m/s) and yaw rate (rad/s) of four wheel references {wheel: [rad/s, ...]}, each
    in its motor's sign (left wheels turn positive driving forward, right wheels negative)."""
    left = [v[0] for k, v in refs.items() if k.endswith("_left")]
    right = [-v[0] for k, v in refs.items() if k.endswith("_right")]
    if not left or not right:
        return 0.0, 0.0
    fl, fr = sum(left) / len(left), sum(right) / len(right)
    return WHEEL_RADIUS_M * (fl + fr) / 2, WHEEL_RADIUS_M * (fr - fl) / TRACK_WIDTH_M


def wheel_speeds(v: float, w: float, names) -> dict:
    """The motors' speeds for a body speed and yaw rate: what `twist` inverts."""
    out = {}
    for name in names:
        side = 1.0 if name.endswith("_left") else -1.0
        out[name] = side * (v - side * w * TRACK_WIDTH_M / 2) / WHEEL_RADIUS_M
    return out


def steer(v: float, w: float, wheelbase_m: float, max_steer_rad: float = DRIVER["max_steer_rad"]) -> tuple[float, float]:
    """The speed and steering angle that give yaw rate `w` at speed `v` on the truck's
    drive model. The truck cannot turn on the spot: below a crawl there is no motion."""
    if abs(v) < 0.05:
        return 0.0, 0.0
    angle = math.atan(wheelbase_m * w / v)
    return v, max(-max_steer_rad, min(max_steer_rad, angle))
