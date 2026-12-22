"""Low-speed no-slip wheel targets for front-steered tractor variants."""

import math


def targets(profile, speed, yaw_rate):
    wheelbase = profile["wheelbase_m"]
    half_gauge = profile["track_width_m"] / 2
    tangent = math.tan(profile["steering_limit_rad"])
    max_curvature = tangent / (wheelbase + half_gauge * tangent)
    curvature = (
        max(-max_curvature, min(max_curvature, yaw_rate / speed))
        if abs(speed) > 1e-5
        else 0.0
    )
    speeds, angles = [], []
    for w in profile["wheels"]:
        front = w["id"].startswith("front")
        vx = 1 - curvature * w["center_m"][1]
        vy = curvature * wheelbase if front else 0.0
        speeds.append(speed * math.hypot(vx, vy) * w["drive_sign"] / w["radius_m"])
        if front:
            angles.append(math.atan2(vy, vx))
    return speeds, angles
