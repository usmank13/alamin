"""Receding-horizon staging proposals using the waypoint driver's bicycle kinematics."""

import math
import numpy as np


def propose(xy, heading_deg, center, bounds, envelope):
    # Each candidate drives via an intermediate point, pulls ahead to establish a
    # heading, then backs straight. No simulator state or fixture map is used.
    cx, cy = center
    west, east, south, north = bounds
    near, far, lo, hi = envelope
    ix, iy, sx, sy, back = np.meshgrid(
        cx + np.array([-8.0, -5.0, -3.0, -1.0, 1.0]),
        cy + np.array([0.5, 0.9, 1.4, 2.4, 3.4]),
        cx + np.array([8.0, 10.0, 12.0]),
        cy + np.array([1.3, 1.8, 2.2, 2.6, 3.6, 4.6, 5.6]),
        [2.6, 3.6, 4.6, 5.6],
        indexing="ij",
    )
    ix, iy, sx, sy, back = (a.ravel() for a in (ix, iy, sx, sy, back))
    x = np.full(ix.shape, float(xy[0]))
    y = np.full(ix.shape, float(xy[1]))
    yaw = np.full(ix.shape, math.radians(heading_deg))
    ok = np.ones(ix.shape, bool)
    clearance = np.full(ix.shape, 100.0)

    def leg(tx, ty, sign):
        for _ in range(340):
            dx, dy = tx - x, ty - y
            dist = np.hypot(dx, dy)
            aim = (
                np.arctan2(dy, dx) - yaw - (math.pi if sign < 0 else 0) + math.pi
            ) % (2 * math.pi) - math.pi
            moving = ok & (dist > 0.44)
            ok[moving & (abs(aim) > math.radians(81))] = False
            moving &= ok
            if not np.any(moving):
                break
            steer = np.clip(sign * 1.5 * aim, -0.55, 0.55)
            beta = np.arctan(0.5 * np.tan(steer))
            ds = 0.14 * moving * sign
            x[:] += ds * np.cos(yaw + beta)
            y[:] += ds * np.sin(yaw + beta)
            yaw[:] += ds * np.cos(beta) * np.tan(steer) / 5.3
            # Keep the swept body on the road side of the target's far edge.
            side = y - 4.9 * abs(np.sin(yaw)) - 1.8 * abs(np.cos(yaw)) - south
            clearance[:] = np.minimum(
                clearance, np.where((x > west - 4) & moving, side, 100.0)
            )
        ok[:] &= np.hypot(tx - x, ty - y) < 0.55

    leg(ix, iy, 1)
    leg(sx, sy, 1)
    rx = x - back * np.cos(yaw)
    ry = y - back * np.sin(yaw)
    leg(rx, ry, -1)
    margin = np.full(ix.shape, 100.0)
    for aft in (near, far):
        for left in (lo, hi):
            xx = x - aft * np.cos(yaw) - left * np.sin(yaw)
            yy = y - aft * np.sin(yaw) + left * np.cos(yaw)
            margin = np.minimum(
                margin,
                np.minimum.reduce([xx - west, east - xx, yy - south, north - yy]),
            )
    # Reject candidates whose predicted discharge or road-side body clearance is negative.
    valid = ok & (margin > 0.04) & (clearance > 0.18)
    if not valid.any():
        return None
    rank = np.where(
        valid,
        margin + 0.10 * np.minimum(clearance, 1) - 0.012 * np.hypot(sx - ix, sy - iy),
        -1e6,
    )
    j = int(np.argmax(rank))

    def point(a, b):
        return [round(float(a[j]), 2), round(float(b[j]), 2)]

    return dict(
        shape_waypoint=point(ix, iy),
        forward_stage=point(sx, sy),
        reverse_to=point(rx, ry),
        estimated_margin_m=round(float(margin[j]), 2),
        estimated_heading_deg=round(math.degrees(yaw[j]), 1),
    )


def straight_back(xy, heading_deg, bounds, envelope):
    # Stop about 0.44 m short of commanded waypoint, per the driver contract.
    west, east, south, north = bounds
    a = math.radians(heading_deg)
    c, s = math.cos(a), math.sin(a)
    best = None
    for length in np.arange(2.05, 10, 0.1):
        x, y = xy[0] - length * c, xy[1] - length * s
        margin = 999.0
        for aft in envelope[:2]:
            for l in envelope[2:]:
                xx = x - aft * c - l * s
                yy = y - aft * s + l * c
                margin = min(margin, xx - west, east - xx, yy - south, north - yy)
        if best is None or margin > best[0]:
            best = (margin, [round(x - 0.44 * c, 2), round(y - 0.44 * s, 2)])
    return {"margin_m": round(best[0], 2), "reverse_to": best[1]}
