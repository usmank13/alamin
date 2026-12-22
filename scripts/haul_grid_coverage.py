"""What nav_model's obstacle grid could see around a vehicle, from geometry alone.

    python scripts/haul_grid_coverage.py [VEHICLE_JSON] [NAV_PACKAGE_DIR] [--cameras KEY]

nav_model's grid is built into the nav package (config.yml `grid`): a square window
anchored on the robot origin. A direction can be stopped for only where a camera sees
the ground inside that window and beyond the body. This prints, for each camera of a
sim_harness vehicle config (cameras in the chassis frame, robot origin at its origin),
where its view first meets flat ground and how much of that lies inside the window past
the body's end on that side. No simulator, no stack: the vehicle config and the
package's config only.

Defaults: the Rivera ADT and the standard package. `--cameras nav_cameras` reads the
truck's retrofit nav cameras instead of its high inspection cameras; the large-machine
package is ~/nav-rgb-validation/nav_rgb_grid_6shdxzvl_large. The body's ends are the
vehicle config's `body_m` (the truck's, measured from its MJCF: 5.8 m ahead of and 6.2 m
behind the truck centre, 1.83 m to each side). The grid takes depth returns out to its
`max_range_m` from the camera.
"""

import argparse
import json
import math
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]


def forward(q):
    """The optical axis (z) of a wxyz quaternion, in the parent frame."""
    w, x, y, z = q
    return (2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y))


def coverage(camera, half_window, body, max_range):
    """Along the camera's horizontal heading: the nearest flat-ground point it sees, the
    window's edge and the body's end, as distances from the robot origin."""
    fx, fy, fz = forward(camera["quaternion_wxyz"])
    heading = math.atan2(fy, fx)
    pitch_down = math.asin(-fz)
    vfov = 2 * math.atan(camera["height"] / 2 / camera["fy"])
    lowest = pitch_down + vfov / 2
    px, py, pz = camera["position"]
    near = pz / math.tan(lowest) if lowest < math.pi / 2 else 0.0
    c, s = math.cos(heading), math.sin(heading)
    along = px * c + py * s  # the camera's own distance from the origin along its heading
    # The square window's and the body's edge along this heading.
    edge = lambda hx, hy: min(hx / abs(c) if abs(c) > 1e-9 else math.inf, hy / abs(s) if abs(s) > 1e-9 else math.inf)
    window = edge(half_window, half_window)
    end = edge(body["front"] if c > 0 else body["rear"], body["half_width"])
    first = along + near
    # The farthest flat ground within the grid's depth range, and the view's upper edge.
    reach = math.sqrt(max(0.0, max_range ** 2 - pz ** 2))
    highest = pitch_down - vfov / 2
    if highest > 0:
        reach = min(reach, pz / math.tan(highest))
    last = along + reach
    return dict(heading_deg=round(math.degrees(heading), 1), pitch_down_deg=round(math.degrees(pitch_down), 1),
                ground_from_m=round(first, 2), body_end_m=round(end, 2), window_edge_m=round(window, 2),
                ground_to_m=round(last, 2),
                seen_past_body_m=round(max(0.0, min(window, last) - max(first, end)), 2),
                # The lowest thing seen at the window's edge, where the ground is not.
                min_height_seen_at_edge_m=round(max(0.0, pz - max(0.0, window - along) * math.tan(lowest)), 2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("vehicle", nargs="?", default=REPO / "src/sim_harness/vehicle_configs/rivera_adt.json", type=Path)
    parser.add_argument("package", nargs="?", default=Path.home() / "nav-rgb-validation/nav_rgb_grid_6shdxzvl", type=Path)
    parser.add_argument("--cameras", default="cameras", help="the vehicle config's camera list to read")
    args = parser.parse_args()
    vehicle = json.loads(args.vehicle.read_text())
    grid = yaml.safe_load((args.package / "config.yml").read_text())["grid"]
    half = grid["window_m"] / 2
    body = vehicle["body_m"]
    print(json.dumps(dict(grid=dict(window_m=grid["window_m"], max_range_m=grid["max_range_m"],
                                    cell_m=grid["voxel_xy_m"], anchored_on=grid.get("anchored_on"),
                                    height_range_m=grid["z_layers"] * grid["voxel_z_m"]), body=body)))
    for camera in vehicle[args.cameras]:
        print(camera["name"], json.dumps(coverage(camera, half, body, grid["max_range_m"])))


if __name__ == "__main__":
    main()
