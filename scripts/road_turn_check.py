"""Replay nav_model's road turn from an Isaac rover episode's evidence, outside the stack.

Runs Rhizome's own planner (nav_model.nav_turn.plan_road_turn, which calls navigation's
C++ road_turn through pyzome.nav) on the /nav/route the episode recorded (the one in
force while Auto Record was open: its field boundary, geofence and transit road), from a
given pose to a given entry, and prints the plan: road leg, cost and every waypoint with
its gear. Flags direction reversals (cusps) whose gear does not change, which
local_control cannot drive (it skips FORWARD points behind the robot).

    S=~/construction-sim; R=$S/worktrees/rhizome-robot
    PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$R/src:$S/native-robot-branch/host/py:$S/native-deps/py \\
      /usr/bin/python3.12 -B scripts/road_turn_check.py <run>/stack/node-logs/evidence.jsonl \\
      --pose -2.84 0.71 -174 --entry -2.822 1.472 [--route-index 1]

Pose and entry are odom metres (MAP == ODOM in these runs), the heading in degrees; the
entry is the next pass's point on the boundary edge the rover left by (nav_model logs the
start pose: "row end: ... from (x, y) heading h deg").
"""

import argparse
import json
import math
import sys

sys.dont_write_bytecode = True


def cusps(points, dirs):
    """Indices where the path turns back on itself (> 150 deg) without a gear change."""
    found = []
    for i in range(1, len(points) - 1):
        a = (points[i][0] - points[i - 1][0], points[i][1] - points[i - 1][1])
        b = (points[i + 1][0] - points[i][0], points[i + 1][1] - points[i][1])
        na, nb = math.hypot(*a), math.hypot(*b)
        if na < 1e-6 or nb < 1e-6:
            continue
        cos = (a[0] * b[0] + a[1] * b[1]) / (na * nb)
        if cos < math.cos(math.radians(150)) and str(dirs[i]) == str(dirs[i + 1]):
            found.append(i)
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("evidence")
    parser.add_argument("--pose", nargs=3, type=float, required=True, metavar=("X", "Y", "HEADING_DEG"))
    parser.add_argument("--entry", nargs=2, type=float, required=True, metavar=("X", "Y"))
    parser.add_argument("--exit-end", default="ahead", choices=("ahead", "behind"))
    parser.add_argument("--route-index", type=int, default=1, help="which /nav/route message (1: the recording's)")
    parser.add_argument("--origin", nargs=2, type=float, default=(-88.0, 40.0), metavar=("LAT", "LON"))
    parser.add_argument("--footprint", type=float, default=1.2)
    args = parser.parse_args()

    from shapely.geometry import LineString, Polygon

    from map_creation.nexus_auto_record_geometry import _xy
    from nav_model import nav_turn

    origin = {"x": args.origin[0], "y": args.origin[1]}
    routes = [json.loads(line)["message"] for line in open(args.evidence) if '"/nav/route"' in line[:60]]
    route = routes[args.route_index]

    def xy(points):
        return [tuple(_xy(p, origin)) for p in points]

    plan = nav_turn.plan_road_turn(
        args.pose[:2], math.radians(args.pose[2]), [LineString(xy(r)) for r in route["roads"]], None,
        tuple(args.entry), args.exit_end, field=Polygon(xy(route["field_boundary"][0])),
        fence=Polygon(xy(route["geofence"])), footprint_radius_m=args.footprint, radius_m=3.0, sampling_m=0.5,
        guidance_m=3.0, margin_m=0.5)
    points = [(float(p[0]), float(p[1])) for p in plan.points]
    print(json.dumps({"road_leg_m": round(plan.road_leg_m, 2), "cost": round(plan.cost, 2), "waypoints": len(points),
                      "layout": plan.layout, "gears": sorted({str(d) for d in plan.dirs}),
                      "cusps_without_gear_change": [[round(v, 2) for v in points[i]] for i in cusps(points, plan.dirs)]}))
    for p, d in zip(points, plan.dirs):
        print(round(p[0], 2), round(p[1], 2), str(d).rsplit(".", 1)[-1])


if __name__ == "__main__":
    main()
