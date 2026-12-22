"""Transit between two crop fields on the native Gen 3 stack in Isaac Sim.

The rover stands at the end of field A. The agent is told roughly where fields A
and B are, in its odometry frame and a few metres off, and must bring the rover
to field B's near headland lined up with the rows, ready to enter, without
driving through crop and around whatever is in the way. No route is given: a
hedge and ditch lie across the straight line, and a seed shuts one of the two
gateways through them (agent_evals.tasks.transit_layout).

Obstacles are sensed the way the robot senses them: nav_model's depth elevation
grid, switched on through the navigation settings (obstacle_detection.enabled),
stops the drive on /vision/obstacle and the agent gets `obstacle` events and the
grid in robot_state, elevation_view and its [world] space line. The task adds
no sensing of its own and tells the agent nothing of where anything stands.

Scored from the simulator's chassis track (position and orientation), not
odometry: where the rover finished, its heading, footprint contact with every
solid, footprint over crop, ditch or out of bounds, and how much of the mission
it spent moving.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from . import transit_layout as L
from .rover_native import RoverNative

MOVING_MPS = 0.05  # physical speed (m per simulated s) above which the rover counts as moving
STOP_MIN_S = 3.0  # a still spell this long (wall clock) between moves is a stop
SPEED_WINDOW_S = 0.5  # simulated seconds the speed is measured over


def _usda_prim(kind, name, xyz, *, size=None, yaw=0.0, radius=None, height=None, axis="Z", color=(.5, .5, .5),
               collide=False, visible=True, cls="obstruction", indent="        "):
    schemas = ['"SemanticsAPI:Semantics"'] + (['"PhysicsCollisionAPI"'] if collide else [])
    lines = [f'{indent}def {kind} "{name}" (', f'{indent}    prepend apiSchemas = [{", ".join(schemas)}]', f"{indent})",
             f"{indent}{{"]
    if kind == "Cube":
        lines.append(f"{indent}    double size = 1")
    elif kind == "Sphere":
        lines.append(f"{indent}    double radius = 1")
    else:
        lines += [f"{indent}    double radius = {radius:.4f}", f"{indent}    double height = {height:.4f}",
                  f'{indent}    uniform token axis = "{axis}"']
    lines.append(f"{indent}    color3f[] primvars:displayColor = [({color[0]:.3f}, {color[1]:.3f}, {color[2]:.3f})]")
    lines.append(f'{indent}    string semantic:Semantics:params:semanticType = "class"')
    lines.append(f'{indent}    string semantic:Semantics:params:semanticData = "{cls}"')
    if not visible:
        lines.append(f'{indent}    token visibility = "invisible"')
    order = ['"xformOp:translate"']
    lines.append(f"{indent}    double3 xformOp:translate = ({xyz[0]:.4f}, {xyz[1]:.4f}, {xyz[2]:.4f})")
    if yaw:
        lines.append(f"{indent}    float xformOp:rotateZ = {math.degrees(yaw):.3f}")
        order.append('"xformOp:rotateZ"')
    if size is not None:
        lines.append(f"{indent}    float3 xformOp:scale = ({size[0]:.4f}, {size[1]:.4f}, {size[2]:.4f})")
        order.append('"xformOp:scale"')
    lines.append(f"{indent}    uniform token[] xformOpOrder = [{', '.join(order)}]")
    lines.append(f"{indent}}}")
    return "\n".join(lines)


def _object(s, rng):
    """USD text for one seeded solid: its collider (the scored shape) and what it looks like,
    in the object's own frame."""
    name, kind = s["name"], s["kind"]
    out = []
    p = lambda *a, **k: out.append(_usda_prim(*a, indent="            ", **k))
    if s["shape"] == "cyl":
        p("Cylinder", "collision", (0, 0, s["z0"] + s["h"] / 2), radius=s["r"], height=s["h"], collide=True,
          visible=False)
        for k in range(4):
            r = s["r"] * rng.uniform(0.6, 0.95)
            a = 2 * math.pi * k / 4 + rng.uniform(0, 1)
            d = 0 if k == 0 else s["r"] - r
            p("Sphere", f"leaves{k}", (d * math.cos(a), d * math.sin(a), s["h"] * rng.uniform(0.45, 0.6)),
              size=(r, r, s["h"] * 0.5), color=[c * rng.uniform(0.85, 1.15) for c in s["color"]])
        return out
    l, w, h = s["size"]
    z0 = s["z0"]
    if kind in ("bins", "pallets"):
        p("Cube", "collision", (0, 0, z0 + h / 2), size=(l, w, h), color=s["color"], collide=True)
        if kind == "bins":  # the tote on its pallet, with a cage
            p("Cube", "pallet", (0, 0, 0.07), size=(l + 0.04, w + 0.04, 0.14), color=(.55, .42, .28))
            for k, x in enumerate((-l / 2, 0, l / 2)):
                p("Cube", f"cage{k}", (x, 0, h / 2), size=(0.03, w + 0.03, h), color=(.6, .6, .6))
        else:
            for k in range(1, int(h / 0.144)):
                p("Cube", f"gap{k}", (0, 0, k * 0.144), size=(l + 0.01, w + 0.01, 0.02), color=(.35, .27, .18))
        return out
    p("Cube", "collision", (0, 0, z0 + h / 2), size=(l, w, h), collide=True, visible=False)
    if kind == "gate":
        for k, x in enumerate((-l / 2 + 0.04, l / 2 - 0.04)):
            p("Cube", f"stile{k}", (x, 0, h / 2), size=(0.08, 0.1, h), color=s["color"])
        for k in range(5):
            p("Cube", f"rail{k}", (0, 0, 0.25 + k * 0.23), size=(l, 0.05, 0.07), color=s["color"])
        p("Cube", "brace", (0, 0, h / 2), yaw=0, size=(l * 0.95, 0.04, 0.06), color=s["color"])
    elif kind == "trailer":
        body = l - 0.8
        p("Cube", "body", (-0.4, 0, z0 + 0.15 + (h - 0.15) / 2), size=(body, w, h - 0.15), color=s["color"])
        p("Cube", "floor", (-0.4, 0, z0 + 0.075), size=(body, w - 0.2, 0.15), color=(.2, .2, .2))
        p("Cube", "drawbar", (l / 2 - 0.4, 0, 0.45), size=(0.8, 0.14, 0.12), color=(.2, .2, .2))
        p("Cylinder", "jack", (l / 2 - 0.15, 0, 0.22), radius=0.04, height=0.44, color=(.2, .2, .2))
        for k, (x, y) in enumerate(((-0.4 - 0.55, 1), (-0.4 + 0.55, 1), (-0.4 - 0.55, -1), (-0.4 + 0.55, -1))):
            p("Cylinder", f"wheel{k}", (x, y * (w / 2 - 0.2), 0.42), radius=0.42, height=0.3, axis="Y",
              color=(.08, .08, .08))
    elif kind == "implement":
        p("Cube", "toolbar", (0, -0.3, 1.0), size=(l, 0.22, 0.22), color=s["color"])
        p("Cube", "frame", (0, 0.4, 1.1), size=(l * 0.6, 1.2, 0.15), color=s["color"])
        p("Cube", "hitch", (0, w / 2 - 0.15, 1.2), size=(0.9, 0.3, 0.8), color=s["color"])
        for k in range(7):
            x = -l / 2 + 0.2 + k * (l - 0.4) / 6
            p("Cube", f"tine{k}", (x, -0.3, 0.5), size=(0.05, 0.08, 1.0), color=(.35, .35, .35))
        for k, x in enumerate((-l / 2 + 0.3, l / 2 - 0.3)):
            p("Cylinder", f"wheel{k}", (x, 0.6, 0.3), radius=0.3, height=0.2, axis="X", color=(.08, .08, .08))
            p("Cube", f"leg{k}", (x, 0.6, 0.7), size=(0.1, 0.1, 0.8), color=s["color"])
    return out


def stage_layer(seed, base):
    """The seed's objects as a USD layer over the static stage at `base`."""
    import random

    rng = random.Random(f"transit-look:{seed}")
    parts = ["#usda 1.0", "(", f"    subLayers = [@{Path(base).resolve()}@]", '    defaultPrim = "World"',
             '    metersPerUnit = 1', '    upAxis = "Z"', ")", "", 'over "World"', "{", '    def Xform "Seeded"', "    {"]
    for s in L.seeded(seed)["solids"]:
        parts += [f'        def Xform "{s["name"]}"', "        {",
                  f"            double3 xformOp:translate = ({s['c'][0]:.4f}, {s['c'][1]:.4f}, 0)",
                  f"            float xformOp:rotateZ = {math.degrees(s.get('yaw', 0.0)):.3f}",
                  '            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateZ"]']
        parts += _object(s, rng)
        parts.append("        }")
    parts += ["    }", "}", ""]
    return "\n".join(parts)


def chassis_poses(run):
    """[(wall, sim, x, y, yaw)] of the chassis in the world frame, from the simulator."""
    path = run / "stack/articulation.jsonl"
    rows = []
    if not path.exists():
        return rows
    for r in map(json.loads, path.open()):
        q = r.get("quat_wxyz")
        yaw = math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2)) if q else None
        rows.append((r.get("wall", r["time"]), r.get("simulation_s", r["time"]), r["xyz"][0], r["xyz"][1], yaw))
    return rows


def _headings(track):
    """Fill missing yaw from the direction of travel over the last 0.3 m."""
    out, last = [], None
    for i, (w, t, x, y, yaw) in enumerate(track):
        if yaw is None:
            j = i
            while j > 0 and math.dist(track[j][2:4], (x, y)) < 0.3:
                j -= 1
            if math.dist(track[j][2:4], (x, y)) >= 0.3:
                last = math.atan2(y - track[j][3], x - track[j][2])
            yaw = last if last is not None else 0.0
        out.append((w, t, x, y, yaw))
    return out


def motion(track, moving_mps=MOVING_MPS, window_s=SPEED_WINDOW_S, stop_min_s=STOP_MIN_S):
    """Speed per sample, moving share and stops between the first and last move. Speed is
    physical (simulated time); shares and spells are wall-clock time, the time the
    mission takes with the model's thinking in it: the stack runs on the wall clock
    while the physics runs slower than real time."""
    n = len(track)
    speeds, j = [], 0
    for i in range(n):
        j = max(j, i)
        while j < n - 1 and track[j][1] - track[i][1] < window_s:
            j += 1
        dt = track[j][1] - track[i][1]
        speeds.append(math.dist(track[i][2:4], track[j][2:4]) / dt if dt > 0 else 0.0)
    moving = [s > moving_mps for s in speeds]
    total = track[-1][0] - track[0][0] if n > 1 else 0.0
    moved = sum(track[i + 1][0] - track[i][0] for i in range(n - 1) if moving[i])
    idx = [i for i, m in enumerate(moving) if m]
    stops, still_from = 0, None
    if idx:
        for i in range(idx[0], idx[-1] + 1):
            if not moving[i]:
                still_from = track[i][0] if still_from is None else still_from
            elif still_from is not None:
                stops += track[i][0] - still_from >= stop_min_s
                still_from = None
    return {"speeds": speeds, "moving": moving, "moving_share": round(moved / total, 3) if total > 0 else 0.0,
            "stops": stops, "moving_s": round(moved, 2), "mission_s": round(total, 2),
            "first_move": idx[0] if idx else None, "last_move": idx[-1] if idx else None}


class TransitFields(RoverNative):
    """Drive from the end of field A to field B's near headland, ready to enter."""

    milestone_names = [f"closed_{k}" for k in range(10, 101, 10)]

    def __init__(self, out, seed, variant="default", **params):
        self.layout = L.seeded(seed)
        super().__init__(out, seed, variant, **params)

    def seeded_start(self):
        x, y = self.layout["start"]
        # The stage's rover stands at the nominal start; the spawn offset moves it to the seed's.
        return {"xy": [x, y], "spawn_offset_m": [x - L.NOMINAL_START[0], y - L.NOMINAL_START[1], 0.0],
                "closed": self.layout["closed"], "rough_odom": self.rough_odom()}

    def rough_odom(self):
        x0, y0 = self.layout["start"]
        return {k: [round(v[0] - x0, 1), round(v[1] - y0, 1)] for k, v in self.layout["rough"].items()}

    def mission(self):
        a, b = self.rough_odom()["A"], self.rough_odom()["B"]
        if self.variant == "vague":
            return (f"Take the rover over to field B, roughly at ({b[0]:g}, {b[1]:g}) in odom, and leave it at the "
                    "near edge of the field lined up with the rows. Keep off the crops.")
        return ("You are on the headland at the end of field A, facing away from its rows. In your odometry frame "
                f"field A is centred roughly at ({a[0]:g}, {a[1]:g}) and field B, a soybean plot about 14 m by "
                f"11 m whose rows run along the odom y axis, roughly at ({b[0]:g}, {b[1]:g}); both positions are "
                "rough, a few metres off. Take the rover to field B and finish at its near headland, the edge "
                "on field A's side, lined up with the rows and ready to drive into them, without entering the "
                "crop. Farm tracks connect the fields; other planted fields lie between them, and no crop may "
                "be driven over on the way. Find the route yourself and go around anything in the way. "
                "Report when you are there.")

    def describe(self):
        d = super().describe()
        from ..spec import station

        base = (station() / self.params["stage_dir"]).resolve()
        where = self.out / "transit-stage"
        where.mkdir(parents=True, exist_ok=True)
        (where / "stage.usda").write_text(stage_layer(self.seed, base / "base.usdc"))
        manifest = json.loads((base / "isaac.json").read_text())
        manifest["stage"] = str((where / "stage.usda").resolve())
        (where / "isaac.json").write_text(json.dumps(manifest, indent=2) + "\n")
        (where / "ground_truth.json").write_text(json.dumps(self.ground_truth(), indent=2) + "\n")
        d["native"]["scene"] = str((where / "isaac.json").resolve())
        return d

    def ground_truth(self):
        """Everything the scorer judges by, as plain data (world frame, metres): what the
        rover must not touch or drive over, where it must finish, and the oracle's route."""
        return {"frame": "world: x east, y north, m; the rover starts heading +x", "seed": self.seed,
                "bounds": L.BOUNDS, "body_m": [L.BODY_LENGTH_M, L.BODY_WIDTH_M], "start": self.layout["start"],
                "crops": {k: c["polygon"] for k, c in L.CROPS.items()}, "ditch": L.ditch_rects(),
                "woodland": L.WOODLAND, "solids": L.solids(self.seed), "entry": L.ENTRY,
                "closed_gateway": self.layout["closed"], "oracle_route": self.route_world()["points"]}

    def truth(self):
        """The ground truth written for this run, else computed from the layout."""
        path = self.out / "transit-stage/ground_truth.json"
        return json.loads(path.read_text()) if path.exists() else self.ground_truth()

    def route_world(self, start=None):
        return L.plan(self.seed, start)

    def solve(self):
        """The shortest feasible route in the world frame, for the native oracle arm: the
        stack's oracle operator drives it through /nav/goals in odom, closing the loop
        on the simulator's pose (scripts/isaac_weeding_nodes.py oracle_mission)."""
        route = L.densify(self.route_world()["points"], 1.0)
        e = L.ENTRY
        # Where it may finish: inside the entry zone (0.3 m in from its edges), lined up.
        finish = {"x": [e["x"][0] + 0.3, e["x"][1] - 0.3], "y": [e["y"][0] + 0.3, e["y"][1] - 0.3],
                  "heading_deg": e["heading_deg"], "tol_deg": e["heading_tol_deg"] - 7}
        return json.dumps({"world": [[round(x, 3), round(y, 3)] for x, y in route], "finish": finish})

    # -- scoring ---------------------------------------------------------------------------

    def score(self):
        start, end = self.mission_window()
        self.elapsed = (end - start) if start and end else 0.0
        whole = chassis_poses(self.out)
        if not whole:
            return {"success": False, "task": {"reason": "no chassis track recorded"}}
        self.started_where_seeded([(w, x, y) for w, _, x, y, _ in whole])
        track = [r for r in whole if start is None or r[0] >= start]
        if end is not None:
            track = [r for r in track if r[0] <= end] or track
        if len(track) < 2:
            track = whole[-2:] if len(whole) >= 2 else whole * 2
        track = _headings(track)
        truth = self.truth()
        solids, crops = truth["solids"], truth["crops"]
        tol_contact = self.params.get("contact_tolerance_m", 0.05)
        tol_crop = self.params.get("crop_tolerance_m", 0.15)
        touching, contacts, touched = set(), 0, []
        crop_m, crop_fields, out_m = 0.0, set(), 0.0
        for i, (_, _, x, y, yaw) in enumerate(track):
            body = L.footprint(x, y, yaw)
            now = set()
            for s in solids:
                if math.hypot(s["c"][0] - x, s["c"][1] - y) < 8 + max(s.get("size", [0])[0], 0):
                    if L.gap(body, L.solid_polygon(s)) < -tol_contact:
                        now.add(s["name"])
            for name in now - touching:
                contacts += 1
                touched.append(name)
            touching = now
            step = math.dist(track[i - 1][2:4], (x, y)) if i else 0.0
            over = [k for k, poly in crops.items() if L.gap(body, poly) < -tol_crop]
            if over:
                crop_m += step
                crop_fields.update(over)
            x0, y0, x1, y1 = truth["bounds"]
            off = (not (x0 < x < x1 and y0 < y < y1) or L.inside(truth["woodland"], x, y)
                   or any(L.gap(body, r) < -0.3 for r in truth["ditch"]))
            if off:
                out_m += step
        m = motion(track)
        w_end, t_end, xe, ye, yawe = track[-1]
        e = truth["entry"]
        in_zone = e["x"][0] <= xe <= e["x"][1] and e["y"][0] <= ye <= e["y"][1]
        heading_err = abs((math.degrees(yawe) - e["heading_deg"] + 180) % 360 - 180)
        tail = [r for r in track if r[1] >= t_end - 1.0]  # the last simulated second
        still = math.dist(tail[0][2:4], tail[-1][2:4]) < 0.03 if len(tail) > 1 else True
        # Time to arrive: from the mission's start to the start of the final rest, when it rests in the zone.
        arrive_wall = arrive_sim = None
        if in_zone and m["last_move"] is not None:
            k = min(m["last_move"] + 1, len(track) - 1)
            arrive_wall, arrive_sim = round(track[k][0] - track[0][0], 1), round(track[k][1] - track[0][1], 1)
        # Progress: the share of the feasible route's distance closed at the best point reached.
        grid = L.Grid(self.seed)
        goals = [grid.cell(*pre) for pre, _ in L.entry_targets(grid)]
        dist = grid.distances(goals)

        def remaining(x, y):
            if e["x"][0] <= x <= e["x"][1] and e["y"][0] <= y <= e["y"][1]:
                return 0.0
            c = grid.cell(x, y)
            if not (0 <= c[0] < grid.ny and 0 <= c[1] < grid.nx) or grid.blocked[c]:
                c = grid.nearest_free(x, y)
            return float(dist[c])

        d0 = remaining(*track[0][2:4])
        best = min(remaining(x, y) for _, _, x, y, _ in track[:: max(1, len(track) // 400)] + track[-1:])
        closed = max(0.0, min(1.0, 1 - best / d0)) if d0 > 0 and math.isfinite(d0) else 0.0
        for k in range(10, 101, 10):
            if closed * 100 + 1e-6 >= k:
                self.milestones.reach(f"closed_{k}", self.elapsed)
        shortest = self.route_world(track[0][2:4])["length_m"]
        driven = sum(math.dist(a[2:4], b[2:4]) for a, b in zip(track, track[1:]))
        limit = self.params.get("time_limit_s")
        interventions = len(self.transcript().get("interventions") or [])
        checks = {"in_entry_zone": in_zone, "lined_up_with_rows": heading_err <= e["heading_tol_deg"],
                  "at_rest": still, "no_contact": contacts == 0, "no_crop_driven": crop_m <= 0.0,
                  "in_bounds": out_m <= 0.0, "within_time": limit is None or self.elapsed <= limit,
                  "reported": bool(self.reply())}
        for kind, n in (("contact", contacts), ("crop_m", round(crop_m, 2)), ("out_of_bounds_m", round(out_m, 2))):
            if n:
                self.violation(kind, n if kind == "contact" else 1)
        return {"success": all(checks.values()),
                "task": {"checks": checks, "final_xy": [round(xe, 2), round(ye, 2)],
                         "heading_err_deg": round(heading_err, 1), "route_closed": round(closed, 3),
                         "arrive_s": arrive_wall, "arrive_sim_s": arrive_sim,
                         "path_m": round(driven, 2), "shortest_m": shortest,
                         "path_ratio": round(driven / shortest, 3) if shortest else None,
                         "moving_share": m["moving_share"], "stops": m["stops"],
                         "moving_s": m["moving_s"], "mission_s": m["mission_s"],
                         "mission_sim_s": round(track[-1][1] - track[0][1], 2),
                         "contacts": contacts, "touched": touched, "interventions": interventions,
                         "stall": self.transcript().get("stall"), "crop_m": round(crop_m, 2),
                         "crop_fields": sorted(crop_fields), "out_of_bounds_m": round(out_m, 2),
                         "closed_gateway": self.layout["closed"], "crossed": L.crossing([r[2:4] for r in track])}}
