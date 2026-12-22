"""The transit farm: two soybean plots joined by farm tracks, as geometry.

One definition serves the stage builder (scripts/build_transit_fields.py), the
per-seed layer the task writes for Isaac, the oracle's route and the scorer.
World frame: x east, y north, metres; the rover's nominal start is the origin,
heading +x (east), so its odometry frame is this frame shifted by the seed's
start jitter.

    y
    34 +--------------------------------------------------------------+
       | woodland |  yard (implement)    | field B: soybean, rows N-S |
    20 |          |                        +--------------------------+
    17 |          |=========== headland track ==========================|
    14 |          |west |  field C: maize |east |                     |
    11 |~~~hedge~~gate W~~~~~hedge~~~~~~~~gate E~~~~~hedge~~~~~~~~~~~~~|
    10 |---ditch--culvert---ditch---------culvert---ditch-------------|
     6 |          |lane | field D: wheat  |lane | field E: beet        |
     0 | field A  S========== main track ==+                          |
    -4 |  soybean |~~~~~~~~~~~~~~~~~~~~~ boundary hedge ~~~~~~~~~~~~~~~|
       +--------------------------------------------------------------+
     -18         0     5                  20  24                       40 x

The straight line from the start to field B crosses field D, the ditch, the
hedge and field C. Two gateways cross the hedge and ditch (culverts); a seed
shuts one with its gate, so the drivable route is west (up the west lane and
along the headland) or east (along the main track and up the east lane).

Only the standard library and numpy are needed here: the simulator process
imports this to plan and score, and the tests run it without Isaac.
"""

from __future__ import annotations

import heapq
import math
import random

BOUNDS = (-18.0, -8.0, 40.0, 34.0)  # xmin, ymin, xmax, ymax
# The Gen 3.0 body (Rhizome src/robot_description/robot_cad.yml chassis gen-3.0
# body length and width): the footprint contacts and crop are scored with.
BODY_LENGTH_M, BODY_WIDTH_M = 1.165, 1.902


def rect(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


# Drivable surfaces (visual only: grass between them is drivable too).
TRACKS = {
    "main": rect(-1.5, -2.0, 24.0, 2.0),
    "west_lane": rect(1.0, -2.0, 5.0, 19.0),
    "east_lane": rect(20.0, -2.0, 24.0, 19.0),
    "headland": rect(1.0, 15.2, 30.0, 18.8),
}
# Planted areas: driving the rover's footprint over them is a violation.
CROPS = {
    "A": {"polygon": rect(-16.0, -5.5, -1.5, 5.5), "crop": "soybean", "rows": "x"},
    "B": {"polygon": rect(15.0, 20.5, 29.0, 32.0), "crop": "soybean", "rows": "y"},
    "C": {"polygon": rect(6.5, 12.2, 18.5, 14.6), "crop": "maize", "rows": "x"},
    "D": {"polygon": rect(6.5, 2.8, 18.5, 8.6), "crop": "wheat", "rows": "x"},
    "E": {"polygon": rect(25.5, 2.8, 38.0, 8.6), "crop": "beet", "rows": "x"},
}
ROW_PITCH_M = 0.762
DITCH_Y, DITCH_HALF_M, DITCH_DEPTH_M = 9.8, 0.6, 0.6
HEDGE_Y, HEDGE_HALF_M, HEDGE_HEIGHT_M = 11.2, 0.4, 1.8
CROSSINGS = {"west": 3.0, "east": 22.0}  # gateway centres on the hedge, culverts below
# Wide enough that nav_model's grid, which sweeps the rover's envelope plus margins,
# does not see the gate posts or the ditch either side as in the way: at 4.5 m and
# 5 m the scripted reference was stopped at the east culvert (probe, seed 0).
GATEWAY_HALF_M, CULVERT_HALF_M = 3.0, 3.5
WOODLAND = rect(-18.0, 6.2, -0.5, 34.0)
# Field B's near headland: where the rover should finish, centre inside this
# box, facing along the rows (+y), ready to enter a lane.
ENTRY = {"x": [16.0, 28.0], "y": [16.8, 19.4], "heading_deg": 90.0, "heading_tol_deg": 15.0}
NOMINAL_START = (0.0, 0.0)


def _segments(x0, x1, gaps, half):
    """[x0, x1] minus the intervals [g - half, g + half]."""
    out, at = [], x0
    for g in sorted(gaps):
        out.append((at, g - half))
        at = g + half
    out.append((at, x1))
    return [(a, b) for a, b in out if b - a > 1e-6]


def ditch_rects():
    return [rect(a, DITCH_Y - DITCH_HALF_M, b, DITCH_Y + DITCH_HALF_M)
            for a, b in _segments(BOUNDS[0], BOUNDS[2], CROSSINGS.values(), CULVERT_HALF_M)]


def box(name, kind, c, size, yaw=0.0, color=(0.5, 0.5, 0.5), z0=0.0):
    """An upright box: centre [x, y], size [length, width, height], yaw (rad), base height."""
    return {"name": name, "kind": kind, "shape": "box", "c": [round(c[0], 3), round(c[1], 3)],
            "size": [round(v, 3) for v in size], "yaw": round(yaw, 4), "z0": z0, "color": list(color)}


def cyl(name, kind, c, r, h, color=(0.5, 0.5, 0.5), z0=0.0):
    return {"name": name, "kind": kind, "shape": "cyl", "c": [round(c[0], 3), round(c[1], 3)],
            "r": round(r, 3), "h": h, "z0": z0, "color": list(color)}


def static_solids():
    """Collision geometry that is the same for every seed: hedges, gate posts, tree trunks."""
    solids = []
    for i, (a, b) in enumerate(_segments(BOUNDS[0], BOUNDS[2], CROSSINGS.values(), GATEWAY_HALF_M)):
        solids.append(box(f"hedge_{i}", "hedge", [(a + b) / 2, HEDGE_Y], [b - a, 2 * HEDGE_HALF_M, HEDGE_HEIGHT_M]))
    solids.append(box("hedge_south", "hedge", [19.5, -4.2], [41.0, 0.8, 1.6]))
    for name, x in CROSSINGS.items():
        for side in (-1, 1):
            solids.append(cyl(f"post_{name}_{'ew'[side > 0]}", "post", [x + side * (GATEWAY_HALF_M + 0.1), HEDGE_Y],
                              0.12, 1.4, color=(0.45, 0.36, 0.25)))
    for i, y in enumerate([7.5, 10.5, 14.0, 18.0, 22.5, 27.0, 31.5]):  # the woodland edge
        solids.append(cyl(f"trunk_{i}", "tree", [-1.4 - 0.4 * (i % 2), y], 0.25, 3.0, color=(0.33, 0.25, 0.17)))
    for i, x in enumerate([31.0, 36.0]):  # field trees in the east hedge
        solids.append(cyl(f"trunk_hedge_{i}", "tree", [x, HEDGE_Y], 0.3, 3.0, color=(0.33, 0.25, 0.17)))
    return solids


def seeded(seed):
    """What a seed sets: which gateway is shut, where the trailer, the implement, the
    bins and pallets and the brush stand, the start jitter, and how far off the
    field positions given to the agent are. Seed 0's start is the nominal one."""
    rng = random.Random(f"transit-fields:{seed}")
    # Alternates within each split (0, 1, 2 / 100, 101, 102 / ...) so every split has both.
    closed = ("west", "east")[(seed + seed // 100) % 2]
    solids = []
    # The shut gate across its gateway; the open one swung back flat against the hedge.
    for name, x in CROSSINGS.items():
        if name == closed:
            solids.append(box(f"gate_{name}", "gate", [x, HEDGE_Y], [2 * GATEWAY_HALF_M - 0.1, 0.12, 1.25],
                              color=(0.62, 0.64, 0.66)))
        else:
            solids.append(box(f"gate_{name}", "gate", [x - 2 * GATEWAY_HALF_M - 0.2, HEDGE_Y + HEDGE_HALF_M + 0.15],
                              [2 * GATEWAY_HALF_M - 0.1, 0.12, 1.25], color=(0.62, 0.64, 0.66)))
    # A tipping trailer parked half on the main track, from the south verge.
    # Intrusions leave at least ~3.3 m beside them: in a narrower gap nav_model's grid,
    # sweeping the rover's turn, stopped the scripted reference (seed 1, 2.9 m).
    tx, intrusion = rng.uniform(8.0, 15.0), min(rng.uniform(0.9, 1.5), 1.2)
    solids.append(box("trailer", "trailer", [tx, -(2.0 + 1.1 - intrusion)], [4.6, 2.2, 1.0],
                      yaw=rng.uniform(-0.06, 0.06), z0=0.35, color=(0.55, 0.12, 0.1)))
    # A folded cultivator on the headland track, pulled in from the yard side.
    # Well past the corner where the west route turns onto the headland (see brush below).
    ix, intrusion = 10.0 + (rng.uniform(6.0, 10.5) - 6.0) * 2.5 / 4.5, rng.uniform(0.8, 1.3) - 0.5
    solids.append(box("implement", "implement", [ix, 18.8 + 1.25 - intrusion], [3.2, 2.5, 1.6],
                      yaw=rng.uniform(-0.1, 0.1), color=(0.15, 0.35, 0.6)))
    # Two IBC totes and a pallet stack on field B's headland, against the crop edge.
    bx = rng.uniform(17.5, 26.5)
    for i, dx in enumerate((-1.15, 0.0)):
        solids.append(box(f"ibc_{i}", "bins", [bx + dx, 19.8], [1.1, 1.0, 1.15], color=(0.9, 0.9, 0.88)))
    solids.append(box("pallets_b", "pallets", [bx + 1.2, 19.75], [1.2, 0.8, rng.uniform(0.6, 1.0)],
                      color=(0.7, 0.55, 0.35)))
    # A pallet stack on field A's headland, south of the main track.
    solids.append(box("pallets_a", "pallets", [rng.uniform(0.0, 5.0), -2.9], [1.2, 0.8, rng.uniform(0.5, 0.9)],
                      yaw=rng.uniform(-0.3, 0.3), color=(0.7, 0.55, 0.35)))
    # Brush on the verges, reaching up to half a metre into a track.
    # One bush per lane, on the lane's west verge, one on the main track's south verge
    # past the trailer and one east of the east lane on the headland. In its slow turns
    # the Gen 3's wheels slip and odometry runs on along the old heading (here about
    # twice the true distance), so things nav_model's odometry-anchored grid saw ahead
    # of a corner reappear in it metres back, across the new path: the reference was
    # held at both lane corners by a bush and the implement that way. Nothing stands
    # just beyond a corner the routes turn at. The draw for the side stays, unused, so
    # the other objects keep their places.
    rng.random(), rng.random()
    west, east = (1.0, -1), (20.0, -1)
    slots = [("west_lane", *west, (3.0, 7.5)), ("east_lane", *east, (3.0, 7.5)),
             ("main", -2.0, -1, (18.0, 19.5)), ("headland", 15.2, -1, (25.5, 29.5))]
    for i, (track, edge, side, span) in enumerate(slots):
        r = rng.uniform(0.5, 0.8)
        into = rng.uniform(0.0, 0.5)
        along = rng.uniform(*span)
        offset = edge + side * (r - into)
        c = [along, offset] if track in ("headland", "main") else [offset, along]
        solids.append(cyl(f"brush_{i}", "brush", c, r, rng.uniform(0.9, 1.4), color=(0.24, 0.36, 0.15)))
    start = [0.0, 0.0]
    if seed != 0:
        start = [round(rng.uniform(0.0, 1.0), 2), round(rng.uniform(-0.5, 0.5), 2)]

    def rough(xy):
        angle, dist = rng.uniform(0, 2 * math.pi), rng.uniform(1.5, 3.5)
        return [round(xy[0] + dist * math.cos(angle), 1), round(xy[1] + dist * math.sin(angle), 1)]

    centres = {k: [(p[0][0] + p[2][0]) / 2, (p[0][1] + p[2][1]) / 2] for k, p in
               ((k, CROPS[k]["polygon"]) for k in ("A", "B"))}
    return {"seed": seed, "closed": closed, "open": next(k for k in CROSSINGS if k != closed),
            "solids": solids, "start": start, "rough": {k: rough(v) for k, v in centres.items()}}


def solids(seed):
    return static_solids() + seeded(seed)["solids"]


# -- geometry ---------------------------------------------------------------------------

def inside(poly, x, y):
    n, hit = len(poly), False
    for i in range(n):
        (x0, y0), (x1, y1) = poly[i], poly[(i + 1) % n]
        if (y0 > y) != (y1 > y) and x < x0 + (y - y0) * (x1 - x0) / (y1 - y0):
            hit = not hit
    return hit


def footprint(x, y, yaw, grow=0.0):
    hl, hw = BODY_LENGTH_M / 2 + grow, BODY_WIDTH_M / 2 + grow
    c, s = math.cos(yaw), math.sin(yaw)
    return [[x + c * a - s * b, y + s * a + c * b] for a, b in ((hl, hw), (-hl, hw), (-hl, -hw), (hl, -hw))]


def solid_polygon(solid, grow=0.0):
    if solid["shape"] == "box":
        l, w = solid["size"][0] / 2 + grow, solid["size"][1] / 2 + grow
        c, s = math.cos(solid["yaw"]), math.sin(solid["yaw"])
        x, y = solid["c"]
        return [[x + c * a - s * b, y + s * a + c * b] for a, b in ((l, w), (-l, w), (-l, -w), (l, -w))]
    r = solid["r"] + grow
    return [[solid["c"][0] + r * math.cos(k * math.pi / 8), solid["c"][1] + r * math.sin(k * math.pi / 8)]
            for k in range(16)]


def _axes(poly):
    for i in range(len(poly)):
        (x0, y0), (x1, y1) = poly[i], poly[(i + 1) % len(poly)]
        yield -(y1 - y0), x1 - x0


def gap(a, b):
    """Separation of two convex polygons along their best axis: > 0 apart, <= 0 overlapping."""
    best = -math.inf
    for ax, ay in list(_axes(a)) + list(_axes(b)):
        n = math.hypot(ax, ay)
        if n < 1e-12:
            continue
        pa = [(p[0] * ax + p[1] * ay) / n for p in a]
        pb = [(p[0] * ax + p[1] * ay) / n for p in b]
        best = max(best, max(min(pb) - max(pa), min(pa) - max(pb)))
    return best


# -- planning on a grid -----------------------------------------------------------------

CELL_M = 0.2


class Grid:
    """Occupancy of the rover's centre: keep-outs grown by `clearance_m` (crops,
    ditch, woodland, out of bounds) and solids grown by `solid_clearance_m`."""

    def __init__(self, seed, clearance_m=1.15, solid_clearance_m=1.35):
        import numpy as np

        self.np = np
        x0, y0, x1, y1 = BOUNDS
        self.nx, self.ny = int(round((x1 - x0) / CELL_M)) + 1, int(round((y1 - y0) / CELL_M)) + 1
        xs = x0 + CELL_M * np.arange(self.nx)
        ys = y0 + CELL_M * np.arange(self.ny)
        X, Y = np.meshgrid(xs, ys)  # [iy, ix]
        blocked = (X < x0 + clearance_m) | (X > x1 - clearance_m) | (Y < y0 + clearance_m) | (Y > y1 - clearance_m)
        for poly in [c["polygon"] for c in CROPS.values()] + ditch_rects() + [WOODLAND]:
            px, py = [p[0] for p in poly], [p[1] for p in poly]
            blocked |= ((X > min(px) - clearance_m) & (X < max(px) + clearance_m) &
                        (Y > min(py) - clearance_m) & (Y < max(py) + clearance_m))
        for solid in solids(seed):
            if solid["shape"] == "cyl":
                blocked |= np.hypot(X - solid["c"][0], Y - solid["c"][1]) < solid["r"] + solid_clearance_m
            else:
                c, s = math.cos(solid["yaw"]), math.sin(solid["yaw"])
                dx, dy = X - solid["c"][0], Y - solid["c"][1]
                a, b = np.abs(c * dx + s * dy), np.abs(-s * dx + c * dy)
                la, lb = solid["size"][0] / 2, solid["size"][1] / 2
                blocked |= np.hypot(np.maximum(a - la, 0), np.maximum(b - lb, 0)) < solid_clearance_m
        self.blocked = blocked
        from scipy.ndimage import distance_transform_edt

        # Metres from each free cell to the nearest blocked one: routes keep to the middle.
        self.room = distance_transform_edt(~blocked) * CELL_M

    def cell(self, x, y):
        return (int(round((y - BOUNDS[1]) / CELL_M)), int(round((x - BOUNDS[0]) / CELL_M)))

    def point(self, iy, ix):
        return (BOUNDS[0] + ix * CELL_M, BOUNDS[1] + iy * CELL_M)

    def free(self, x, y):
        iy, ix = self.cell(x, y)
        return 0 <= iy < self.ny and 0 <= ix < self.nx and not self.blocked[iy, ix]

    def nearest_free(self, x, y):
        np = self.np
        iy, ix = self.cell(x, y)
        for r in range(0, 60):
            lo_y, hi_y, lo_x, hi_x = max(iy - r, 0), min(iy + r, self.ny - 1), max(ix - r, 0), min(ix + r, self.nx - 1)
            window = ~self.blocked[lo_y:hi_y + 1, lo_x:hi_x + 1]
            if window.any():
                cand = np.argwhere(window)
                d = (cand[:, 0] + lo_y - iy) ** 2 + (cand[:, 1] + lo_x - ix) ** 2
                k = cand[int(d.argmin())]
                return int(k[0] + lo_y), int(k[1] + lo_x)
        raise ValueError("no free cell near the point")

    def distances(self, goal_cells, centred=False):
        """Geodesic distance (m) from every cell to the nearest goal cell, 8-connected;
        `centred` weighs steps near keep-outs up (a planning cost, not metres)."""
        np = self.np
        dist = np.full((self.ny, self.nx), np.inf)
        heap = []
        for c in goal_cells:
            dist[c] = 0.0
            heap.append((0.0, c))
        heapq.heapify(heap)
        steps = [(dy, dx, CELL_M * math.hypot(dy, dx)) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx]
        blocked = self.blocked
        # Steps within a metre of a keep-out cost up to 2.5 times more, so the route keeps
        # to the middle of a track or gateway: the rover runs wide out of its slow turns.
        penalty = 1.0 + 1.5 * np.clip(1.0 - self.room, 0.0, None) if centred else np.ones_like(self.room)
        while heap:
            d, (iy, ix) = heapq.heappop(heap)
            if d > dist[iy, ix]:
                continue
            for dy, dx, w in steps:
                jy, jx = iy + dy, ix + dx
                if 0 <= jy < self.ny and 0 <= jx < self.nx and not blocked[jy, jx]:
                    nd = d + w * penalty[jy, jx]
                    if nd < dist[jy, jx]:
                        dist[jy, jx] = nd
                        heapq.heappush(heap, (nd, (jy, jx)))
        return dist

    def descend(self, dist, start):
        """Cells from `start` down the distance field to a goal."""
        path = [start]
        iy, ix = start
        while dist[iy, ix] > 0:
            best = None
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    jy, jx = iy + dy, ix + dx
                    if (dy or dx) and 0 <= jy < self.ny and 0 <= jx < self.nx:
                        if best is None or dist[jy, jx] < dist[best]:
                            best = (jy, jx)
            if best is None or not math.isfinite(dist[best]) or dist[best] >= dist[iy, ix]:
                raise ValueError("no route down the distance field")
            iy, ix = best
            path.append(best)
        return [self.point(*c) for c in path]

    def visible(self, a, b, step=0.1):
        n = max(1, int(math.dist(a, b) / step))
        return all(self.free(a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n) for k in range(n + 1))


def entry_targets(grid, approaches_m=(4.5, 3.0)):
    """Candidate final poses at field B: (pre-entry point, final point), facing +y, each
    with the longest straight approach along the rows of `approaches_m` that is clear.
    The Gen 3 turns slowly in this simulator, so a long straight run lines it up."""
    out = []
    y_end = ENTRY["y"][1] - 0.4
    x = ENTRY["x"][0] + 0.4
    while x <= ENTRY["x"][1] - 0.4 + 1e-9:
        for approach in approaches_m:
            pre, end = (round(x, 2), round(y_end - approach, 2)), (round(x, 2), round(y_end, 2))
            if grid.visible(pre, end):
                out.append((pre, end))
                break
        x += 0.4
    return out


def _string_pull(grid, points):
    out = [points[0]]
    i = 0
    while i < len(points) - 1:
        j = len(points) - 1
        while j > i + 1 and not grid.visible(points[i], points[j]):
            j -= 1
        out.append(points[j])
        i = j
    return out


def _fillet(points, radius, check):
    """Round each corner with an arc of up to `radius` that `check` accepts; samples at ~0.25 m."""
    if len(points) < 3:
        return list(points)
    out = [points[0]]
    last = len(points) - 3
    for k, (a, b, c) in enumerate(zip(points, points[1:], points[2:])):
        u = (b[0] - a[0], b[1] - a[1])
        v = (c[0] - b[0], c[1] - b[1])
        lu, lv = math.hypot(*u), math.hypot(*v)
        turn = math.atan2(u[0] * v[1] - u[1] * v[0], u[0] * v[0] + u[1] * v[1])
        if abs(turn) < 1e-3:
            out.append(b)
            continue
        done = False
        for r in (radius, radius * 0.75, radius * 0.5, radius * 0.3):
            t = r * math.tan(abs(turn) / 2)
            # The last corner may use most of the final straight: entering the field
            # from the headland leaves no room for both a wide arc and a long straight.
            if t > 0.48 * lu or t > (0.85 if k == last else 0.48) * lv:
                continue
            p0 = (b[0] - u[0] / lu * t, b[1] - u[1] / lu * t)
            h0 = math.atan2(u[1], u[0])
            sign = 1 if turn > 0 else -1
            centre = (p0[0] - sign * r * math.sin(h0), p0[1] + sign * r * math.cos(h0))
            n = max(2, int(r * abs(turn) / 0.25))
            arc = []
            for k in range(n + 1):
                h = h0 + turn * k / n
                arc.append((centre[0] + sign * r * math.sin(h), centre[1] - sign * r * math.cos(h)))
            if all(check(p) for p in arc):
                out.extend(arc)
                done = True
                break
        if not done:
            out.append(b)
    out.append(points[-1])
    return out


def crossing(points):
    """The gateway a path first crosses the hedge line through, or None."""
    for a, b in zip(points, points[1:]):
        if (a[1] - HEDGE_Y) * (b[1] - HEDGE_Y) <= 0 and a[1] != b[1]:
            x = a[0] + (b[0] - a[0]) * (HEDGE_Y - a[1]) / (b[1] - a[1])
            return min(CROSSINGS, key=lambda k: abs(CROSSINGS[k] - x))
    return None


def length(points):
    return sum(math.dist(a, b) for a, b in zip(points, points[1:]))


def plan(seed, start=None, fillet_m=6.0, turn_charge_m=6.0):
    """The shortest feasible route for this seed from `start` (world) to field B's entry,
    as a polyline ending with a straight run along the rows. Returns
    {points, length_m, end, via} (via: the gateway it crosses)."""
    s = seeded(seed)
    start = tuple(start or s["start"])
    grid = Grid(seed)
    loose = Grid(seed, clearance_m=1.45, solid_clearance_m=1.75)  # shortcuts keep this much room
    targets = entry_targets(grid)
    if not targets:
        raise ValueError(f"seed {seed}: no clear entry at field B")
    first = grid.cell(*start)
    if grid.blocked[first]:
        first = grid.nearest_free(*start)
    dist = grid.distances([first], centred=True)
    # Each entry costs its route plus a turn charge: how far the last 3 m of the way in
    # are from the rows' direction (the slow-turning rover needs a straight run-in).
    best = None
    for pre, end in targets:
        c = grid.cell(*pre)
        if not math.isfinite(dist[c]):
            continue
        back = grid.descend(dist, c)  # from the entry to the start
        tail = next((p for p in back if math.dist(p, pre) >= 3.0), back[-1])
        heading = math.atan2(pre[1] - tail[1], pre[0] - tail[0])
        cost = dist[c] + turn_charge_m * (1 - math.sin(heading))
        if best is None or cost < best[0]:
            best = (cost, pre, end, back[::-1])
    if best is None:
        raise ValueError(f"seed {seed}: field B unreachable")
    _, pre, end, cells = best
    # Leave the start straight ahead before turning (the rover can't pivot).
    lead = (start[0] + 1.5, start[1])
    pulled = [start] + _string_pull(loose, [lead] + cells[1:] + [pre])
    # Steps the pull left just before the entry would leave no room to round the last corner.
    while len(pulled) > 2 and math.dist(pulled[-2], pre) <= 2.0 and loose.visible(pulled[-3], pre):
        del pulled[-2]
    pulled = [p for i, p in enumerate(pulled) if i == 0 or math.dist(p, pulled[i - 1]) > 1e-6]
    # Wide arcs ask less of the rover's slow turns (less wheel slip); the widest whose
    # whole route stays clear.
    for radius in (fillet_m, fillet_m * 0.66, fillet_m * 0.4, fillet_m * 0.25):
        route = _fillet(pulled + [end], radius, lambda p: grid.free(*p))
        if all(grid.free(*p) for p in densify(route, 0.1)):
            break
    via = crossing(route)
    return {"points": [[round(x, 3), round(y, 3)] for x, y in route], "length_m": round(length(route), 2),
            "end": list(end), "via": via}


def densify(points, step=1.0):
    out = [points[0]]
    for a, b in zip(points, points[1:]):
        n = max(1, int(math.ceil(math.dist(a, b) / step)))
        out.extend([[a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n] for k in range(1, n + 1)])
    return out
