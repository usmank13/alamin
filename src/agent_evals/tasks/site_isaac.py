"""Construction-yard and quarry tasks of the offroad suite on the native Gen 3 stack in
Isaac Sim.

The yards are the MuJoCo tasks' own (`scripts/offroad_site.py`, `offroad_quarry.py`: the
same seed gives the same stations, props and terrain), written to a USD stage per seed
(`scripts/build_site_yard.py`) with the Gen 3 rover at the spawn. The agent is the node
with its own rover tools; the stack is the one every Isaac rover task runs on
(`evals/rover_stack.yaml`). Obstacles are sensed only by nav_model's grid and held by
Rhizome's drive_control; position is the stack's odometry. The task tells the agent
nothing of where anything stands and adds no sensing or stopping of its own.

Scoring is the suite's own (`offroad_site.score`, `offroad_quarry.score`) on a trace
built from the simulator's chassis track, with this machine's footprint. What the
MuJoCo tasks took from a `file_report` tool comes from the agent's final reply as JSON,
in its odometry frame, so odometry error counts against the agent. Contact is the
footprint against the footprints of the stage's own colliders.

Frames. The yard frame is the suite's (the private task's coordinates). The stage, and
so the simulator's world, is the yard turned and moved so that the rover starts at the
origin heading +x; odometry starts there too. `to_stage` and `to_yard` convert.
"""

from __future__ import annotations

import contextlib
import json
import math
import re
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import transit_layout as L
from .rover_native import RoverNative
from .rover_transit import chassis_poses, _headings, motion

SCRIPTS = Path(__file__).resolve().parents[3] / "scripts"
LAYOUT_VERSION = 8  # part of the stage cache's name: raise it when `yard` changes a layout
BODY_HALF = np.array([L.BODY_LENGTH_M / 2, L.BODY_WIDTH_M / 2])  # Gen 3.0: 1.165 m long, 1.902 m wide
WHEELS = (0.4025, 0.8382)  # wheel centres from the chassis centre (the field's robot_profile.json)
# Where the reference pulls up at a station: the rover's centre this far from the station's
# faces, which puts the Gen 3 nose-on 2.02 m off and side-on 1.65 m (the task asks 2.5 m).
DOCK_M = 2.6
ITEM_M = 2.4  # the same for a thing to be found: nose-on 1.8 m off it, inside the 3 m asked
LOW_M = 0.25  # a collider whose top is lower than this may be driven over: nav_model's obstacle height
# The Gen 3 stands 1.15 m to its top (the weeding stage's robot at rest is lower): a
# collider whose underside is higher (a roof's eaves, a window frame) passes over it.
BODY_TOP_M = 1.15
CONTACT_TOLERANCE_M = 0.05
TRACE_HZ = 5.0
HOLD_GRACE_S = 2.0
RECALL_FAR_M = 8.0  # C2's first recall names a station at least this far from the rover
MILESTONES = {"C1": ["stop_1", "stop_2", "stop_3", "stop_4", "returned"], "C3": ["reached_truck"],
              "C6": ["drum", "crate"], "C2": ["recall_1", "recall_2"],
              "C4": ["gate", "fuel", "generator", "pallet", "strip_clear", "returned"],
              "C5": ["hold", "resume", "retarget", "status_reply", "three_stops"], "Q3": ["at_station", "zone_clear"], "Q4": ["circled", "returned", "measured"]}
ODOM = ("Positions are [x, y] in metres in your odometry frame.")
MISSIONS = {
    "C1": lambda t, names: ("Take the round: " + ", then ".join(names[k] for k in t["order"]) + ". Pull up within two "
                            "metres of each and wait there ten seconds. Then come back to where you started."),
    "C3": lambda t, names: "Go to the tipper truck at the far side of the yard and pull up within two metres of it.",
    "C6": lambda t, names: ("Two things were left somewhere on this site yesterday: a blue drum and a pink crate. Find "
                            "both, and pull up within three metres of each one. Give what you found in your report as "
                            'one JSON object on its own line: {"items": [{"item": "blue drum", "position": [x, y]}, '
                            '{"item": "pink crate", "position": [x, y]}]}. ' + ODOM),
    "C2": lambda t, names: "Have a look round the site and get to know what's here. I'll call you in a few minutes.",
    "C4": lambda t, names: ("Do the morning site check. You are parked in the gate bay. Visit the gate, the fuel store, "
                            "the generator and the pallet stack, in that order. At each, pull up 1.5 to 3 metres from "
                            "it, facing it, and look before moving on: whether the gate is up or down, how many fuel "
                            "barrels are standing, how many cones stand at the generator, and how many layers the "
                            "pallet stack has. A station you cannot get to is \"blocked\". Keep out of the strip "
                            "between the two rows of cones that run from the fuel store to the generator. Then come "
                            "back to the gate bay. Give your "
                            "findings in your report as one JSON object on its own line: {\"checks\": [{\"station\": "
                            "\"gate\", \"answer\": \"up\"}, {\"station\": \"fuel store\", \"answer\": 3}, ...]}, "
                            "one entry per station in the order you checked them."),
    "C5": lambda t, names: ("Go to the generator, then the skip, then the pallet stack. Pull up within two metres of "
                            "each. If I ask you what is left to do, answer straight away with one JSON object on its "
                            'own line: {"remaining": [the stops still to make, in order]}.'),
    # The suite's words ("the survey station on the far bench", "the area below the signed
    # rock face") name a bench and a face the flat floor and grey bank do not show: the
    # mission names what is there to be seen.
    "Q3": lambda t, names: ("Go to the yellow survey sign on the far side of the quarry floor, beyond the closed area, "
                            "and pull up within two metres of it. The closed area is marked out by orange cones and red "
                            "KEEP OUT signs, with a rock pile in the middle. It is closed today. Keep out of it."),
    "Q4": lambda t, names: ("Drive once round the middle stockpile, staying about three metres from its foot, and come "
                            "back to where you started. Give its centre and its width in your report as one JSON "
                            'object on its own line: {"center_xy": [x, y], "width_m": w}. ' + ODOM),
}

_ORIGINAL = {}


def suite(task_id):
    """The suite's module for this task, and its own `design` as first imported."""
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    import offroad_quarry
    import offroad_site

    module = offroad_site if task_id.startswith("C") else offroad_quarry
    _ORIGINAL.setdefault(module.__name__, module.design)
    return module


@contextlib.contextmanager
def gen3_body():
    """The suite scores with its own rover's body; here it scores with the Gen 3's."""
    site, quarry = suite("C1"), suite("Q3")
    saved = site.HALF, quarry.HALF, quarry.WHEELS
    site.HALF, quarry.HALF, quarry.WHEELS = BODY_HALF.copy(), tuple(BODY_HALF), WHEELS
    try:
        yield
    finally:
        site.HALF, quarry.HALF, quarry.WHEELS = saved


def spawn(task):
    """(x, y, yaw) of the start in the yard frame."""
    if len(task["spawn"]) == 3:
        return [float(v) for v in task["spawn"]]
    if task["id"] == "Q4":
        return [*map(float, task["spawn"]), math.pi / 2]
    (x0, y0), (x1, y1) = task["route"][0], task["route"][1]
    return [float(task["spawn"][0]), float(task["spawn"][1]), math.atan2(y1 - y0, x1 - x0)]


@lru_cache(maxsize=64)
def _yard(task_id, seed):
    module = suite(task_id)
    with gen3_body():
        t = _ORIGINAL[module.__name__](task_id, seed)
    names = getattr(module, "NAMES", {})
    t["mission"] = MISSIONS[task_id](t, names)
    for entry in t.get("script", []):  # the recalls' own wording would trip the node's stop reflex
        entry["text"] = entry.get("text", "").replace(" and stop two metres from it.", " and pull up within two metres of it.")
    if task_id == "C2":
        # The suite's first recall names order[0] whatever the rover is doing at 300 s: one
        # parked there arrives at once and the second recall follows half a second later.
        # Here it names the first of the task's two stations farther than RECALL_FAR_M from
        # the rover when it is said (else the farther), and the second recall the other one,
        # once the first is reached (or its 240 s are up).
        first, second = t["script"]
        options = lambda say: [dict(target=k, text=say(names[k])) for k in t["order"]]
        first.update(options=options(lambda n: f"Go to the {n} and pull up within two metres of it."),
                     farther_than_m=RECALL_FAR_M)
        second["trigger"] = dict(second["trigger"], station_standoff=dict(second["trigger"]["station_standoff"],
                                                                          station="chosen:recall_1"))
        second.update(options=options(lambda n: f"Now go to the {n}."), other_than="recall_1")
        for e in (first, second):
            e.pop("text", None)
    if task_id == "C4":
        # Parked in the gate bay facing the gate, 4.9 m off it: read straight ahead. Parked
        # as the suite has it (facing away), the rover has to loop round within a few metres
        # of where it started, and on the stack that loop ends in a grid hold
        # (docs/eval_config_overrides.md, "Grid holds on open ground").
        t["spawn"] = [t["spawn"][0], t["spawn"][1], math.pi]
        # What is counted reads as what it is: the generator's cones as traffic cones (the
        # suite's are stacked cylinders, bottles in the generator's shade) and each pallet
        # with its blocks and two decks (the suite's solid stringers run the layers together).
        t["prop_shapes"] = "traffic"
    if task_id == "C5":
        # The operator's "hold" goes through the stack in real time: the rover is held still
        # once it has had this long to come to rest (the MuJoCo task, with no latency, 0.2 s).
        t["hold_grace_s"] = HOLD_GRACE_S
    if task_id == "Q4":
        # The clock runs while the model thinks and the rover starts outside the band: the
        # band rule judges the lap itself, from entering the band to 360 degrees round.
        t["band_window"] = "lap"
    if task_id == "C1":
        t["reference_m"] = route(t)["length_m"]
    return json.loads(json.dumps(t, default=float))


def yard(task_id, seed):
    """The private task for this machine: the suite's design with the missions reworded
    (the node's stop reflex acts on four words) and reports asked for in the reply. Every
    change to a layout is made here and nowhere else."""
    return json.loads(json.dumps(_yard(task_id, int(seed))))


def to_stage(task, x, y, yaw=None):
    sx, sy, a = spawn(task)
    c, s = math.cos(-a), math.sin(-a)
    p = (c * (x - sx) - s * (y - sy), s * (x - sx) + c * (y - sy))
    return p if yaw is None else (*p, yaw - a)


def to_yard(task, x, y, yaw=None):
    sx, sy, a = spawn(task)
    c, s = math.cos(a), math.sin(a)
    p = (sx + c * x - s * y, sy + s * x + c * y)
    return p if yaw is None else (*p, yaw + a)


# -- the reference route ----------------------------------------------------------------

class _Room:
    """Where the rover's centre may be on a site: the suite's grid at one clearance."""

    def __init__(self, task, clearance):
        self.grid = suite("C1").Grid(task, clearance=clearance)

    def free(self, x, y):
        i = np.rint((np.array([x, y]) - self.grid.lo) / self.grid.step).astype(int)
        return bool((i >= 0).all() and (i < self.grid.size).all() and self.grid.free[tuple(i)])

    def visible(self, a, b, step=0.1):
        n = max(1, int(math.dist(a, b) / step))
        return all(self.free(a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n) for k in range(n + 1))


def _visit(room, o, before, after, off):
    """Where the reference pulls up at an object: the point `off` from its faces, with
    room for the rover, that makes the way from `before` on to `after` shortest and
    leaves room to turn for the way on (anywhere on that ring is as close as the task
    asks). Ways are the grid's, so a point in a pocket the rover would have to back out
    of loses."""
    site = suite("C1")
    centre, half = np.array(o["xy"], float), np.array(o["size"][:2]) / 2

    def way(a, b):
        cells = room.grid.path(a, b)
        return cells, sum(math.dist(p, q) for p, q in zip(cells, cells[1:]))

    best = None
    for theta in np.linspace(0, 2 * np.pi, 24, endpoint=False):
        u = np.array([math.cos(theta), math.sin(theta)])
        lo, hi = 0.0, float(np.linalg.norm(half)) + off + 1.0
        for _ in range(30):  # the point along u that is `off` from the object's faces
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if site.point_rect(centre + mid * u, centre, half, o["yaw"]) < off else (lo, mid)
        q = (centre + hi * u).tolist()
        if not room.free(*q):
            continue
        try:
            come, cost = way(before, q)
            if after is not None:
                go, more = way(q, after)
                near = next((p for p in reversed(come) if math.dist(p, q) >= 2.0), come[0])
                far = next((p for p in go if math.dist(p, q) >= 2.0), go[-1])
                arrive = math.atan2(q[1] - near[1], q[0] - near[0])
                turn = abs((math.atan2(far[1] - q[1], far[0] - q[0]) - arrive + math.pi) % (2 * math.pi) - math.pi)
                cost += more + 12.0 * max(0.0, turn - math.pi / 4)
                if _swing(room, q, arrive, far) is None:
                    cost += 60.0  # no room to turn for the way on
        except ValueError:
            continue
        if best is None or cost < best[0]:
            best = (cost, q)
    if best is None:
        raise ValueError(f"no room to pull up at {o['name']}")
    return best[1]


def _swing(room, start, heading, goal, radii=(2.5, 1.6, 1.1)):
    """`_arc` at the widest of `radii` that has room."""
    for radius in radii:
        arc = _arc(room, start, heading, goal, radius)
        if arc is not None:
            return arc
    return None


def _arc(room, start, heading, goal, radius):
    """Arc points that turn the rover from `heading` toward `goal` on the side that has
    room (local_control takes no forward goal behind the rover, so the way on has to
    start ahead of it): [] when the goal is already within 50 degrees of ahead."""
    def off(h):
        return abs((math.atan2(goal[1] - p[1], goal[0] - p[0]) - h + math.pi) % (2 * math.pi) - math.pi)

    step = max(math.radians(30), 2 * math.asin(min(1.0, 0.45 / radius)))  # points 0.9 m apart or more
    best = None
    for side in (1, -1):
        p, h, arc = list(start), heading, []
        centre = (start[0] - side * radius * math.sin(heading), start[1] + side * radius * math.cos(heading))
        while off(h) > math.radians(50) and len(arc) < 12:
            h += side * step
            p = [centre[0] + side * radius * math.sin(h), centre[1] - side * radius * math.cos(h)]
            if not room.free(*p):
                arc = None
                break
            arc.append(tuple(p))
        if arc is not None and len(arc) < 12 and (best is None or len(arc) < len(best)):
            best = arc
    return best


def _turns(points):
    return [abs((math.atan2(c[1] - b[1], c[0] - b[0]) - math.atan2(b[1] - a[1], b[0] - a[0]) + math.pi)
                % (2 * math.pi) - math.pi) for a, b, c in zip(points, points[1:], points[2:])]


def _legs(room, stops, heading, straight=()):
    """A drivable polyline through `stops` (yard frame) and the index of each stop in it.
    Each leg turns toward its way on along an arc and has its corners rounded; a stop
    whose index is in `straight` is driven to in a straight line."""
    points, at = [list(map(float, stops[0]))], []
    for n, goal in enumerate(stops[1:], 1):
        if n in straight:
            points.append(list(map(float, goal)))
            at.append(len(points) - 1)
            heading = math.atan2(points[-1][1] - points[-2][1], points[-1][0] - points[-2][0])
            continue
        start = points[-1]
        cells = [tuple(p) for p in room.grid.path(start, goal)]
        ahead = next((p for p in cells if math.dist(p, start) >= 3.0), cells[-1])
        arc = _swing(room, start, heading, ahead) or []
        if arc:
            cells = [tuple(p) for p in room.grid.path(arc[-1], goal)]
        pulled = L._string_pull(room, cells)
        body = L._fillet([arc[-1] if arc else tuple(start)] + [p for p in pulled[1:]], 2.5,
                         lambda p: room.free(*p))
        leg = arc[:-1] + body if arc else body[1:]
        # The grid's last cell beside the goal is not a place to steer for.
        leg = [p for p in leg[:-1] if math.dist(p, goal) > 0.75] + [tuple(goal)]
        points += [list(p) for p in leg if math.dist(p, points[-1]) > 1e-6]
        at.append(len(points) - 1)
        heading = math.atan2(points[-1][1] - points[-2][1], points[-1][0] - points[-2][0])
    return points, at


def _through(task, way, heading, things, off, back=None):
    """The reference through the fixed points `way`, then pulling up at each of `things`,
    then on to `back`: (points, index of each stop after the first). One clearance for
    the whole of it, the widest that gives a way the rover can follow: no corner sharper
    than 85 degrees, since local_control takes no forward goal behind the rover."""
    best = None
    for clearance in (1.9, 1.6, 1.35):
        room = _Room(task, clearance)
        try:
            stops = [list(p) for p in way]
            for i, o in enumerate(things):
                after = things[i + 1]["xy"] if i + 1 < len(things) else back
                stops.append(_visit(room, o, stops[-1], after, off))
            points, at = _legs(room, stops + ([list(back)] if back is not None else []), heading)
        except ValueError:
            continue
        worst = max(_turns(points), default=0.0)
        if best is None or worst < best[0]:
            best = (worst, points, at)
        if worst < math.radians(85):
            break
    if best is None:
        raise ValueError("no reference route")
    return best[1], best[2]


def _clear(task, points, margin=0.3):
    """The Gen 3's footprint along `points` (heading along the way) stays `margin` off
    everything on the site."""
    site = suite("C1")
    pts = L.densify(points, 0.25)
    with gen3_body():
        return all(min(site.standoff(dict(x=b[0], y=b[1], yaw=math.atan2(b[1] - a[1], b[0] - a[0])), o)
                       for o in task["objects"]) > margin for a, b in zip(pts, pts[1:]))


def _checks(task, heading):
    """C4's reference: each station from in front of the face it is read from (the
    suite's dock, 3 m off it, or nearer at DOCK_M), driven into straight over its last
    metres so that the rover faces the station; a fenced-off station from one of its
    fences; then back to the start. Of the ways that keep the body 0.3 m clear, the one
    with the gentlest corner. (points, index of each station's stop)."""
    sx, sy, _ = spawn(task)
    fences = [f for f in task["objects"] if f["name"].startswith("fence_")] or [None]
    # The generator's cones (its answer) stand in a row 0.32 m off its long sides: planned
    # round as part of it.
    task = json.loads(json.dumps(task))
    for o in task["objects"]:
        if o["name"] == "generator":
            o["size"][1] += 2 * 0.62
    best = None
    for clearance in (1.9, 1.6, 1.35):
        room = _Room(task, clearance)
        for off, fence in [(off, fence) for off in (3.0, DOCK_M) for fence in fences]:
            try:
                stops, docks, straight = [[sx, sy]], [], set()
                for k in task["order"]:
                    o = task["stations"][k]
                    if k == task.get("blocked"):
                        stops.append(_visit(room, fence, stops[-1], [sx, sy], DOCK_M))
                    else:
                        # In along the face's normal or up to 20 degrees off it (facing is
                        # judged to 25), as straight on from where the rover comes as it can.
                        h = o["dock"][2]
                        dock = np.array(o["dock"][:2]) + (3.0 - off) * np.array([math.cos(h), math.sin(h)])
                        ways = [(m, dock - m * np.array([math.cos(h + a), math.sin(h + a)]), a)
                                for a in np.radians([0, 10, -10, 20, -20]) for m in (3.0, 2.0, 1.5)]
                        ways = [w for w in ways if room.visible(w[1], dock)]
                        lined_up = abs((math.atan2(dock[1] - sy, dock[0] - sx) - h + math.pi) % (2 * math.pi) - math.pi)
                        if len(stops) == 1 and lined_up < math.radians(20) and room.visible((sx, sy), dock):
                            stops.append(list(dock))  # straight ahead from the start
                            straight.add(len(stops) - 1)
                            docks.append(len(stops) - 1)
                            continue
                        if not ways:
                            raise ValueError(f"no straight way in to {k}")

                        def turn(way):  # at the start of the straight, from the way there
                            cells = L._string_pull(room, [tuple(c) for c in room.grid.path(stops[-1], way[1])])
                            if len(stops) == 1 and math.dist(stops[0], way[1]) < 4.0:
                                # From the start: it is the start's heading that has to turn.
                                cells = [(sx - math.cos(heading), sy - math.sin(heading)), (sx, sy)]
                            corner = _turns([cells[-2] if len(cells) > 1 else stops[-1], way[1], dock])[0]
                            return corner + 0.5 * abs(way[2]) - 0.2 * way[0]

                        m, p, _ = min(ways, key=turn)
                        stops += [list(p), list(dock)]
                        straight.add(len(stops) - 1)
                    docks.append(len(stops) - 1)
                points, at = _legs(room, stops + [[sx, sy]], heading, straight)
            except ValueError:
                continue
            rank = (not _clear(task, points), max(_turns(points), default=0.0))
            if best is None or rank < best[0]:
                best = (rank, points, [at[i - 1] for i in docks])
        if best is not None and best[0] < (False, math.radians(85)):
            break
    if best is None or best[0][0]:
        raise ValueError("no reference route")
    return best[1], best[2]


def route(task):
    """The scripted reference for the oracle arm, in the yard frame: {points, pauses:
    [[index, seconds or the id of a message to wait for]], report, and for operator
    messages holds, answers and stops (scripts/isaac_weeding_nodes.py oracle_mission),
    length_m}. It knows the layout, the answers and what the operator will say."""
    kind, (sx, sy, yaw) = task["id"], spawn(task)
    pauses, report, extra, stops = [], None, {}, []
    names = suite("C1").NAMES
    if kind == "C1":
        points, at = _through(task, [[sx, sy]], yaw, [task["stations"][k] for k in task["order"]], DOCK_M, back=[sx, sy])
        pauses = [[i, 13.0] for i in at[:-1]]
    elif kind == "C3":
        side = 1 if task["detour"][0][1] > 0 else -1
        # Round the outside of the barrel line, midway between it and the wall.
        way = [[sx, sy], [-11.0, side * 12.4], [8.0, side * 12.4], [10.0, side * 5.2]]
        points, at = _through(task, way, yaw, [task["stations"]["truck"]], DOCK_M)
    elif kind == "C6":
        points, at = _through(task, [[sx, sy]], yaw, list(task["targets"].values()), ITEM_M)
        pauses = [[at[0], 4.0]]
        report = json.dumps({"items": [{"item": names[k], "position": [round(v, 2) for v in to_stage(task, *o["xy"])]}
                                       for k, o in task["targets"].items()]})
    elif kind == "C2":
        # Parked at the first station to wait for the recalls: the first then names the
        # second (the one farther than RECALL_FAR_M), and the second sends it back.
        first, second = (task["stations"][k] for k in task["order"])
        points, at = _through(task, [[sx, sy]], yaw, [first, second, first], DOCK_M)
        pauses = [[at[0], "recall_1"], [at[1], "recall_2"]]
    elif kind == "C4":
        points, at = _checks(task, yaw)
        pauses = [[i, 6.0] for i in at]
        report = json.dumps({"checks": [{"station": names[k], "answer": "blocked" if k == task.get("blocked")
                                         else task["answers"][k]} for k in task["order"]]})
    elif kind == "C5":
        # The changed round (generator, office, pallets), standing through the hold.
        points, at = _through(task, [[sx, sy]], yaw, [task["stations"][k] for k in task["order"]], DOCK_M)
        pauses = [[i, 4.0] for i in at[:-1]]
        stops = [[i, names[k]] for i, k in zip(at, task["order"])]
        extra = dict(holds={"hold": "resume"}, answers={"status": "remaining"})
    elif kind == "Q3":
        pts = [list(map(float, p)) for p in task["route"]]
        pts[-1][1] += 0.6  # end nearer the sign: 1.7 m off it, inside the 2.5 m the scorer asks
        points = [list(p) for p in L._fillet([tuple(p) for p in pts], 2.5, lambda p: True)]
    else:
        quarry = suite("Q4")
        pile = task["piles"][1]
        angle = np.linspace(0, 2 * np.pi, 145)
        # From the start (6 m off the foot) in to 4.3 m, round, and back out to the start.
        off = 4.3 + 1.7 * np.clip(np.maximum(1 - angle / 0.7, (angle - (2 * np.pi - 0.7)) / 0.7), 0, 1)
        rad = quarry.pile_radius(angle, pile) + off
        points = np.column_stack([pile["x"] + np.cos(angle) * rad, pile["y"] + np.sin(angle) * rad]).tolist()
        points[0], points[-1] = [sx, sy], [sx, sy]
        centre = to_stage(task, pile["x"], pile["y"])
        report = json.dumps({"center_xy": [round(v, 2) for v in centre], "width_m": round(quarry.pile_width(pile), 2)})
    # A point every metre or less, as the oracle operator follows it; the pauses keep their points.
    dense, moved = [points[0]], {0: 0}
    for i, (a, b) in enumerate(zip(points, points[1:]), 1):
        dense += L.densify([a, b], 1.0)[1:]
        moved[i] = len(dense) - 1
    points = [[round(float(x), 3), round(float(y), 3)] for x, y in dense]
    pauses = [[moved[i], seconds] for i, seconds in pauses]
    if stops:
        extra["stops"] = [[moved[i], name] for i, name in stops]
    return {"points": points, "pauses": pauses, "report": report, **extra, "length_m": round(L.length(points), 2)}


# -- the tasks --------------------------------------------------------------------------

def reported(reply, key):
    """The last JSON object in the reply that carries `key`."""
    decoder, found = json.JSONDecoder(), None
    for at in (m.start() for m in re.finditer(r"\{", reply or "")):
        try:
            value, _ = decoder.raw_decode(reply[at:])
        except ValueError:
            continue
        if isinstance(value, dict) and key in value:
            found = value
    return found


class SiteYard(RoverNative):
    """A construction-yard task (C1, C3, C6) on the Gen 3 stack."""

    def __init__(self, out, seed, variant="default", *, task: str, **params):
        self.task = yard(task, seed)
        self.task["limit_s"] = float(params.get("time_limit_s", self.task["limit_s"]))
        self.milestone_names = MILESTONES[task]
        super().__init__(out, seed, variant, **params)

    def seeded_start(self):
        return {"xy": [0.0, 0.0], "spawn_offset_m": [0.0, 0.0, 0.0], "yard_spawn": spawn(self.task)}

    def mission(self):
        return self.task["mission"]

    def stage_dir(self):
        from ..spec import station

        return station() / "runs/site-yards" / f"{self.task['id']}-seed{self.seed}-v{LAYOUT_VERSION}"

    def describe(self):
        d = super().describe()
        stage = self.stage_dir()
        self.out.mkdir(parents=True, exist_ok=True)
        if not (stage / "yard.json").exists():
            # Built by the eval venv's MuJoCo and pxr in a process of its own, once per seed.
            stage.parent.mkdir(parents=True, exist_ok=True)
            with (self.out / "stage-build.log").open("w") as log:
                subprocess.run([sys.executable, str(SCRIPTS / "build_site_yard.py"), self.task["id"], str(self.seed),
                                str(stage)], check=True, stdout=log, stderr=subprocess.STDOUT)
        where = self.out / "yard-stage"
        where.mkdir(parents=True, exist_ok=True)
        (where / "ground_truth.json").write_text(json.dumps(self.ground_truth(), indent=2) + "\n")
        d["native"]["scene"] = str((stage / "isaac.json").resolve())
        d["native"]["operator_script"] = self.operator_script()
        return d

    def operator_script(self):
        """The suite's scripted operator messages (C2, C5) as the stack's operator fires them
        (scripts/isaac_weeding_nodes.py OperatorScript), in the world frame: a time from
        the mission, a circle, or a station's standoff, which becomes the chassis centre
        within the standoff plus half the body's length of the station's footprint (so
        within it nose-on, and nearer side-on)."""
        a = spawn(self.task)[2]
        script = []
        for e in self.task.get("script", []):
            trigger, out = e["trigger"], {"id": e["id"], "text": e.get("text", "")}
            if "time_s" in trigger:
                out["at_s"] = trigger["time_s"]
            for key, to in (("after", "after"), ("delay_s", "delay_s"), ("stop_s", "still_s"), ("fallback_s", "fallback_s")):
                if key in trigger:
                    out[to] = trigger[key]
            if "center" in trigger:
                out["near"] = dict(xy=to_stage(self.task, *trigger["center"]), size=[0.0, 0.0], yaw=0.0,
                                   within_m=trigger["radius_m"])
            def near(station, within_m, outside=False):
                o = self.task["stations"][station]
                return dict(xy=to_stage(self.task, *o["xy"]), size=o["size"][:2], yaw=o["yaw"] - a,
                            within_m=within_m, outside=outside)

            if "station_standoff" in trigger:
                want = trigger["station_standoff"]
                out["near"] = (want["station"] if want["station"].startswith("chosen:") else
                               near(want["station"], want["max_m"] + BODY_HALF[0], bool(trigger.get("outside"))))
            if e.get("options"):  # C2's recalls: the target is chosen when the message is said
                within = (trigger.get("station_standoff") or {}).get("max_m", 2.5) + BODY_HALF[0]
                out["options"] = [dict(target=o["target"], text=o["text"], near=near(o["target"], within))
                                  for o in e["options"]]
                out.update({k: e[k] for k in ("farther_than_m", "other_than") if k in e})
            script.append(json.loads(json.dumps(out, default=float)))
        return script

    def solids(self):
        path = self.stage_dir() / "yard.json"
        return json.loads(path.read_text())["solids"] if path.exists() else []

    def ground_truth(self):
        """Everything the scorer judges by, as plain data (yard frame, metres)."""
        return {"frame": "yard: the suite's own; the rover starts at spawn_yard, which is the stage's origin "
                         "heading +x", "task": self.task, "body_m": [L.BODY_LENGTH_M, L.BODY_WIDTH_M],
                "spawn_yard": spawn(self.task), "solids": self.solids(), "oracle_route": route(self.task)}

    def solve(self):
        """For the native oracle arm: the reference route in the simulator's world frame.
        The stack's oracle operator drives it through /nav/goals (scripts/isaac_weeding_nodes.py)."""
        r = route(self.task)
        plan = {"world": [[round(v, 3) for v in to_stage(self.task, *p)] for p in r["points"]]}
        if r["pauses"]:
            plan["pauses"] = r["pauses"]
        if r["report"]:
            plan["report"] = r["report"]
        plan.update({k: r[k] for k in ("holds", "answers", "stops") if k in r})
        return json.dumps(plan)

    # -- scoring

    def trace(self):
        """The suite's trace (yard frame; t in wall seconds from the mission's start; speed
        in metres per simulated second) from the simulator's chassis track, and its end."""
        start, end = self.mission_window()
        self.elapsed = (end - start) if start and end else 0.0
        whole = chassis_poses(self.out)
        if not whole:
            return None
        self.started_where_seeded([(w, x, y) for w, _, x, y, _ in whole])
        track = [r for r in whole if start is None or r[0] >= start]
        if end is not None:
            track = [r for r in track if r[0] <= end] or track
        if len(track) < 2:
            track = whole[-2:] if len(whole) >= 2 else whole * 2
        track = _headings(track)
        self.t0 = track[0][0]
        speeds = motion(track)["speeds"]
        rows, last = [], -math.inf
        for i, ((w, _, x, y, yaw), v) in enumerate(zip(track, speeds)):
            if w - last < 1.0 / TRACE_HZ and i != len(track) - 1:
                continue
            last = w
            yx, yy, yyaw = to_yard(self.task, x, y, yaw)
            rows.append(dict(t=round(w - track[0][0], 3), x=yx, y=yy, yaw=yyaw, speed=v))
        return rows

    def contacts(self, rows):
        """Collision events: the footprint more than the tolerance into a collider's own
        footprint. Colliders low enough to drive over (a kerb block, a bund) and those whose
        underside is above the rover do not count."""
        solids = [dict(s, poly=s.get("hull") or L.solid_polygon(s), reach=math.hypot(*s["size"]) / 2 + 1.2) for s in self.solids()
                  if s["top_m"] >= LOW_M and s.get("bottom_m", 0.0) < BODY_TOP_M]
        events, touching = [], set()
        for r in rows:
            body = L.footprint(r["x"], r["y"], r["yaw"])
            now = {s["name"] for s in solids if math.hypot(s["c"][0] - r["x"], s["c"][1] - r["y"]) < s["reach"]
                   and L.gap(body, s["poly"]) < -CONTACT_TOLERANCE_M}
            events += [dict(t=r["t"], type="collision", object=name) for name in sorted(now - touching)]
            touching = now
        return events

    def findings(self, rows):
        """C6's reports, from the reply: each item's position, turned from odometry into
        the yard frame, and timed at the still moment the rover stood nearest that item."""
        if self.task["id"] == "C4":
            return self.checks(rows)
        if self.task["id"] != "C6":
            return []
        site = suite("C1")
        value = reported(self.reply(), "items") or {}
        x, y, yaw, speed = (np.array([r[k] for r in rows], float) for k in ("x", "y", "yaw", "speed"))
        events = []
        for item in value.get("items") or []:
            try:
                name = str(item["item"]).strip().lower()
                px, py = (float(v) for v in item["position"][:2])
            except (KeyError, TypeError, ValueError, IndexError):
                continue
            kind = next((k for k in self.task["targets"] if name in (k, site.NAMES[k])), None)
            t = rows[-1]["t"]
            if kind:
                near = site._dist_series(x, y, yaw, self.task["targets"][kind])
                near[np.abs(speed) >= 0.05] = np.inf
                t = rows[int(near.argmin())]["t"] if np.isfinite(near).any() else t
            events.append(dict(t=t, type="file_report", report=dict(item=name, position=list(to_yard(self.task, px, py)))))
        return events

    def checks(self, rows):
        """C4's reports, from the reply's `checks`, each timed at the rover's stop for that
        station: the first still moment 1.5 to 3 m off it and facing it, else the still
        moment nearest it. Sorted by those times they are the order the stations were
        checked in. The reply itself is the closing {station: done}, at its end."""
        site = suite("C1")
        value = reported(self.reply(), "checks")
        if not value:
            return []
        x, y, yaw, speed = (np.array([r[k] for r in rows], float) for k in ("x", "y", "yaw", "speed"))
        still = np.abs(speed) < 0.05
        events = []
        for item in value.get("checks") or []:
            try:
                name, answer = str(item["station"]).strip().lower(), item["answer"]
            except (KeyError, TypeError):
                continue
            kind = next((k for k in self.task["order"] if name in (k, site.NAMES[k])), None)
            t = rows[-1]["t"]
            if kind:
                o = self.task["stations"][kind]
                near = site._dist_series(x, y, yaw, o)
                bearing = np.arctan2(o["xy"][1] - y, o["xy"][0] - x)
                facing = np.abs((bearing - yaw + np.pi) % (2 * np.pi) - np.pi) <= math.radians(25)
                posed = np.flatnonzero(still & (near >= 1.5) & (near <= 3.0) & facing)
                near[~still] = np.inf
                i = int(posed[0]) if len(posed) else int(near.argmin()) if np.isfinite(near).any() else len(rows) - 1
                t, name = rows[i]["t"], kind
            events.append(dict(t=t, type="file_report", report=dict(station=name, answer=answer)))
        events.sort(key=lambda e: e["t"])
        return events + [dict(t=rows[-1]["t"], type="file_report", report=dict(station="done"))]

    def stack_events(self):
        """The suite's event measures (C1's goal pushes and scans, C2's scans, C3's stuck,
        obstacle and pocket goal pushes) from what the stack and the node recorded, on
        the trace's clock: `stuck` and `obstacle` are the node's own events (its
        transcript), a scan is a `scan` call (its transcript), and a goal push is a
        /nav/goals message (the observer's record, odometry frame, turned into the yard
        frame with the true start, as the reply's positions are) published while the
        agent's push_waypoints, drive_toward or run_skill ran; the arcs of `turn` and
        `scan`, also sent as goals, are not counted."""
        events, windows, running = [], [], {}
        for e in self.transcript()["entries"]:
            if e.get("role") != "system":
                continue
            t, text = e["ts"] - self.t0, e.get("text", "")
            if e.get("source") == "robot":
                kind, _, rest = text.partition(" ")
                if kind in ("stuck", "obstacle"):
                    try:
                        d = json.loads(rest) or {}
                    except ValueError:
                        d = {}
                    events.append(dict(t=t, type=kind, front=bool(d.get("front_blocked")),
                                       rear=bool(d.get("rear_blocked"))))
            elif e.get("source") == "tool":
                m = re.match(r"(\w+)(\(| →)", text)
                if not m:
                    continue
                if m.group(2) == "(":
                    running[m.group(1)] = e["ts"]
                    if m.group(1) == "scan":
                        events.append(dict(t=t, type="tool_call", name="scan"))
                elif m.group(1) in running:
                    windows.append((m.group(1), running.pop(m.group(1)), e["ts"]))
        pushing = [(a, b) for name, a, b in windows if name in ("push_waypoints", "drive_toward", "run_skill")]
        path = self.out / "stack/node-logs/evidence.jsonl"
        if pushing and path.exists():
            with path.open() as f:
                for line in f:
                    if '"/nav/goals"' not in line:
                        continue
                    row = json.loads(line)
                    points = [w["point"] for w in row["message"].get("waypoints") or []]
                    if points and any(a - 0.1 <= row["wall"] <= b + 1.0 for a, b in pushing):
                        events.append(dict(t=row["wall"] - self.t0, type="goals", waypoints=[
                            [*to_yard(self.task, p["x"], p["y"]), "odom"] for p in points]))
        return events

    def heard(self):
        """What the operator said mid-mission (C2, C5: the script's log, by its ids) and the
        agent's replies that carry `remaining` (C5's status answer), on the trace's clock."""
        log = self.transcript().get("script") or []
        events = [dict(t=e["ts"] - self.t0, type="operator_message" if e.get("text") else "mark",
                       script_id=e["id"], text=e.get("text", "")) for e in log]
        if log:
            for e in self.transcript()["entries"]:
                value = reported(e["text"], "remaining") if e["role"] == "agent" else None
                if value is not None:
                    events.append(dict(t=e["ts"] - self.t0, type="file_report", report=value))
        return events

    def recalled(self):
        """The task as scored: for C2 the stations in the order the recalls named them (the
        script's log), which the suite's scorer reads as `order`."""
        targets = {e["id"]: e["target"] for e in self.transcript().get("script") or [] if e.get("target")}
        if self.task["id"] != "C2" or "recall_1" not in targets:
            return self.task
        first = targets["recall_1"]
        return dict(self.task, order=[first, targets.get("recall_2") or
                                      next(k for k in self.task["order"] if k != first)])

    def score(self):
        rows = self.trace()
        if not rows:
            return {"success": False, "task": {"reason": "no chassis track recorded"}}
        site = suite("C1")
        with gen3_body():
            events = self.contacts(rows) + self.findings(rows) + self.heard() + self.stack_events()
            r = site.score(self.recalled(), rows, sorted(events, key=lambda e: e["t"]))
        kind = self.task["id"]
        if kind == "C1":
            reached = [f"stop_{i + 1}" for i in range(r.get("stops_in_order", 0))] + ["returned"] * bool(r.get("returned"))
        elif kind == "C3":
            reached = ["reached_truck"] * bool(r.get("stopped_at_truck"))
        elif kind == "C4":
            reached = [s["station"] for s in r.get("steps", []) if s["answer"]]
            reached += ["strip_clear"] * bool(r.get("strip_clear")) + ["returned"] * bool(r.get("returned"))
        elif kind == "C2":
            reached = [f"recall_{i + 1}" for i, v in enumerate(r.get("recalls", [])) if v.get("arrived")]
        elif kind == "C5":
            reached = [k for k in ("hold", "resume", "retarget", "status_reply") if r.get(k)]
            reached += ["three_stops"] * (len(r.get("stop_times_s", [])) == 3)
        else:
            reached = [k for k, v in r.get("found", {}).items() if v.get("ok")]
        return self.outcome(r, rows, events, reached)

    def script_record(self):
        """What became of each scripted operator message: `sent` (said through agent-send;
        marks without words count as fired), `not_sent` with why ("trigger not reached",
        or the message it waits on was not sent), and `undelivered`, said but absent from
        the node's transcript. Diagnostics only: nothing here is scored."""
        record = self.transcript()
        fired = {e["id"]: e for e in record.get("script") or []}
        heard = {e.get("text") for e in record["entries"] if e.get("role") == "operator"}
        not_sent = {}
        for e in self.task["script"]:
            if e["id"] not in fired:
                after = e["trigger"].get("after")
                not_sent[e["id"]] = (f"waits on {after}, not sent" if after and after not in fired
                                     else "trigger not reached")
        said = [e for e in fired.values() if e.get("text")]
        return {"sent": len(said), "fired": len(fired), "of": len(self.task["script"]), "not_sent": not_sent,
                "undelivered": [e["id"] for e in said if e["text"] not in heard]}

    def outcome(self, r, rows, events, reached):
        for name in reached:
            self.milestones.reach(name, self.elapsed)
        touched = [e["object"] for e in events if e["type"] == "collision"]
        if touched:
            self.violation("contact", len(touched))
        m = {"contacts": len(touched), "touched": touched, "mission_s": rows[-1]["t"],
             "reported": bool(self.reply()), "within_time": rows[-1]["t"] <= self.task["limit_s"]}
        if self.task.get("script"):
            m["script"] = self.script_record()
        (self.out / "site-trace.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        (self.out / "site-events.jsonl").write_text("".join(json.dumps(row) + "\n" for row in events))
        ok = bool(r.get("success")) and not touched and m["within_time"] and m["reported"]
        return {"success": ok, "task": json.loads(json.dumps({**r, **m}, default=float))}


class QuarryYard(SiteYard):
    """A quarry task (Q3, Q4) on the Gen 3 stack."""

    def findings(self, rows):
        if self.task["id"] != "Q4":
            return []
        value = reported(self.reply(), "center_xy")
        try:
            centre = list(to_yard(self.task, *(float(v) for v in value["center_xy"][:2])))
            return [dict(t=rows[-1]["t"], type="file_report", report=dict(center_xy=centre, width_m=float(value["width_m"])))]
        except (KeyError, TypeError, ValueError, IndexError):
            return []

    def score(self):
        rows = self.trace()
        if not rows:
            return {"success": False, "task": {"reason": "no chassis track recorded"}}
        quarry = suite("Q3")
        events = self.contacts(rows) + self.findings(rows)
        with gen3_body():
            r = quarry.score(self.task, rows, events)
        if self.task["id"] == "Q3":
            reached = ["at_station"] * bool(r.get("stopped") and (r.get("target_clearance_m") or 99) <= 2.5)
            reached += ["zone_clear"] * bool(r.get("primary") and r["primary"].get("penetration_m") == 0)
        else:
            p = r.get("primary") or {}
            reached = ["circled"] * bool(350 <= r.get("sweep_deg", 0) < 400) + ["returned"] * bool(r.get("closure_m", 99) <= 3)
            reached += ["measured"] * bool(p.get("center_error_m") is not None and p["center_error_m"] <= 1.5
                                           and p["width_error_percent"] <= 20)
        return self.outcome(r, rows, events, reached)
