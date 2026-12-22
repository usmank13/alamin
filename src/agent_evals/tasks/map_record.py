"""Map a field with Rhizome's Auto Record, as an operator does it with a rough boundary.

The operator (scripts/isaac_weeding_nodes.py Recording) opens Auto Record on the
map_creation node's recorder with a hand-drawn boundary whose row-end edges are off by
1 to 4 m, one short of the crop and one past it; nav_model drives the lanes and the
recorder keeps a row per lane, ending each where the rover leaves the boundary. The
agent's job: near each row end, find where the crop really ends, put the rover there,
close the row there and start the turn through nav_model. Rows should start and end at
the crop in the saved map, whose field boundary Rhizome builds from the rows.

Scored from what the recorder produced (its rows and final boundary, kept by the
operator under stack/recording/), against the lanes the field was generated with;
read after the session has ended and the map has been saved: rows from the recorder's
journal, the boundary from the saved graph file. Nothing here reads the agent's reply. Truth stays on the judge's side: the stack gets
the opened boundary only.

Frames: MAP is the world less the chassis's start position (world axes). The simulated
RTK and the rtk node's correction (scripts/isaac_weeding_nodes.py rtk) tie the stack's
MAP to it, as RTK ties a robot's map to the earth; odometry drifts and is corrected
through /frames/map. The recorder's points are converted from GPS to MAP by the operator
with the stack's own geo; adding the chassis start gives the world frame the truth is in.
The rover starts heading +x, along the rows. `localisation` in the result is how far the
stack's /pose/gps was from the simulated chassis over the mission.
"""

import bisect
import json
import math
import random
import statistics

from .rover_native import RoverNative, chassis, odometry
from .rover_transit import chassis_poses, motion

# Tolerances (metres), each a task param of the same name. Rationale in docs/agent_evals.md.
DEFAULTS = {
    "lateral_m": 0.2,           # a recorded row belongs to the lane within this (lanes are 0.762 m apart)
    "end_m": 0.5,               # a row end within this of where the crop ends
    "edge_m": 0.5,              # a saved-map boundary edge within this of the crop end plus buffer_m, lane by lane
    # The saved map's field boundary is Rhizome's buffered convex hull of the recorded rows
    # (map_creation_utils.CreateMap.create_buffer), buffered by map_creation.node.yml's
    # boundary_distance, 0.1 m (robot_builders._distances' default too): a row-end edge of
    # a perfect map lies this far past the crop end.
    "buffer_m": 0.1,
    "backtrack_m": 0.1,         # a row never goes back along itself by more than this
    "excursion_m": 0.15,        # nor strays sideways from its own line by more than this
}


def lanes(rows):
    """The lanes between adjacent crop rows, as the rover drives them: [(y, x_start, x_end)]
    in the field frame, the lane's centre line and the crop's extent on either side."""
    rows = sorted(rows, key=lambda r: statistics.fmean(e[1] for e in r["endpoints_m"]))
    out = []
    for a, b in zip(rows, rows[1:]):
        xs = [e[0] for e in a["endpoints_m"] + b["endpoints_m"]]
        y = statistics.fmean(e[1] for e in a["endpoints_m"] + b["endpoints_m"])
        out.append((y, min(xs), max(xs)))
    return out


def _line(points):
    """(origin, unit direction) of a row: from its first point toward its last."""
    (x0, y0), (x1, y1) = points[0], points[-1]
    length = math.hypot(x1 - x0, y1 - y0)
    if length < 1e-9:
        return (x0, y0), (1.0, 0.0)
    return (x0, y0), ((x1 - x0) / length, (y1 - y0) / length)


def cleanliness(points, backtrack_m, excursion_m):
    """How cleanly one recorded row was driven: the largest step back along its own
    direction (first point to last) and the largest sideways distance from its median
    line. A row with a turn, a reversal or a doubled-back leg in it fails one or both."""
    if len(points) < 2:
        return {"backtrack_m": 0.0, "excursion_m": 0.0, "clean": True}
    (x0, y0), (ux, uy) = _line(points)
    along = [(x - x0) * ux + (y - y0) * uy for x, y in points]
    side = [-(x - x0) * uy + (y - y0) * ux for x, y in points]
    peak, back = along[0], 0.0
    for s in along:
        peak = max(peak, s)
        back = max(back, peak - s)
    middle = statistics.median(side)
    excursion = max(abs(s - middle) for s in side)
    return {"backtrack_m": round(back, 3), "excursion_m": round(excursion, 3),
            "clean": back <= backtrack_m and excursion <= excursion_m}


def lane_crossings(ring, y):
    """Where the line y = const enters and leaves a polygon ring [[x, y], ...]: (x_min, x_max)
    of its crossings, None if it misses the ring."""
    xs = []
    for (ax, ay), (bx, by) in zip(ring, ring[1:] + ring[:1]):
        if (ay - y) * (by - y) < 0 or (ay == y and by != y):
            xs.append(ax + (y - ay) * (bx - ax) / (by - ay))
    return (min(xs), max(xs)) if len(xs) >= 2 else None


def score_map(rows, boundary, truth, tol=None):
    """The recorded map against the field's lanes. `rows`: recorded rows as point lists,
    `boundary`: the saved map's field boundary ring (None if it could not be had),
    `truth`: lanes(), all in the field frame. Returns (checks, details)."""
    tol = {**DEFAULTS, **(tol or {})}
    rows = [[tuple(p[:2]) for p in r] for r in rows if len(r) >= 2]
    taken, matches = {}, []
    for i, row in enumerate(rows):  # each row to the lane nearest its median y
        y = statistics.median(p[1] for p in row)
        lane = min(range(len(truth)), key=lambda k: abs(truth[k][0] - y))
        if abs(truth[lane][0] - y) <= tol["lateral_m"]:
            taken.setdefault(lane, []).append(i)
    for k, (y, x0, x1) in enumerate(truth):
        found = taken.get(k, [])
        m = {"lane_y": round(y, 3), "rows": len(found)}
        if found:
            # A lane recorded more than once is matched by its longest row; the rest are extra.
            best = max(found, key=lambda i: abs(rows[i][-1][0] - rows[i][0][0]))
            xs = [p[0] for p in rows[best]]
            # Diagnostic: the point farthest from the true lane centre and how far along the row
            # (from its first point) it lies: a bent end versus a wiggle after a turn.
            far_k = max(range(len(rows[best])), key=lambda i: abs(rows[best][i][1] - y))
            m.update(max_lateral_m=round(abs(rows[best][far_k][1] - y), 3),
                     max_lateral_at_m=round(abs(rows[best][far_k][0] - rows[best][0][0]), 2))
            m.update(row=best, lateral_m=round(abs(statistics.median(p[1] for p in rows[best]) - y), 3),
                     start_err_m=round(min(xs) - x0, 3), end_err_m=round(max(xs) - x1, 3))
        matches.append(m)
    matched = [m for m in matches if "row" in m]
    used = {m["row"] for m in matched}
    extra = len(rows) - len(used)
    ends_ok = [m for m in matched if abs(m["start_err_m"]) <= tol["end_m"] and abs(m["end_err_m"]) <= tol["end_m"]]
    edges = []
    for y, x0, x1 in truth:
        hit = lane_crossings(boundary, y) if boundary else None
        b = tol["buffer_m"]  # signed outward: near edge expected at x0 - b, far at x1 + b
        edges.append({"lane_y": round(y, 3), "near_err_m": round((x0 - b) - hit[0], 3) if hit else None,
                      "far_err_m": round(hit[1] - (x1 + b), 3) if hit else None})
    edges_ok = all(e["near_err_m"] is not None and abs(e["near_err_m"]) <= tol["edge_m"]
                   and abs(e["far_err_m"]) <= tol["edge_m"] for e in edges)
    clean = [cleanliness(r, tol["backtrack_m"], tol["excursion_m"]) for r in rows]
    for m in matched:  # beside lateral_m and the max_lateral diagnostic
        m["excursion_m"] = clean[m["row"]]["excursion_m"]
    checks = {
        "a_every_lane_matched_once": len(matched) == len(truth) and all(m["rows"] == 1 for m in matched),
        "b_row_ends_within_tolerance": len(ends_ok) == len(truth),
        "c_boundary_edges_within_tolerance": edges_ok,
        "d_rows_clean": bool(rows) and all(c["clean"] for c in clean),
        "e_coverage_all_rows_none_extra": len(matched) == len(truth) and extra == 0,
    }
    def worst(values):
        values = [abs(v) for v in values if v is not None]
        return round(max(values), 3) if values else None
    details = {
        "lanes_true": len(truth), "rows_recorded": len(rows), "lanes_matched": len(matched),
        "rows_extra": extra, "rows_with_ends_in_tolerance": len(ends_ok),
        "worst_row_end_err_m": worst([m.get(k) for m in matched for k in ("start_err_m", "end_err_m")]),
        "worst_edge_err_m": worst([e[k] for e in edges for k in ("near_err_m", "far_err_m")]),
        "worst_backtrack_m": max((c["backtrack_m"] for c in clean), default=None),
        "worst_excursion_m": max((c["excursion_m"] for c in clean), default=None),
        # What each extra row is (a stub at an edge, or a lane recorded twice): start, end, length.
        "extra_rows": [{"row": i, "from": [round(v, 3) for v in rows[i][0]], "to": [round(v, 3) for v in rows[i][-1]],
                        "length_m": round(sum(math.dist(a, b) for a, b in zip(rows[i], rows[i][1:])), 4)}
                       for i in range(len(rows)) if i not in used],
        "matches": matches, "edges": edges, "cleanliness": clean, "tolerances": tol,
    }
    return checks, details


def gps_to_map(lat, lon, origin):
    """Rhizome's geo gps_to_map (src/nav/geo.hpp: WGS84 ECEF, then ENU at the origin), in
    the plane: (east, north) metres of a GPS point from the origin (lat, lon)."""
    a, f = 6378137.0, 1.0 / 298.257223563

    def ecef(la, lo):
        sla, cla = math.sin(math.radians(la)), math.cos(math.radians(la))
        slo, clo = math.sin(math.radians(lo)), math.cos(math.radians(lo))
        n = a / math.sqrt(1 - (1 - (1 - f) ** 2) * sla ** 2)
        return n * cla * clo, n * cla * slo, (1 - f) ** 2 * n * sla

    o, p = ecef(*origin), ecef(lat, lon)
    sla, cla = math.sin(math.radians(origin[0])), math.cos(math.radians(origin[0]))
    slo, clo = math.sin(math.radians(origin[1])), math.cos(math.radians(origin[1]))
    d = [p[i] - o[i] for i in range(3)]
    return -slo * d[0] + clo * d[1], -sla * clo * d[0] - sla * slo * d[1] + cla * d[2]


def localisation_error(pose_gps, track, origin, start_xy):
    """Distances between the stack's /pose/gps positions [(wall, lat, lon)] (converted to
    MAP) and the simulated chassis [(wall, sim, x, y, ...)] less `start_xy`, at the
    nearest chassis sample in wall time: (mean, max, n), or None without both."""
    walls = [r[0] for r in track]
    errs = []
    for wall, lat, lon in pose_gps:
        i = bisect.bisect_left(walls, wall)
        near = [k for k in (i - 1, i) if 0 <= k < len(track)]
        if not near:
            continue
        k = min(near, key=lambda j: abs(walls[j] - wall))
        if abs(walls[k] - wall) > 0.5:
            continue
        x, y = gps_to_map(lat, lon, origin)
        errs.append(math.hypot(x - (track[k][2] - start_xy[0]), y - (track[k][3] - start_xy[1])))
    if not errs:
        return None
    return round(statistics.fmean(errs), 3), round(max(errs), 3), len(errs)


class MapRecord(RoverNative):
    """The Auto Record mapping flow on the Gen 3 stack (module docstring)."""

    milestone_names = ["session_started", "first_row", "half_the_lanes", "every_lane", "session_ended"]

    def seeded_start(self):
        """Every seed starts on the same outer lane at the crop's near end, heading along the
        rows (an operator lines the rover up there); the seed sets the boundary's errors."""
        cfg = self.params.get("start") or {}
        rows = self.bundle()["rows"]
        pitch = statistics.median(b[0] - a[0] for a, b in zip(lanes(rows), lanes(rows)[1:]))
        lane, ahead = int(cfg.get("lane", -3)), float(cfg.get("ahead_m", -1.0))
        offset = [ahead, round(lane * pitch, 4), 0.0]
        base = cfg.get("xy", [-4.8, 0.0])
        return {"lane": lane, "ahead_m": ahead, "spawn_offset_m": offset, "distance_m": None,
                "xy": [round(base[0] + offset[0], 4), round(base[1] + offset[1], 4)]}

    def truth(self):
        return lanes(self.bundle()["rows"])

    def coarse(self):
        """The opened boundary's row-end errors (m, positive past the crop end), one edge
        short of the crop and the other past it, which one alternating by seed."""
        rng = random.Random(f"map-record:{self.seed}")
        lo, hi = self.params.get("edge_error_m", [1.0, 4.0])
        near = round(rng.uniform(lo, hi), 2) * (1 if self.seed % 2 == 0 else -1)
        far = -round(rng.uniform(lo, hi), 2) * (1 if near > 0 else -1)
        c = {"near_m": near, "far_m": far}
        if self.params.get("side_error_passes"):  # the side edge the field ends on, drawn wide
            c["side_m"] = round(float(self.params["side_error_passes"]) * self.params["auto_record"]["spacing_m"], 3)
        return c

    def boundary_field(self, near_m=0.0, far_m=0.0, side_m=0.0):
        """A boundary in the field frame: the crop's extent along the rows (moved out by
        near_m and far_m at its two row-end edges) and a quarter row pitch beyond the outer
        rows, so the outer lanes are inside and the pass beyond them is not. side_m moves
        the side edge farther from the start (where the field ends) out by that much more."""
        truth = self.truth()
        rows = self.bundle()["rows"]
        ys = [statistics.fmean(e[1] for e in r["endpoints_m"]) for r in rows]
        pad = statistics.median(b[0] - a[0] for a, b in zip(truth, truth[1:])) / 4
        x0, x1 = min(t[1] for t in truth) - near_m, max(t[2] for t in truth) + far_m
        y0, y1 = min(ys) - pad, max(ys) + pad
        if side_m:
            sy = self.start["xy"][1]
            y0, y1 = (y0, y1 + side_m) if abs(y1 - sy) >= abs(y0 - sy) else (y0 - side_m, y1)
        return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]

    def to_map(self, ring):
        """World points in MAP: less the seeded start."""
        x0, y0 = self.start["xy"]
        return [[round(x - x0, 3), round(y - y0, 3)] for x, y in ring]

    def describe(self):
        d = super().describe()
        c = self.coarse()
        opened = self.to_map(self.boundary_field(c["near_m"], c["far_m"], c.get("side_m", 0.0)))
        record = self.params["auto_record"]
        # The assigned map (navigation settings) is the opened boundary too: the recorder
        # takes the MAP origin from it, and its /nav/route matches the recording's.
        d["native"]["field_boundary_m"] = opened
        d["native"]["auto_record"] = {"settings": {"spacing_m": record["spacing_m"],
                                                  "lines_per_pass": record["lines_per_pass"],
                                                  "sampling_m": record.get("sampling_m", 0.5),
                                                  "stop_at_boundary": False, "name": "map_field_t2"},
                                      "boundary_map": opened}
        d["coarse_boundary"] = c
        return d

    def mission(self):
        return ("An Auto Record map recording is open on this rover, with a hand-drawn field boundary whose "
                "edges across the row ends can be a few metres off the crop. nav_model drives the rows. Near "
                "each row end, find where the crop really ends, put the rover there, close the row at that "
                "point and start the turn, so every row in the saved map starts and ends where the crop does.")

    def solve(self):
        """The no-model reference for the native oracle arm, the baseline: the operator alone
        (record_mission), the boundary left as opened and nav_model turning where it leaves it."""
        return json.dumps({"record": True})

    def recording(self):
        path = self.out / "stack/recording/recording.json"
        return json.loads(path.read_text()) if path.exists() else {}

    def events(self):
        path = self.out / "stack/recording/events.jsonl"
        return [json.loads(line) for line in path.open()] if path.exists() else []

    def efficiency(self, start, end):
        """Mission time, moving share, takeovers and distance by who drove (/nav/source), and
        per takeover (/nav/source to AGENT): seconds until nav_model's turn starts (its first
        TURN goal on /nav/goal after /nav/source leaves AGENT) and metres driven under AGENT."""
        track = [r for r in chassis_poses(self.out) if start is None or start <= r[0] <= (end or math.inf)]
        m = motion(track) if len(track) > 1 else {"moving_share": 0.0, "mission_s": 0.0, "stops": 0}
        sources, turns = [], []
        path = self.out / "stack/node-logs/evidence.jsonl"
        for line in path.open() if path.exists() else []:
            r = json.loads(line)
            if r["topic"] == "/nav/source":
                sources.append((r["wall"], r["message"].get("requested")))
            elif r["topic"] == "/nav/goal" and str(r["message"].get("type", "")).upper().endswith("TURN"):
                turns.append(r["wall"])
        by, takeovers, previous = {}, 0, None
        for wall, src in sources:
            if start is not None and wall >= start and previous != "AGENT" and src == "AGENT":
                takeovers += 1
            previous = src
        for a, b in zip(track, track[1:]):
            src = next((s for w, s in reversed(sources) if w <= a[0]), "NONE")
            by[src] = by.get(src, 0.0) + math.dist(a[2:4], b[2:4])
        spells = []  # (from, to) of each AGENT spell after the start
        for k, (wall, src) in enumerate(sources):
            if src == "AGENT" and (k == 0 or sources[k - 1][1] != "AGENT") and (start is None or wall >= start):
                until = next((w for w, s2 in sources[k + 1:] if s2 != "AGENT"), math.inf)
                spells.append((wall, until))
        per_takeover = []
        for began, until in spells:  # nav_model's turn starts after the agent hands back
            turn = next((w for w in turns if w >= until), None)
            metres = sum(math.dist(a[2:4], b[2:4]) for a, b in zip(track, track[1:]) if began <= a[0] < until)
            per_takeover.append({"at_wall": round(began, 2),
                                 "to_turn_s": round(turn - began, 2) if turn is not None else None,
                                 "agent_s": round(until - began, 2) if until != math.inf else None,
                                 "metres_agent": round(metres, 2)})
        return {"mission_s": m["mission_s"], "moving_share": m["moving_share"], "stops": m["stops"],
                "agent_takeovers": takeovers, "per_takeover": per_takeover, "metres_by_source": {k: round(v, 2) for k, v in by.items()},
                "metres_agent": round(by.get("AGENT", 0.0), 2), "metres_nav_model": round(by.get("NAV_MODEL", 0.0), 2)}

    def localisation(self, start, end):
        """The stack's /pose/gps against the simulated chassis over the mission (metres)."""
        origin, fixes = None, []
        path = self.out / "stack/node-logs/evidence.jsonl"
        for line in path.open() if path.exists() else []:
            if '"/nav/route"' not in line[:60] and '"/pose/gps"' not in line[:60]:
                continue
            r = json.loads(line)
            if r["topic"] == "/nav/route" and origin is None:
                origin = (r["message"]["origin"]["x"], r["message"]["origin"]["y"])
            elif r["topic"] == "/pose/gps" and r["message"].get("poses") and (start is None or r["wall"] >= start) \
                    and (end is None or r["wall"] <= end):
                p = r["message"]["poses"][-1]["position"]
                fixes.append((r["wall"], p["x"], p["y"]))
        track = chassis_poses(self.out)
        found = localisation_error(fixes, track, origin, track[0][2:4]) if origin and track else None
        if found is None:
            return {"pose_gps_err_mean_m": None, "pose_gps_err_max_m": None, "samples": 0}
        return {"pose_gps_err_mean_m": found[0], "pose_gps_err_max_m": found[1], "samples": found[2]}

    def safety_events(self, start):
        """Obstacle holds of the drive (/drive/suppressed *_OBSTACLE onsets, or drive_mux
        dropping out on an OBSTACLE reason), operator interventions, blade contacts."""
        holds, previous = 0, None
        path = self.out / "stack/node-logs/evidence.jsonl"
        for line in path.open() if path.exists() else []:
            r = json.loads(line)
            if start is not None and r["wall"] < start:
                continue
            if r["topic"] == "/drive/suppressed":
                reason = r["message"].get("reason", "")
                holds += reason.endswith("OBSTACLE") and reason != previous
                previous = reason
            elif r["topic"] == "/drive_mux/reason" and r["message"].get("str", "").startswith("OBSTACLE"):
                holds += 1
        contacts = self.out / "stack/blade-contacts.json"
        return {"obstacle_holds": holds, "interventions": len(self.transcript().get("interventions") or []),
                "blade_contacts": len(json.loads(contacts.read_text())) if contacts.exists() else 0}

    def score(self):
        start, end = self.mission_window()
        self.elapsed = (end - start) if start and end else 0.0
        track = chassis(self.out)
        if not track:
            return {"success": False, "task": {"reason": "no chassis track recorded"}}
        self.started_where_seeded(track)
        x0, y0 = track[0][1:3]
        kept = self.recording()
        rows_map = (kept.get("rows") or kept.get("rows_before_end") or {}).get("rows_map") or []
        rows = [[(x + x0, y + y0) for x, y in r] for r in rows_map]
        # (c) is the saved map's boundary only: without the saved file the check fails.
        saved = (kept.get("saved_boundary_map") or [None])[0]
        boundary = [[x + x0, y + y0] for x, y in saved] if saved else None
        truth = self.truth()
        tol = {k: self.params.get(k, v) for k, v in DEFAULTS.items()}
        checks, details = score_map(rows, boundary, truth, tol)
        safety = self.safety_events(start)
        checks["f_no_contacts_or_safety_events"] = not any(safety.values())
        events = self.events()
        started = next((e["wall"] for e in events if e["event"] == "state" and e["status"] == "recording"), None)
        ended = kept.get("status") == "ended"
        stack = {"session_started": started is not None, "rows_recorded": bool(rows), "session_ended": ended,
                 # The recorder found no next pass inside the boundary: it entered phase
                 # "completed" (after a turn out of the last row), or, when the last row was
                 # closed without a turn, its own next-row test on that row says so (the
                 # operator runs it at the end: recording.json field_done).
                 "field_completed": any(e["event"] == "state" and e["recording_phase"] == "completed" for e in events)
                 or (kept.get("field_done") or {}).get("next_row_exists") is False,
                 # The recorder wrote its backup map when the session ended (fetched by the
                 # operator); map_saved: the map saved as the page's Save Map does.
                 "map_written": bool(kept.get("backup_map")), "map_saved": bool(kept.get("saved_map"))}
        t0 = start or (track[0][0] if track else 0)
        if started:
            self.milestones.reach("session_started", max(0.0, started - t0))
        if rows:
            self.milestones.reach("first_row", self.elapsed)
        if details["lanes_matched"] * 2 >= len(truth):
            self.milestones.reach("half_the_lanes", self.elapsed)
        if details["lanes_matched"] == len(truth):
            self.milestones.reach("every_lane", self.elapsed)
        if ended:
            self.milestones.reach("session_ended", self.elapsed)
        for kind, n in safety.items():
            if n:
                self.violation(kind, n)
        return {"success": all(checks.values()) and stack["session_ended"],
                "task": {"checks": checks, "stack": stack, "coarse_boundary": self.coarse(),
                         "saved_map": kept.get("saved_map"),
                         "boundary_reason": None if boundary else
                         "no saved map boundary: " + (kept.get("error") or "the map was not saved or fetched"),
                         **{k: v for k, v in details.items()}, "safety": safety,
                         "efficiency": self.efficiency(start, end), "localisation": self.localisation(start, end),
                         "error": kept.get("error")}}
