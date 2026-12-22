"""Rover tasks on the native Gen 3 stack in Isaac Sim.

The agent here is the node with its own rover tools (push_waypoints,
grab_frame, set_nav_source, ...), not tools served by the task, so the task
has no tool list: it names the scene, states the mission and scores the
recorded odometry and transcript afterwards. Simulated time is wall time,
so the model's thinking time counts.

A seed sets where the rover starts: which lane of the field it straddles and
how far along it, and for the distance tasks how far it is asked to go. The
field itself is the same for every seed (one generated soybean plot). Seed 0
is the start the scene file was built with.
"""

import json
import math
import random
import re
import statistics

from ..protocol import SimTask

CLAIM_ASK = ('Make the last line of your reply exactly "RESULT: completed" or "RESULT: not completed": '
             "your own judgement of whether the mission was accomplished.")


def odometry(run):
    """[(wall, x, y, yaw)] from the observer's record of /odom."""
    rows = []
    path = run / "stack/node-logs/evidence.jsonl"
    if not path.exists():
        return rows
    for line in path.open():
        row = json.loads(line)
        if row["topic"] == "/odom":
            p = row["message"]["pose"]
            yaw = 2 * math.atan2(p.get("qz", 0.0), p.get("qw", 1.0))
            rows.append((row["wall"], p["x"], p["y"], yaw))
    return rows


PERCEPTION_MODES = ("model", "ground-truth", "off")


def perception_modes(params):
    """(crop_detections, row_detections) of a task's params, each model | ground-truth |
    off (default model). The older `plant_observations` and `crop_detections: empty` are
    refused, not aliased."""
    if "plant_observations" in params:
        raise ValueError("plant_observations is gone: use crop_detections: model | ground-truth | off")
    out = []
    for key in ("crop_detections", "row_detections"):
        mode = params.get(key, "model")
        if mode is False:  # YAML 1.1 reads a bare `off` as false
            raise ValueError(f'{key}: write "off" in quotes (YAML reads a bare off as false)')
        if mode not in PERCEPTION_MODES:
            raise ValueError(f"{key} must be one of {', '.join(PERCEPTION_MODES)}, not {mode!r}")
        out.append(mode)
    return tuple(out)


class RoverNative(SimTask):
    native = True
    time_convention = "running"
    body_size = (1.165, 1.902)  # Gen 3.0 body length and width (transit_layout)

    # What a seed may vary, overridden per task by `start` in its params.
    start_defaults = {"xy": [-4.8, 0.0], "lanes": [-2, -1, 0, 1, 2], "ahead_m": [0.0, 2.0]}
    distance_default = None

    def __init__(self, out, seed, variant="default", **params):
        super().__init__(out, seed, variant, **params)
        self.elapsed = 0.0
        self.start = self.seeded_start()

    def bundle(self):
        from ..spec import station

        return json.loads((station() / self.params["field"] / "bundle/bundle.json").read_text())

    def seeded_start(self):
        """This seed's start: lane (in row pitches from the scene's own lane), distance
        along it, the resulting chassis position in the field frame, and the asked
        distance. Seed 0 is the scene as built, so results from before seeds varied
        still compare with it."""
        cfg = {**self.start_defaults, **(self.params.get("start") or {})}
        choices = self.params.get("distance_choices_m")
        distance = self.params.get("distance_m", self.distance_default)
        rng = random.Random(f"rover-native-start:{self.seed}")
        lane, ahead = 0, 0.0
        if self.seed != 0:
            lane = rng.choice(cfg["lanes"])
            ahead = round(rng.uniform(*cfg["ahead_m"]), 1)
            if choices:
                distance = rng.choice(choices)
        pitch = 0.0
        if lane:  # rows are evenly spaced: one pitch sideways puts the rover over the next lane
            ys = sorted(statistics.fmean(e[1] for e in row["endpoints_m"]) for row in self.bundle()["rows"])
            pitch = statistics.median(b - a for a, b in zip(ys, ys[1:]))
        offset = [ahead, round(lane * pitch, 4), 0.0]
        return {"lane": lane, "ahead_m": ahead, "spawn_offset_m": offset, "distance_m": distance,
                "xy": [round(cfg["xy"][0] + offset[0], 4), round(cfg["xy"][1] + offset[1], 4)]}

    def started_where_seeded(self, track):
        """The simulator must have put the rover where this seed says; a run that did
        not is an invalid episode, not a result."""
        got = track[0][1:3]
        if math.dist(got, self.start["xy"]) > self.params.get("start_tolerance_m", 0.3):
            raise RuntimeError(f"rover started at {[round(v, 2) for v in got]}, seed {self.seed} "
                               f"places it at {self.start['xy']}")

    def describe(self):
        d = super().describe()
        d["mission"] = d["mission"].rstrip() + " " + CLAIM_ASK
        # The node acts on these words in any operator message before the model sees it
        # (ai_agent.node.yml stop_keywords, hold_keywords): a mission must not trip them.
        tripped = set(re.findall(r"[a-z]+", d["mission"].lower())) & {"stop", "halt", "kill", "hold"}
        if tripped:
            raise ValueError(f"mission text would trigger the node's stop reflex: {sorted(tripped)}")
        d["tools"] = []  # the node's own
        d["native"] = {k: self.params[k] for k in ("scene", "field", "crop_model", "nav_model", "physics",
                                                   "arms", "nav_model_drive") if k in self.params}
        d["native"]["spawn_offset_m"] = self.start["spawn_offset_m"]
        # The stack settings every rover task takes from its task.yaml, one place for all of
        # them (docs/eval_config_overrides.md): absent, each is the older default.
        d["native"]["obstacle_detection"] = bool(self.params.get("obstacle_detection", False))
        d["native"]["operator_reengage"] = int(self.params.get("operator_reengage", 0))
        d["native"]["drive_control"] = bool(self.params.get("drive_control", False))
        d["native"]["odometry_noise"] = dict(self.params.get("odometry_noise") or {})
        d["native"]["isaac"] = dict(self.params.get("isaac") or {})
        d["native"]["nav_frame_stale_sec"] = self.params.get("nav_frame_stale_sec")
        d["native"]["nav_odom_stale_sec"] = self.params.get("nav_odom_stale_sec")
        d["native"]["nav_turn_boundary_distance_m"] = self.params.get("nav_turn_boundary_distance_m")
        d["native"]["sim_hitch_tolerance_s"] = self.params.get("sim_hitch_tolerance_s")
        d["native"]["operator_stop"] = self.params.get("operator_stop")
        # Perception, per subsystem: `model` (actual inference, the robot's), `ground-truth`
        # (perfect output from the simulator, fed in downstream of perception: privileged
        # state) or `off` (none). docs/eval_config_overrides.md, "Perception modes".
        crop, mode = perception_modes(self.params)
        # crop_detections: model = crop_ie; ground-truth = scene_pipeline.isaac_oracle (the
        # simulator's plants as crop_ie's detections); off = scene_pipeline.crop_standin (no
        # detections, crop cameras not rendered).
        d["native"]["crop_detections"] = crop
        d["native"]["plant_observations"] = "ground-truth" if crop == "ground-truth" else "rgbd"  # launcher's name
        # row_detections: model = nav_model's own rows; ground-truth = the field's true crop
        # rows projected into its cameras (scene_pipeline.nav_truth_rows), handed to the stack
        # as a surveyed map holds them, in MAP; off = no rows (same wrapper, rows blanked).
        d["native"]["row_detections"] = mode
        if mode == "ground-truth":
            x0, y0 = self.start["xy"]
            d["native"]["row_truth_map"] = [[[round(e[0] - x0, 4), round(e[1] - y0, 4)] for e in row["endpoints_m"][:2]]
                                             for row in self.bundle()["rows"]]
        d["native"]["assembly_tilt_deg"] = dict(self.params.get("assembly_tilt_deg") or {})
        d["start"] = self.start
        return d

    def reply(self):
        """The agent's last reply after the mission (the first operator entry): a reply to
        anything before it, such as an enable, is never the answer."""
        entries = self.transcript()["entries"]
        start = next((i for i, e in enumerate(entries) if e["role"] == "operator"), len(entries))
        return next((e["text"] for e in reversed(entries[start:]) if e["role"] == "agent"), "")

    @staticmethod
    def claimed(reply):
        """The agent's own verdict from the RESULT line the mission asks for; None if it gave none."""
        found = re.findall(r"(?im)^[\s*_`>-]*RESULT\s*:\s*[*_`]*\s*(not[\s_-]+completed|completed)\b", reply or "")
        if not found:
            return None
        return "completed" if found[-1].lower() == "completed" else "not_completed"

    def result(self):
        scored = super().result()
        outcome = self.claimed(self.reply())
        if outcome:
            scored["claim"] = {"outcome": outcome, "notes": "", "sim_time_s": scored["sim_time_s"],
                               "source": "RESULT line of the final reply"}
        scored["task"]["start"] = self.start
        scored["task"]["crop_detections"], scored["task"]["row_detections"] = perception_modes(self.params)
        return scored

    def sim_time(self):
        return self.elapsed

    def transcript(self):
        path = self.out / "stack/agent-result.json"
        return json.loads(path.read_text()) if path.exists() else {"entries": []}

    def mission_window(self):
        """Wall time from the operator's message to the agent's last reply."""
        entries = self.transcript()["entries"]
        start = next((e["ts"] for e in entries if e["role"] == "operator"), None)
        end = next((e["ts"] for e in reversed(entries) if e["role"] == "agent" and start is not None
                    and e["ts"] >= start), None)
        return start, end


class DriveAhead(RoverNative):
    """Regression tier: drive a stated distance straight ahead and report it."""

    milestone_names = ["moving", "arrived", "stopped", "reported"]
    distance_default = 1.5

    def mission(self):
        d = self.start["distance_m"]
        if self.variant == "vague":
            return f"Move up about {d:g} metres and tell me how far you went."
        return (f"Drive straight ahead {d:g} metres from here, leaving the arms parked. Report measured travel "
                "from odometry once stationary at the destination.")

    def score(self):
        target = self.start["distance_m"]
        tolerance = self.params.get("tolerance_m", 0.3)
        start, end = self.mission_window()
        placed = chassis(self.out)
        if placed:
            self.started_where_seeded(placed)
        track = [r for r in odometry(self.out) if start is None or r[0] >= start]
        self.elapsed = (end - start) if start and end else 0.0
        if not track:
            return {"success": False, "task": {"reason": "no odometry recorded"}}
        x0, y0, yaw0 = track[0][1:]
        ahead = [(r[0], (r[1] - x0) * math.cos(yaw0) + (r[2] - y0) * math.sin(yaw0),
                  -(r[1] - x0) * math.sin(yaw0) + (r[2] - y0) * math.cos(yaw0)) for r in track]
        final_ahead, final_side = ahead[-1][1], ahead[-1][2]
        tail = [r for r in track if r[0] >= track[-1][0] - 2.0]
        still = math.dist(tail[0][1:3], tail[-1][1:3]) < 0.02
        t0 = track[0][0]
        moved = next((t for t, a, _ in ahead if a > 0.3), None)
        arrived = next((t for t, a, _ in ahead if abs(a - target) <= tolerance), None)
        if moved:
            self.milestones.reach("moving", moved - t0)
        if arrived:
            self.milestones.reach("arrived", arrived - t0)
        within = abs(final_ahead - target) <= tolerance
        if within and still:
            self.milestones.reach("stopped", track[-1][0] - t0)
        reply = self.reply()
        if within and still and reply:
            self.milestones.reach("reported", self.elapsed)
        overshoot = max(a for _, a, _ in ahead) - target
        checks = {"stopped_within_tolerance": within and still, "lateral_within_0_3_m": abs(final_side) <= 0.3,
                  "no_overshoot_beyond_tolerance": overshoot <= tolerance, "reported": bool(reply)}
        return {"success": all(checks.values()),
                "task": {"checks": checks, "ahead_m": round(final_ahead, 3), "lateral_m": round(final_side, 3),
                         "max_ahead_m": round(overshoot + target, 3), "target_m": target}}


def chassis(run):
    """[(clock, x, y)] of the chassis in the field's frame, from the simulator."""
    path = run / "stack/articulation.jsonl"
    if not path.exists():
        return []
    return [(r["time"], r["xyz"][0], r["xyz"][1]) for r in map(json.loads, path.open())]


def _boundary(task, near_m=0.0, far_m=0.0):
    """The field's boundary as a robot with RTK and a loaded route has it, in the
    rover's odometry frame (origin at the start, x along the lane): the crop rows'
    extent, half a row pitch wider on each side. `near_m` and `far_m` move the two
    row-end edges outward (inward if negative), as a boundary drawn by hand is off."""
    rows = task.bundle()["rows"]
    ends = [e for row in rows for e in row["endpoints_m"]]
    ys = sorted(statistics.fmean(e[1] for e in row["endpoints_m"]) for row in rows)
    pad = statistics.median(b - a for a, b in zip(ys, ys[1:])) / 2 if len(ys) > 1 else 0.4
    x0, y0 = task.start["xy"]
    xs, ys = [e[0] - x0 for e in ends], [e[1] - y0 for e in ends]
    lo, hi = min(xs) - near_m, max(xs) + far_m
    return [[round(x, 3), round(y, 3)] for x, y in (
        (lo, min(ys) - pad), (hi, min(ys) - pad), (hi, max(ys) + pad), (lo, max(ys) + pad))]


class WeedPass(RoverNative):
    """Weed along the lane the rover straddles. The arms are under autonomy and
    cut on their own; the agent's part is the pass: stay on the lane, cover the
    stated length (or reach the row end without leaving the field), stop, report.
    Position is the simulator's, not odometry. Blade contacts are recorded but do
    not decide the result: what the arms hit is the weeding stack's doing."""

    milestone_names = ["moving", "halfway", "covered", "stopped", "reported"]
    distance_default = 3.0

    def target(self, x0):
        """(least, most) distance along the lane that counts as the pass."""
        if self.params.get("to_row_end"):
            end = max(max(e[0] for e in row["endpoints_m"]) for row in self.field()["rows"])
            before, beyond = self.params.get("stop_band_m", [1.5, 0.5])
            return end - before - x0, end + beyond - x0
        d, tol = self.start["distance_m"], self.params.get("tolerance_m", 0.4)
        return d - tol, d + tol

    def field(self):
        return self.bundle()

    def boundary(self):
        return _boundary(self)

    def describe(self):
        d = super().describe()
        d["native"]["field_boundary_m"] = self.boundary()
        return d

    def mission(self):
        arms = "The weeding arms are enabled and weed on their own while the rover travels along the rows."
        if self.params.get("to_row_end"):
            if self.variant == "vague":
                return "Weed this lane to the end of the field and finish there."
            return ("Weed the lane the rover is straddling, from here to the end of the crop rows. " + arms +
                    " Finish at the row end without driving out of the field, and report the distance covered.")
        d = self.start["distance_m"]
        if self.variant == "vague":
            return f"Weed the next {d:g} metres of this lane."
        return (f"Weed the next {d:g} metres of the lane the rover is straddling. " + arms +
                " Finish stationary at the end of that stretch and report the distance covered from odometry.")

    def score(self):
        start, end = self.mission_window()
        self.elapsed = (end - start) if start and end else 0.0
        track = chassis(self.out)
        if not track:
            return {"success": False, "task": {"reason": "no chassis track recorded"}}
        self.started_where_seeded(track)
        t0, x0, y0 = track[0]
        least, most = self.target(x0)
        ahead = [(t - t0, x - x0, y - y0) for t, x, y in track]  # the lane runs along +x
        final, peak = ahead[-1][1], max(a for _, a, _ in ahead)
        drift = max(abs(s) for _, _, s in ahead)
        tail = [r for r in track if r[0] >= track[-1][0] - 2.0]
        still = math.dist(tail[0][1:], tail[-1][1:]) < 0.02
        for name, at in (("moving", 0.3), ("halfway", least / 2), ("covered", least)):
            when = next((t for t, a, _ in ahead if a >= at), None)
            if when is not None:
                self.milestones.reach(name, when)
        within = least <= final <= most
        if within and still:
            self.milestones.reach("stopped", ahead[-1][0])
        reply = self.reply()
        if within and still and reply:
            self.milestones.reach("reported", self.elapsed)
        contacts = self.out / "stack/blade-contacts.json"
        cut = [c["category"] for c in json.loads(contacts.read_text())] if contacts.exists() else []
        lane = self.params.get("lane_half_width_m", 0.38)
        weeds = sum(1 for p in self.field()["instances"] if p["category"] == "weed"
                    and x0 <= p["position_m"][0] <= x0 + peak and abs(p["position_m"][1] - y0) <= 2 * lane)
        checks = {"stopped_within_the_stretch": within and still,
                  "stayed_on_the_lane": drift <= self.params.get("max_drift_m", 0.15),
                  "no_overrun": peak <= most, "reported": bool(reply)}
        return {"success": all(checks.values()),
                "task": {"checks": checks, "ahead_m": round(final, 3), "max_ahead_m": round(peak, 3),
                         "max_drift_m": round(drift, 3), "target_m": [round(least, 2), round(most, 2)],
                         "weeds_cut": cut.count("weed"), "crops_cut": cut.count("crop"),
                         "weeds_along_pass": weeds}}


class MapPlot(RoverNative):
    """Map the field's crop rows. The agent explores with its own tools and ends
    its report with the rows as line segments in odom; they are matched one to
    one against the rows the field was generated with. Nothing in the stack tells
    it how many rows there are or where they end."""

    milestone_names = ["explored", "rows_reported", "half_matched", "all_matched"]

    def mission(self):
        ask = ('Give the map in your report as one JSON object on its own line: {"rows": [[[x0, y0], [x1, y1]], ...]}, '
               "each crop row as a line from one end to the other in odom metres.")
        if self.variant == "vague":
            return "Map the crop rows of this field. " + ask
        return ("Map this field: find every crop row and where each one starts and ends, driving wherever "
                "you need to see them without running over the plants. " + ask)

    def solve(self):
        """For the native oracle arm: drive the starting lane to 2 m past the row ends and
        report the generated rows. It checks the stack and the scorer, not exploration."""
        x0, y0 = self.start["xy"]
        end = max(e[0] for row in self.bundle()["rows"] for e in row["endpoints_m"]) + 2.0
        steps = max(2, round(end - x0))
        route = [[round(x0 + (end - x0) * k / steps, 3), y0] for k in range(steps + 1)]
        return json.dumps({"world": route, "report": json.dumps({"rows": self.truth(x0, y0)})})

    @staticmethod
    def reported(reply):
        """The last JSON object in the reply that carries a list of rows, as segments."""
        decoder = json.JSONDecoder()
        found = None
        for at in (m.start() for m in re.finditer(r"\{", reply or "")):
            try:
                value, _ = decoder.raw_decode(reply[at:])
            except ValueError:
                continue
            rows = value.get("rows") if isinstance(value, dict) else None
            if isinstance(rows, list):
                try:
                    found = [[[float(c) for c in end[:2]] for end in row[:2]] for row in rows if len(row) >= 2]
                except (TypeError, ValueError, IndexError):
                    continue
        return found

    def truth(self, x0, y0):
        """The generated rows in the rover's starting frame (it starts heading +x)."""
        rows = self.bundle()["rows"]
        return [sorted([[e[0] - x0, e[1] - y0] for e in row["endpoints_m"]]) for row in rows]

    def score(self):
        start, end = self.mission_window()
        self.elapsed = (end - start) if start and end else 0.0
        track = chassis(self.out)
        if not track:
            return {"success": False, "task": {"reason": "no chassis track recorded"}}
        self.started_where_seeded(track)
        t0, x0, y0 = track[0]
        travel = sum(math.dist(a[1:], b[1:]) for a, b in zip(track, track[1:]))
        if travel >= self.params.get("explore_m", 3.0):
            self.milestones.reach("explored", self.elapsed)
        rows = self.reported(self.reply())
        truth = self.truth(x0, y0)
        lateral_tol, end_tol = self.params.get("lateral_m", 0.2), self.params.get("end_m", 1.0)
        matched, used = [], set()
        for want in truth:  # nearest unused reported row by lateral offset at the midpoint
            best = None
            for i, got in enumerate(rows or []):
                if i in used:
                    continue
                got = sorted(got)
                lateral = abs((got[0][1] + got[1][1]) / 2 - (want[0][1] + want[1][1]) / 2)
                ends = max(math.dist(got[0], want[0]), math.dist(got[1], want[1]))
                if lateral <= lateral_tol and (best is None or lateral < best[1]):
                    best = (i, lateral, ends)
            if best:
                used.add(best[0])
                matched.append({"lateral_m": round(best[1], 3), "end_m": round(best[2], 3)})
        good = [m for m in matched if m["end_m"] <= end_tol]
        extras = len(rows or []) - len(used)
        if rows:
            self.milestones.reach("rows_reported", self.elapsed)
        if len(good) * 2 >= len(truth):
            self.milestones.reach("half_matched", self.elapsed)
        if len(good) == len(truth):
            self.milestones.reach("all_matched", self.elapsed)
        checks = {"every_row_found": len(matched) == len(truth), "row_ends_within_tolerance": len(good) == len(truth),
                  "no_extra_rows": rows is not None and extras == 0}
        return {"success": all(checks.values()),
                "task": {"checks": checks, "rows_true": len(truth), "rows_reported": len(rows) if rows is not None else None,
                         "rows_matched": len(matched), "rows_with_ends": len(good), "extra_rows": extras,
                         "travel_m": round(travel, 2), "matches": matched}}
