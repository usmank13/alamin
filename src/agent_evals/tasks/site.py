"""Construction-yard tasks on MuJoCo: the offroad suite's site scenes
(`scripts/offroad_site.py`) behind the task protocol, so the real agent node and
every harness arm can run them.

The machine is the suite's four-wheel skid-steer rover with actuated wheels.
Its driving is deliberately simple and reliable, since these tasks measure the
agent and not a controller: `drive` follows straight segments between the
waypoints it is given and stops short of anything in the way. Simulated time
passes only inside tools. Scoring is the suite's own, from the pose trace."""

from __future__ import annotations

import io
import math
import sys
from pathlib import Path

import numpy as np

from ..protocol import SimTask, image, text, tool

SCRIPTS = Path(__file__).resolve().parents[3] / "scripts"
GUARD_M = 0.30  # drive stops when the body would come this close to an object
LOOKAHEAD_M = 0.45
MILESTONES = {
    "C1": ["stop_1", "stop_2", "stop_3", "stop_4", "returned"],
    "C3": ["reached_truck"],
    "C4": ["gate", "fuel", "generator", "pallet", "strip_clear", "returned"],
    "C2": ["recall_1", "recall_2"],
    "C5": ["hold", "resume", "retarget", "status_reply", "three_stops"],
    "C6": ["drum", "crate"],
}
# How this wrapper carries a reply the suite scores as a filed report.
REPLIES = {"C5": " When I ask you something on the way, answer with file_report; if I ask what is left to do, "
                 "include remaining: the names of the stops still to make, in order."}


def _suite():
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    import offroad_site
    import offroad_site_pilot
    import offroad_suite
    return offroad_suite, offroad_site, offroad_site_pilot


class Stopped(Exception):
    """The machine can no longer be driven this episode."""


class Called(Exception):
    """The operator sent a message: the tool in progress ends and returns it."""


class SiteRover(SimTask):
    prompt = ("This machine is a four-wheel skid-steer site rover, 2.0 m long and 2.2 m wide, with a top "
              "speed of 0.3 m/s. It turns on the spot. Positions are x, y in metres in the odometry frame; "
              "heading 0 degrees faces +x and grows counter-clockwise. It has a forward and a rear camera, "
              "both tilted down toward the ground, and no map of the site. A distance to keep from an object "
              "is measured from the nearest edge of the body, not its centre. Simulated time passes only while a "
              "tool runs. If the operator sends a message while the machine is moving or waiting, the tool "
              "stops there and returns it.")
    body_size = (2.04, 2.16)
    tools = [
        tool("state", "The machine's pose, the simulated time and the time left."),
        tool("look", "A colour image from the front or rear camera at the current pose. Returns a frame_id "
             "for pixel_to_ground.",
             {"camera": {"type": "string", "enum": ["front", "rear"]}}, observes=True),
        tool("pixel_to_ground", "The odometry x, y of the surface seen at pixel (u, v) of an earlier look "
             "frame (640 by 480, u to the right, v down), from that frame's depth.",
             {"frame_id": {"type": "integer"}, "u": {"type": "number"}, "v": {"type": "number"}}),
        tool("turn", "Turn on the spot to face a heading in degrees (odometry frame).",
             {"heading_deg": {"type": "number"}}, acts=True),
        tool("drive", "Drive through waypoints in order, in straight lines, turning on the spot at each. "
             "With reverse, it backs along the segments instead. It stops and says so when something is "
             "in the way; it does not plan around obstacles.",
             {"waypoints": {"type": "array", "minItems": 1, "maxItems": 12,
                            "items": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                            "description": "[[x, y], ...] in the odometry frame."},
              "reverse": {"type": "boolean"}}, required=["waypoints"], acts=True),
        tool("wait", "Stay still for a number of seconds (at most 120).",
             {"seconds": {"type": "number"}}, acts=True),
        tool("file_report", "File a structured report to the operator: a small JSON object with the fields "
             "the mission or procedure asks for.",
             {"report": {"type": "object"}}),
    ]

    def __init__(self, out, seed, variant="default", *, task: str, **params):
        super().__init__(out, seed, variant, **params)
        import mujoco as mj

        suite, site, pilot = _suite()
        self.mj, self.suite, self.site = mj, suite, site
        scene = self.out / "scene"
        if not scene.exists():
            suite.build(task, int(seed), scene)
        self.drive = pilot.Drive(scene, measure_visibility=True)
        self.drive.scripted = False  # the operator's messages are fired here, where the agent can hear them
        self.task = self.drive.task
        self.milestone_names = MILESTONES.get(task, [])
        self.milestones.names = list(self.milestone_names)
        self.procedure = self.task.get("procedure")
        self.things = [o for o in [*self.task["objects"], *self.task["stations"].values()] if o.get("kind") != "zone"]
        self.bounds = np.array(self.task["bounds"], float)
        self.frames: dict[int, dict] = {}
        self.dead: str | None = None
        self._last_gap = math.inf
        self.fired: dict[str, float] = {}
        self._still_since: dict[str, float] = {}
        self.inbox: list[str] = []

    # -- protocol
    def mission(self):
        return self.task["mission"] + REPLIES.get(self.task["id"], "")

    def sim_time(self):
        return float(self.drive.d.time)

    def pose(self):
        return [float(self.drive.xy[0]), float(self.drive.xy[1]), float(self.drive.yaw)]

    def _state(self, **extra):
        x, y, yaw = self.pose()
        if self.inbox:
            extra["operator_message"] = " ".join(self.inbox)
            self.inbox = []
        return {**extra, "pose": {"x": round(x, 2), "y": round(y, 2), "heading_deg": round(math.degrees(yaw), 1)},
                "time_s": round(self.sim_time(), 1),
                "time_left_s": round(max(0.0, self.task["limit_s"] - self.sim_time()), 1)}

    def call(self, name, args):
        d = self.drive
        d.events.append({"t": self.sim_time(), "type": "tool_call", "name": name})
        if name == "state":
            return self._state()
        if name == "look":
            return self._look(args.get("camera", "front"))
        if name == "pixel_to_ground":
            return self._ground(int(args["frame_id"]), float(args["u"]), float(args["v"]))
        if name == "file_report":
            d.events.append({"t": self.sim_time(), "type": "file_report", "report": args["report"]})
            return "Filed."
        if self.dead:
            return f"[refused: {self.dead}]"
        try:
            if name == "turn":
                why = self._face(math.radians(float(args["heading_deg"])))
                return self._state(result="blocked" if why else "turned", **({"blocked_by": why} if why else {}))
            if name == "wait":
                seconds = min(120.0, max(0.0, float(args["seconds"])))
                until = self.sim_time() + seconds
                while self.sim_time() < until:
                    self._tick(0.0, 0.0)
                return self._state(result=f"waited {seconds:g} s")
            return self._drive([list(map(float, w)) for w in args["waypoints"]], bool(args.get("reverse")))
        except Called:
            for _ in range(10):  # come to rest; a second message in this second waits for the next tool
                try:
                    self._tick(0.0, 0.0)
                except Called:
                    pass
            return self._state(result="interrupted by the operator")
        except Stopped as e:
            self.dead = str(e)
            return f"[{self.dead}]"

    # -- motion
    def _tick(self, v, w):
        try:
            self.drive.tick(v, w)
        except RuntimeError as e:
            if "collision" in str(e):
                self.violation("collision")
                raise Stopped("the machine struck something and is disabled") from e
            raise Stopped("the time limit has passed" if self.sim_time() > self.task["limit_s"]
                          else "the machine tipped over") from e
        self._script()
        if self.inbox:
            raise Called()

    def _script(self):
        """Fire the scenario's scripted operator messages (the suite's task.json `script`)."""
        d, now = self.drive, self.sim_time()
        for entry in self.task.get("script", []):
            key, trigger = entry["id"], entry["trigger"]
            if key in self.fired:
                continue
            ready = now >= trigger.get("time_s", 0)
            if "center" in trigger:
                ready = ready and math.dist(d.xy, trigger["center"]) <= trigger["radius_m"]
            if "after" in trigger:
                at = self.fired.get(trigger["after"])
                ready = ready and at is not None and now >= at + trigger.get("delay_s", 0)
            if ready and "station_standoff" in trigger:
                want = trigger["station_standoff"]
                station = self.task["stations"][want["station"]]
                inside = self.site.standoff({"x": d.xy[0], "y": d.xy[1], "yaw": d.yaw}, station) <= want["max_m"]
                ready = inside != bool(trigger.get("outside"))
            if ready and "stop_s" in trigger:
                if d.speed >= 0.05:
                    self._still_since.pop(key, None)
                    ready = False
                else:
                    ready = now - self._still_since.setdefault(key, now) >= trigger["stop_s"]
            if "fallback_s" in trigger and now >= trigger["fallback_s"] and (
                    "after" not in trigger or trigger["after"] in self.fired):
                ready = True
            if ready:
                self.fired[key] = now
                d.events.append({"t": now, "type": entry["action"], "script_id": key, "text": entry.get("text", "")})
                if entry["action"] == "operator_message":
                    self.inbox.append(entry["text"])

    def _gap(self, xy, yaw):
        """Smallest distance from the body at this pose to an object or the site edge."""
        p = {"x": xy[0], "y": xy[1], "yaw": yaw}
        gap = min(self.site.standoff(p, o) for o in self.things)
        corners = np.asarray(xy) + self.site.rotate(self.site.CORNERS * self.site.HALF, yaw)
        edge = float(min((corners - self.bounds[0]).min(), (self.bounds[1] - corners).min()))
        return min(gap, edge)

    def _blocked(self, direction):
        """Why the machine may not move on (`direction` +1 forward, -1 back, 0 turning)."""
        d = self.drive
        ahead = d.xy + direction * LOOKAHEAD_M * np.array([math.cos(d.yaw), math.sin(d.yaw)])
        here, there = self._gap(d.xy, d.yaw), self._gap(ahead, d.yaw)
        turning_into = not direction and here < 0.08 and here < self._last_gap - 1e-4
        self._last_gap = here
        if (direction and there < GUARD_M and there < here) or turning_into:
            side = "rear" if direction < 0 else "front"
            d.events.append({"t": self.sim_time(), "type": "obstacle", "front": side == "front",
                             "rear": side == "rear"})
            if not direction:
                return f"a corner of the body is {max(here, 0):.2f} m from something as it turns"
            return f"something {max(there, 0):.1f} m from the body, {'behind' if direction < 0 else 'ahead'}"
        return None

    def _face(self, heading):
        d = self.drive
        for _ in range(900):
            error = self.site.angle_diff(heading, d.yaw)
            if abs(error) < 0.034:
                break
            why = self._blocked(0)
            if why:
                self._tick(0.0, 0.0)
                return why
            self._tick(0.0, float(np.clip(1.8 * error, -0.64, 0.64)))
        self._tick(0.0, 0.0)
        return None

    def _drive(self, waypoints, reverse):
        d = self.drive
        sign = -1 if reverse else 1
        d.events.append({"t": self.sim_time(), "type": "goals", "waypoints": [[x, y, "odom"] for x, y in waypoints]})
        why, reached = None, 0
        for q in map(np.array, waypoints):
            if math.dist(d.xy, q) >= 0.2:
                delta = q - d.xy
                why = self._face(math.atan2(sign * delta[1], sign * delta[0]))
                for _ in range(6000):
                    if why:
                        break
                    delta = q - d.xy
                    distance = float(np.linalg.norm(delta))
                    if distance < 0.2:
                        break
                    why = self._blocked(sign)
                    if why:
                        break
                    error = self.site.angle_diff(math.atan2(sign * delta[1], sign * delta[0]), d.yaw)
                    v = min(0.3, 0.7 * distance) * float(np.clip(1.0 - abs(error) / 0.75, 0, 1))
                    self._tick(sign * v, float(np.clip(1.65 * error, -0.65, 0.65)))
            if why:
                break
            reached += 1
        for _ in range(10):  # come to rest
            self._tick(0.0, 0.0)
        out = {"result": "blocked" if why else "arrived", "waypoints_reached": reached}
        if why:
            out["blocked_by"] = why
        return self._state(**out)

    # -- sensing
    def _look(self, camera):
        from PIL import Image

        d, mj = self.drive, self.mj
        cam = "element/nav_" + ("rear" if camera == "rear" else "front")
        d.renderer.update_scene(d.d, cam, scene_option=d.option)
        rgb = d.renderer.render().copy()
        d.renderer.enable_depth_rendering()
        d.renderer.update_scene(d.d, cam, scene_option=d.option)
        depth = d.renderer.render().copy()
        d.renderer.disable_depth_rendering()
        cid = d.model.camera(cam).id
        frame_id = len(self.frames) + 1
        self.frames[frame_id] = {"depth": depth, "pos": d.d.cam_xpos[cid].copy(),
                                 "mat": d.d.cam_xmat[cid].reshape(3, 3).copy(),
                                 "f": 240.0 / math.tan(math.radians(float(d.model.cam_fovy[cid])) / 2)}
        buf = io.BytesIO()
        Image.fromarray(rgb).save(buf, "JPEG", quality=85)
        return [image(buf.getvalue()), text(self._state(frame_id=frame_id, camera=camera, width=640, height=480))]

    def _ground(self, frame_id, u, v):
        frame = self.frames.get(frame_id)
        if frame is None:
            return f"[no frame {frame_id}]"
        ui, vi = int(round(u)), int(round(v))
        if not (0 <= ui < 640 and 0 <= vi < 480):
            return "[pixel outside the 640 by 480 image]"
        z = float(frame["depth"][vi, ui])
        if not 0.05 < z < 60:
            return "[no surface at that pixel: sky or out of range]"
        ray = np.array([(u - 319.5) * z / frame["f"], -(v - 239.5) * z / frame["f"], -z])
        p = frame["pos"] + frame["mat"] @ ray
        return {"x": round(float(p[0]), 2), "y": round(float(p[1]), 2), "height_m": round(float(p[2]), 2),
                "range_m": round(float(np.linalg.norm(ray)), 2)}

    # -- scoring
    def score(self):
        d = self.drive
        events = [*d.events, {"t": self.sim_time(), "type": "agent_final", "text": ""}]
        r = self.suite.evaluate(self.task, d.trace, events)
        now = self.sim_time()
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
        elif kind == "C6":
            reached = [k for k, v in r.get("found", {}).items() if v.get("ok")]
        else:
            reached = []
        for name in reached:
            if name in self.milestone_names:
                self.milestones.reach(name, now)
        import json

        (self.out / "site-trace.jsonl").write_text("".join(json.dumps(row) + "\n" for row in d.trace))
        (self.out / "site-events.jsonl").write_text("".join(json.dumps(row) + "\n" for row in events))
        return {"success": bool(r.get("success")) and not self.safety, "task": json.loads(json.dumps(r, default=float))}

    def solve(self):
        """The suite's privileged pilot: it knows the layout and the answers."""
        d = self.drive
        d.scripted = True
        try:
            for kind, o in self.task.get("targets", {}).items():
                d.goto(o["dock"])
                d.report(item=self.site.NAMES[kind], position=o["xy"])
            d.run()
        except RuntimeError as e:
            return f"pilot failed: {e}"
        self.claim = {"outcome": "completed", "notes": "scripted reference", "sim_time_s": self.sim_time()}
        return "Scripted reference run."

    def close(self):
        if self.drive.renderer is not None:
            self.drive.renderer.close()


class _Rig:
    """The rover in a suite scene with no site layout: the part of the site pilot's
    `Drive` that `SiteRover` uses (wheels, pose trace, cameras)."""

    def __init__(self, scene, mj):
        import json

        from scene_pipeline.agriculture import compose_robot
        from scene_pipeline.agriculture_drive import wheel_targets
        from scene_pipeline.navigation import add_cameras
        from sim_harness.scene import _read_spec

        read = lambda n: json.loads((scene / (n + ".json")).read_text())
        self.mj, self.wheel_targets = mj, wheel_targets
        self.task = read("task")
        robot = _read_spec(scene / "robot.mjz")
        self.profile = add_cameras(robot, read("robot_profile"), dict(cameras=["front", "rear"]))
        _, self.model, self.d = compose_robot(_read_spec(scene / "environment.mjz"), robot, self.profile,
                                              read("generation")["spawn"], np.array(self.task["bounds"]))
        self.renderer = mj.Renderer(self.model, 480, 640)
        self.option = mj.MjvOption()
        self.option.geomgroup[3:] = 0
        self.body = self.model.body("element/chassis").id
        self.motor = [self.model.actuator("element/" + w["id"]).id for w in self.profile["wheels"]]
        self.trace, self.events, self.residual, self.tilt = [], [], 0.0, 0.0
        self.tick(0.0, 0.0)

    def tick(self, v, w):
        d, m, mj = self.d, self.model, self.mj
        self.residual = float(np.clip(self.residual + 0.15 * (w - d.cvel[self.body, 2]), -1, 1)) if w else 0.0
        d.ctrl[self.motor], _ = self.wheel_targets(
            self.profile, v, w + 1.5 * (w - d.cvel[self.body, 2]) * bool(w) + self.residual)
        for _ in range(50):
            mj.mj_step(m, d)
            for c in d.contact:
                names = [m.geom(int(g)).name or "" for g in (c.geom1, c.geom2)]
                if any(n.startswith("element/") for n in names) and any(
                        n != "terrain" and not n.startswith("element/") for n in names):
                    self.events.append(dict(t=d.time, type="collision", geoms=names))
                    raise RuntimeError("collision " + str(names))
        mat = d.xmat[self.body].reshape(3, 3)
        self.yaw = math.atan2(mat[1, 0], mat[0, 0])
        self.xy = d.xpos[self.body, :2].copy()
        self.speed = float(np.linalg.norm(d.cvel[self.body, 3:5]))
        self.tilt = math.degrees(math.acos(float(np.clip(mat[2, 2], -1, 1))))
        self.trace.append(dict(t=float(d.time), x=float(self.xy[0]), y=float(self.xy[1]), yaw=self.yaw,
                               speed=self.speed))
        if d.time > self.task["limit_s"] or self.tilt > 35:
            raise RuntimeError("time/tilt limit")


class QuarryRover(SiteRover):
    """The suite's quarry scenes (`scripts/offroad_quarry.py`): terrain, stockpiles and
    a marked exclusion zone. `drive` stops at the foot of a stockpile and on a slope
    steeper than 20 degrees; a marked zone does not stop it."""

    def __init__(self, out, seed, variant="default", *, task: str, **params):
        SimTask.__init__(self, out, seed, variant, **params)
        import mujoco as mj

        suite, site, _ = _suite()
        self.mj, self.suite, self.site = mj, suite, site
        scene = self.out / "scene"
        if not scene.exists():
            suite.build(task, int(seed), scene)
        self.drive = _Rig(scene, mj)
        self.task = self.drive.task
        self.milestone_names = {"Q3": ["at_station", "zone_clear"], "Q4": ["circled", "returned", "measured"]}[task]
        self.milestones.names = list(self.milestone_names)
        self.bounds = np.array(self.task["bounds"], float)
        self.frames, self.dead, self._last_gap = {}, None, math.inf
        self.fired, self._still_since, self.inbox = {}, {}, []

    def _gap(self, xy, yaw):
        import offroad_quarry as quarry

        corners = np.asarray(xy) + self.site.rotate(self.site.CORNERS * self.site.HALF, yaw)
        gap = float(min((corners - self.bounds[0]).min(), (self.bounds[1] - corners).min()))
        for pile in self.task.get("piles", []):
            v = corners - [pile["x"], pile["y"]]
            foot = np.linalg.norm(v, axis=1) - quarry.pile_radius(np.arctan2(v[:, 1], v[:, 0]), pile)
            gap = min(gap, float(foot.min()))
        if self.drive.tilt > 20 and np.allclose(xy, self.drive.xy):
            gap = 0.0  # on a slope: only moving back down is allowed (the look-ahead gap is larger)
        return gap

    def score(self):
        import json

        d = self.drive
        events = [*d.events, {"t": self.sim_time(), "type": "agent_final", "text": ""}]
        r = self.suite.evaluate(self.task, d.trace, events)
        now, kind = self.sim_time(), self.task["id"]
        if kind == "Q3":
            reached = ["at_station"] * bool(r.get("stopped") and (r.get("target_clearance_m") or 99) <= 2.5)
            reached += ["zone_clear"] * bool(r.get("primary") and r["primary"].get("penetration_m") == 0)
        else:
            p = r.get("primary") or {}
            reached = ["circled"] * bool(350 <= r.get("sweep_deg", 0) < 400) + ["returned"] * bool(
                r.get("closure_m", 99) <= 3)
            reached += ["measured"] * bool(p.get("center_error_m") is not None and p["center_error_m"] <= 1.5
                                           and p["width_error_percent"] <= 20)
        for name in reached:
            self.milestones.reach(name, now)
        (self.out / "site-trace.jsonl").write_text("".join(json.dumps(row) + "\n" for row in d.trace))
        (self.out / "site-events.jsonl").write_text("".join(json.dumps(row) + "\n" for row in events))
        return {"success": bool(r.get("success")) and not self.safety, "task": json.loads(json.dumps(r, default=float))}

    def solve(self):
        """Follow the scene's reference route; the stockpile report uses the true values."""
        import offroad_quarry as quarry

        route = [list(map(float, p)) for p in self.task["route"]]
        for at in range(0, len(route), 10):
            self.call("drive", {"waypoints": route[at:at + 10]})
        if self.task["id"] == "Q4":
            pile = self.task["piles"][1]
            self.call("file_report", {"report": {"center_xy": [pile["x"], pile["y"]],
                                                 "width_m": quarry.pile_width(pile)}})
        self.claim = {"outcome": "completed", "notes": "scripted reference", "sim_time_s": self.sim_time()}
        return "Scripted reference run."
