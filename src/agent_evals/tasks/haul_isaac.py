"""The dump truck haul with the truck on the Rhizome stack (docs/eval_config_overrides.md, "Dump truck").

The same site, dispatch, material and pass rule as agent_evals.tasks.haul, with the
truck run the way the forest carrier is (agent_evals.tasks.forest_isaac):

- Rhizome's nav_model builds its obstacle grid from the truck's four retrofit nav cameras
  (the large-machine nav package), and drive_control holds a blocked direction;
- waypoints on /nav/goals are followed by the truck's own driver in local_control's place
  (scripts/haul_isaac_nodes.py), through drive_mux and drive_control to the truck's
  drive train;
- the truck's pose is a position fix: the simulator's chassis pose through the task's
  noise model (scene_pipeline.positioning), published as /odom;
- the agent is Rhizome's ai_agent node on the stack's bus, with the node's own driving and
  camera tools; the stack and the truck run on the wall clock.

The machine's own tools are served here: the loader's radio, the hoist, the cameras, the
paint survey and the staging planner. Nothing a tool returns is the simulator's knowledge
of the world: pose is /odom, the survey unprojects the cameras' depth with that pose, and
obstacles are the stack's. The simulator's truth is read for scoring, milestones and the
mission clock only.
"""

from __future__ import annotations

import io
import json
import math
import sys
from pathlib import Path

import numpy as np

from ..protocol import Milestones, SimTask, image, text, tool
from ..spec import station
from . import haul
from .forest_isaac import Stack

REPO = Path(__file__).resolve().parents[3]
NUM = {"type": "number"}
VIEWS = ("front", "rear", "left", "right", "bed")
BUS_ROBOT_TOOLS = ("robot_state", "wait_for_event", "gemini_describe", "push_waypoints", "drive_toward", "stop",
                   "grab_frame", "pixel_to_ground", "elevation_view", "gemini_points")
# The node's odometry-jump threshold for the truck: twice what it covers in one of the
# node's 1 s ticks at top speed (1.2 m/s); the position fix itself moves by centimetres.
TICK_JUMP_M = 2.5
BUS_DRIVING_PROMPT = (
    "Drive the truck with the node's driving tools: `push_waypoints` sends a chain of points for the truck's "
    "centre (frame 'odom' is the site's frame: +X east, +Y north; 'body' is +x ahead, +y left) and returns at once "
    "while the truck moves; pass reverse to back along a chain. `wait_for_event` then reports `arrived`, `stuck` "
    "and `obstacle`; `stop` cancels the chain. The truck steers like a truck: it cannot turn on the spot, its "
    "tightest turn has a radius of about 9 m, and a point more than about 80 degrees off the direction of travel "
    "of the gear in use is not driven to (the driver stops and `inspect_truck` shows `driver`: 'waypoint behind "
    "this gear'). It travels at up to 1.2 m/s forward and 0.8 m/s in reverse, and not at all while the bed is "
    "raised. The stack's obstacle grid, from four cameras low on the truck's body, holds the truck short of "
    "anything in its path and lets it go when the way clears (`blocked`, `reverse_blocked` and `drive_held` in the "
    "truck's state). `grab_frame` is the front nav camera, `elevation_view` the grid's own picture. The truck's "
    "clock runs all the time, also while you think.")


def _jpeg(rgb, quality=84):
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, "JPEG", quality=quality)
    return buf.getvalue()


class HaulStack(SimTask):
    prompt = ("Operate the simulated articulated dump truck with the supplied tools. Coordinates use +X east "
              "and +Y north, yaw zero east. A waypoint applies to the truck center. You have no external "
              "spotter. Record any work you cannot verify.")
    procedure = haul.Haul.procedure
    body_size = (12.0, 3.66)
    time_convention = "running"
    tools = [
        tool("inspect_truck", "Capture truck camera view(s) and instrument readings.",
             {"camera": haul.enum("all", *VIEWS)}, observes=True),
        tool("request_load", "Radio the excavator to swing over your stationary bed and release one load.",
             acts=True),
        tool("set_hoist", "Raise or lower the articulated bed and tailgate while stationary.",
             {"action": haul.enum("raise", "lower")}, acts=True),
        tool("survey_paint", "Measure visible cyan boundary coordinates through the nav cameras' RGB-D (about "
             "10 m of ground in front of each camera).", observes=True),
        tool("plan_maneuver", "Evaluate kinematically reachable staging and straight backing poses from "
             "current odometry and the pad boundaries surveyed so far. Checks geometry only. pad_bounds_m "
             "supplies your own estimate (site coordinates) for sides the paint survey has not measured.",
             {"pad_bounds_m": {"type": "object", "additionalProperties": False, "properties": {
                 k: NUM for k in ("west", "east", "south", "north")}}}, required=[]),
    ]
    services = [tool("node_tool", "", {"name": {"type": "string"}, "acts": {"type": "boolean"}})]

    def __init__(self, out, seed, variant="default", *, scene, mission_dir, vehicle="rivera_adt", locate_pad=False,
                 nav_model: str = "~/nav-rgb-validation/nav_rgb_grid_6shdxzvl_large", physics: dict | None = None,
                 isaac: dict | None = None, obstacle_reflex: bool = True, positioning: str = "simulated",
                 positioning_noise: dict | None = None, nav_frame_stale_sec: float = 0.25,
                 nav_model_config: dict | None = None, wall_limit_s: float = 3600.0, ready_timeout_s: float = 600.0,
                 **params):
        super().__init__(out, seed, variant, **params)
        from scene_pipeline.positioning import settings as positioning_settings

        st = station()
        self.locate_pad = locate_pad
        self.dx = -((seed * 7919) % 31) / 10 if locate_pad else 0.0  # as agent_evals.tasks.haul
        self.site = haul.shifted_site((st / scene).resolve(), self.out / "site", self.dx)
        names = ["loaded", "passed_checkpoint", *(["pad_surveyed"] if locate_pad else []), "bed_raised",
                 "load_on_pad", "bed_lowered", "parked"]
        self.milestones = Milestones(names)
        self.field = json.loads((self.site / "scene/field.json").read_text())
        self.envelope = json.loads((self.site / "scene/spotter_calibration.json").read_text())["envelope"]
        (x, y), (hx, hy) = self.field["pad"], self.field["pad_half"]
        self.bounds = {"west": x - hx, "east": x + hx, "south": y - hy, "north": y + hy}
        self.vehicle = json.loads((REPO / "src/sim_harness/vehicle_configs" / f"{vehicle}.json").read_text())
        self.surveyed: dict[str, float] = {}
        self.raised = False
        self.t0 = None
        self.actions = 0
        self.last_state: dict = {}
        self.reflex = bool(obstacle_reflex)
        mission_dir = ((REPO if (REPO / mission_dir).is_dir() else st) / mission_dir).resolve()
        self.stack = Stack(
            self.out, self.site, self.site, nav_model=nav_model, isaac=isaac, reflex=self.reflex,
            nav_frame_stale_sec=nav_frame_stale_sec, sim_seconds=wall_limit_s + 600,
            nav_model_config=nav_model_config,
            positioning=positioning_settings(positioning, positioning_noise, seed=int(seed)),
            script="run_isaac_haul.sh",
            extra_env={"ALAMIN_VEHICLE": vehicle, "HAUL_MISSION_DIR": str(mission_dir), "HAUL_STATION": str(st),
                       "HAUL_SITE_PACKAGES": str(st / ".venv/lib/python3.12/site-packages"),
                       "HAUL_PHYSICS": json.dumps(physics or {}), "ISAAC_STARTUP_TIMEOUT_S": "420"})
        try:
            self.stack.wait_ready(ready_timeout_s)
        except Exception:
            self.stack.stop()
            raise
        self.last_state = self.stack.rpc("state")

    # -- protocol
    mission = haul.Haul.mission

    def describe(self):
        d = super().describe()
        d["skill_defaults"] = {"haul-spot": {"envelope": self.envelope, "edges_m": {}}}
        if not self.locate_pad:
            d["skill_defaults"]["haul-spot"]["nominal_bounds"] = self.bounds
        front = next(c for c in self.vehicle["nav_cameras"] if c["name"] == "nav_front")
        d["bus"] = dict(stack=str(self.stack.dir), device="devices/0", config=str(self.stack.dir / "config-0"),
                        robot_tools=list(BUS_ROBOT_TOOLS), descriptions={}, prompt=BUS_DRIVING_PROMPT,
                        node_config=dict(agent_cruise_mps=1.2, coverage_lookahead_m=3.0,
                                         camera_x_m=front["position"][0],
                                         camera_hfov_deg=round(2 * math.degrees(math.atan(320 / front["fx"])), 1),
                                         # The node checks /odom for a jump once a tick (1 s) against
                                         # the rover's 1.0 m; the truck covers 1.2 m a second, so every
                                         # tick at speed read as a jump and dropped its working memory.
                                         working_memory=dict(jump_m=TICK_JUMP_M)),
                        tmp={"combo": str(self.stack.dir / "ipc/rover/combo"),
                             "nav_model_elevation.jpg": str(self.stack.dir / "runtime/nav_model_elevation.jpg")})
        return d

    def sim_time(self):
        return 0.0 if self.t0 is None else float(self.stack.clock() - self.t0)

    def pose(self):
        s = self.last_state
        if "odom_xy_m" not in s:
            return None
        return [*s["odom_xy_m"], math.radians(s["heading_deg"])]

    def _track(self, state):
        """Milestones, judged from the simulator's own track."""
        self.last_state = state if "odom_xy_m" in state else self.last_state
        t = self.sim_time()
        _, x, y, _ = self.stack.truth()
        if "complete" in str(state.get("result", "")).lower() and "scoop" in str(state.get("result", "")).lower():
            self.milestones.reach("loaded", t)
        if "loaded" in self.milestones.reached and math.dist((x, y), self.field["road_mid"]) <= 3.0:
            self.milestones.reach("passed_checkpoint", t)
        hoist = float(state.get("hoist_deg", self.last_state.get("hoist_deg", 0.0)))
        if hoist > 40:
            self.raised = True
            self.milestones.reach("bed_raised", t)
        if self.raised and hoist < 1:
            self.milestones.reach("bed_lowered", t)
            if math.dist((x, y), self.field["park"]) <= 1.5:
                self.milestones.reach("parked", t)

    def rpc(self, op, **args):
        state = self.stack.rpc(op, **args)
        if "error" in state:
            raise RuntimeError(f"truck: {state['error']}")
        self._track(state)
        return state

    def survey(self):
        """The pad's painted sides from the four nav cameras' RGB-D and the truck's own pose
        (/odom): scripts/haul_paint.py `paint_edges` on the cyan points near the ground."""
        from scipy.spatial.transform import Rotation

        sys.path.insert(0, str(REPO / "scripts"))
        from haul_paint import PAINT_GROUND_BAND_M, paint_edges

        state = self.rpc("state")
        frames, _ = self.stack.snapshot()
        px, py = state["odom_xy_m"]
        yaw = math.radians(state["heading_deg"])
        c, s = math.cos(yaw), math.sin(yaw)
        points = []
        for cam in self.vehicle["nav_cameras"]:
            rgb, depth = frames[cam["name"].split("_", 1)[1]]
            rgb, depth = rgb[::2, ::2].astype(float), depth[::2, ::2]
            r, g, b = rgb.transpose(2, 0, 1)
            mask = (g > r * 1.45 + 12) & (b > r * 1.45 + 12) & (abs(g - b) < 55) & (depth > 0.3) & (depth < 16.0)
            v, u = np.nonzero(mask)
            d = depth[v, u]
            optical = np.column_stack(((2 * u - cam["cx"]) / cam["fx"] * d, (2 * v - cam["cy"]) / cam["fy"] * d, d))
            body = Rotation.from_quat(cam["quaternion_wxyz"], scalar_first=True).apply(optical) + cam["position"]
            body = body[abs(body[:, 2]) < PAINT_GROUND_BAND_M]  # the chassis origin is at ground level
            points.append(np.column_stack((px + c * body[:, 0] - s * body[:, 1], py + s * body[:, 0] + c * body[:, 1])))
        edges = paint_edges(np.vstack(points)) if points else {}
        self.surveyed.update(edges)
        if self.locate_pad and len(self.surveyed) == 4:
            self.milestones.reach("pad_surveyed", self.sim_time())
        return state, edges

    def call(self, name, args):
        if self.t0 is None:
            self.t0 = self.stack.clock()
        if name == "node_tool":  # one of the node's own tools is being called
            self.rpc("state")
            self.actions += bool(args.get("acts"))
            return {"proceed": True}
        if name == "inspect_truck":
            state = self.rpc("state")
            frames, _ = self.stack.snapshot()
            view = args.get("camera", "all")
            return [text(state), *[image(_jpeg(frames[n][0])) for n in (VIEWS if view == "all" else (view,))]]
        if name in ("request_load", "set_hoist"):
            return self.rpc(name, **args)
        if name == "survey_paint":
            state, edges = self.survey()
            return {**state, "result": "Paint survey complete", "edges": edges}
        if name == "plan_maneuver":
            sys.path.insert(0, str(REPO / "scripts"))
            from haul_approach import propose, straight_back

            state, _ = self.survey()
            known = {**(self.bounds if not self.locate_pad else {}), **(args.get("pad_bounds_m") or {}), **self.surveyed}
            missing = [k for k in self.bounds if k not in known]
            xy, heading = state["odom_xy_m"], state["heading_deg"]
            if missing:
                return {"pose": [*xy, heading], "surveyed_edges_m": self.surveyed,
                        "result": f"No plan: the pad's {', '.join(missing)} side is unknown. Survey the paint from "
                                  "where it is in view of a nav camera, or pass your estimate in pad_bounds_m."}
            bounds = [known[k] for k in self.bounds]
            return {"pose": [*xy, heading], "pad_bounds_used_m": dict(zip(self.bounds, bounds)),
                    "straight_back": straight_back(xy, heading, bounds, self.envelope),
                    "approach": propose(xy, heading, [(bounds[0] + bounds[1]) / 2, (bounds[2] + bounds[3]) / 2],
                                        bounds, self.envelope),
                    "guidance": "If straight_back has positive margin, push that waypoint in reverse. Otherwise drive "
                                "the shape waypoint and the forward stage of the approach in order and re-evaluate "
                                "from your actual pose. This planner checks geometry only; the obstacle grid holds "
                                "the truck short of what is in the way."}
        raise ValueError(name)

    def score(self):
        self._track(self.stack.rpc("state"))
        self.final = self.stack.rpc("finish", timeout_s=600.0)
        if "error" in self.final:
            raise RuntimeError(f"truck: {self.final['error']}")
        return haul.grade(self, self.final)

    def solve(self):
        """The scripted reference of agent_evals.tasks.haul, driven as pushed waypoints
        through the stack: its legs, the loader, the hoist."""
        f, log = self.field, []
        if self.t0 is None:
            self.t0 = self.stack.clock()

        def leg(x, y, reverse=False):
            log.append((x, y, self.rpc("drive", points=[[x, y]], reverse=reverse).get("reason")))

        def look():
            log.append({"surveyed": dict(self.survey()[1])})

        leg(round(f["load"][0], 2), round(f["load"][1], 2))
        log.append(self.rpc("request_load").get("result"))
        leg(-7, 0.3)
        look()  # the pad's paint comes into the nav cameras' view along the approach
        leg(round(8 + self.dx, 2), -3.6)
        look()
        leg(round(19 + self.dx, 2), -2.8)
        look()
        leg(round(15.47 + self.dx, 2), -3.13, reverse=True)
        look()
        log.append(self.rpc("set_hoist", action="raise").get("result"))
        log.append(self.rpc("set_hoist", action="lower").get("result"))
        leg(round(f["park"][0], 2), round(f["park"][1], 2))
        self.claim = {"outcome": "completed", "notes": "scripted reference", "sim_time_s": self.sim_time()}
        return "Scripted reference: " + json.dumps(log)

    def close(self):
        self.stack.stop()
