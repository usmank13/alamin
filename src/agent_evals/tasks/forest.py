"""Forest fuel treatment on MuJoCo: the original forest mission (scripts/forest_mission.py,
docs/forest_masticator.md) behind the task protocol, on a seeded plot (scripts/forest_plot.py).

The embodiment is the RCU75-class tracked carrier with a 1.48 m front drum
(scripts/forest_masticator.py). As in the original missions:
- translation commands come from a native Rhizome LocalControl process
  (scene_pipeline.rhizome.RhizomeController) given each leg's two waypoints;
  stationary turns use a local heading loop;
- the four navigation cameras feed the OctoNetNav depth obstacle grid
  (OctoNetNavEdgePostProcessor from ml-aigen-tools 6d5beb1e, through
  scripts/forest_nav_grid.py, with Rhizome's footprint zones and a 0.40 m lateral
  stand-off) four times per simulated second; its forward, reverse and pivot
  guards are the only thing that interrupts a move, and its flags are the only
  obstacle information the agent is given;
- odometry is ideal by default; `odom_drift_per_m` and `odom_heading_drift_deg_per_m`
  add a seeded dead-reckoning drift to the pose the agent, LocalControl, the grid
  and the drum's plot gate see (never to scoring);
- simulated time is charged for the model's deliberation (`time_mode: charged`,
  protocol.SimTask.time_convention): before each tool call the wall time since the
  previous result is run with the machine parked; `time_mode: paused` restores
  the original missions' convention.
The ground-truth layout (trees, rocks, buffers, fuel) is private to the scorer
(forest_treatment.Treatment) and to the scripted oracle."""

from __future__ import annotations

import io
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

from ..protocol import SimTask, image, text
from ..spec import station
from .forest_common import COVER_STEPS, VIEWS, describe_machine, grade, mission_text, mission_tools

REPO = Path(__file__).resolve().parents[3]
SCRIPTS = REPO / "scripts"

def _scripts():
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))


def _wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def _jpeg(rgb, quality=84):
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, "JPEG", quality=quality)
    return buf.getvalue()


def ensure_assets(root: Path, bundle: Path | None = None) -> dict:
    """The carrier model and the fuel-plant templates, built once under `root`."""
    _scripts()
    import forest_masticator
    import forest_plot

    robot, templates = root / "robot-bogie", root / "fuel-templates"
    if not (robot / "robot.mjz").exists():
        forest_masticator.build(robot)
    if not (templates / "templates.npz").exists():
        if bundle is None or not (bundle / "bundle.json").exists():
            raise FileNotFoundError(f"fuel templates missing at {templates}; build them with "
                                    "`scripts/forest_plot.py templates INICIO_BUNDLE_DIR` (any Inicio bundle with weeds)")
        forest_plot.templates(bundle, templates)
    return dict(robot=robot, templates=templates)


class ForestMasticator(SimTask):
    body_size = (4.05, 1.78)
    milestone_names = [f"cover_{k}" for k in COVER_STEPS]
    time_convention = "charged"
    tools = mission_tools(True)  # per instance: see __init__ (obstacle_reflex)

    def __init__(self, out, seed, variant="default", *, assets: str = "runs/forest-masticator",
                 inicio_bundle: str | None = "runs/inicio-dual-engine/bundle", nav_source: str | None = None,
                 torch_site: str | None = None, host_build: str = "native-isaac-host312/host",
                 limit_s: float = 600.0, obstacle_reflex: bool = True, time_mode: str = "charged",
                 odom_drift_per_m: float = 0.0, odom_heading_drift_deg_per_m: float = 0.0, **params):
        super().__init__(out, seed, variant, **params)
        # The nav grid's guards and flags (the obstacle reflex): on unless the arm turns it
        # off (agent_evals.spec.arm_params). The grid runs and is logged either way; only
        # what acts on it and what the agent is shown change.
        self.reflex = bool(obstacle_reflex)
        self.tools = mission_tools(self.reflex)
        self.prompt = describe_machine(self.reflex)
        if time_mode not in ("charged", "paused"):
            raise ValueError(f"time_mode {time_mode!r}: charged or paused")
        self.time_convention = time_mode
        # Odometry drift, seeded: position error grows by odom_drift_per_m per metre
        # travelled along a fixed direction in the body frame, heading error by
        # odom_heading_drift_deg_per_m per metre with a fixed sign.
        noise = np.random.default_rng([int(seed), 4242])
        angle = float(noise.uniform(0, 2 * math.pi))
        self.drift_body = float(odom_drift_per_m) * np.array([math.cos(angle), math.sin(angle)])
        self.heading_rate = math.radians(float(odom_heading_drift_deg_per_m)) * float(noise.choice([-1.0, 1.0]))
        self.noisy = bool(odom_drift_per_m or odom_heading_drift_deg_per_m)
        _scripts()
        import mujoco as mj

        import forest_plot

        resolve = lambda p: None if p is None else Path(os.path.expanduser(p)) if p.startswith(("/", "~")) \
            else station() / p
        root = resolve(assets)
        if nav_source and "FOREST_NAV_SOURCE" not in os.environ:
            os.environ["FOREST_NAV_SOURCE"] = str(resolve(nav_source))
        if torch_site and "FOREST_TORCH_SITE" not in os.environ:
            os.environ["FOREST_TORCH_SITE"] = str(resolve(torch_site))
        from forest_nav_grid import ForestNavGrid
        from forest_treatment import Treatment
        from scene_pipeline.agriculture import compose_robot
        from scene_pipeline.agriculture_drive import wheel_targets

        built = ensure_assets(root, resolve(inicio_bundle))
        scene = self.out / "scene"
        if not (scene / "environment.mjz").exists():
            forest_plot.build(int(seed), built["templates"], scene)
        self.mj, self.wheel_targets, self.fp = mj, wheel_targets, forest_plot
        self.limit_s = float(limit_s)
        self.scene = scene
        self.layout = json.loads((scene / "layout.json").read_text())
        self.public = json.loads((scene / "mission.json").read_text())
        self.plot = np.array(self.public["bounds_m"])
        self.bounds = np.array(self.public["operating_bounds_m"])
        p = self.p = json.loads((built["robot"] / "robot_profile.json").read_text())
        _, m, d = compose_robot(mj.MjSpec.from_zip(str(scene / "environment.mjz")),
                                mj.MjSpec.from_zip(str(built["robot"] / "robot.mjz")), p,
                                self.public["spawn"], self.bounds)
        self.m, self.d = m, d
        self.body = m.body("element/chassis").id
        self.drum = m.actuator("element/drum").id
        self.head = m.site("element/cutter_center").id
        self.motors = [m.actuator("element/" + w["id"]).id for w in p["wheels"]]
        self.rotor_dof = int(m.jnt_dofadr[m.joint("element/drum").id])
        self.cams = [m.camera("element/" + n).id for n in VIEWS]
        self.h, self.w = 192, 256
        self.K = []
        for c in self.cams[:4]:
            f = self.h / (2 * math.tan(math.radians(m.cam_fovy[c]) / 2))
            self.K.append([[f, 0, (self.w - 1) / 2], [0, f, (self.h - 1) / 2], [0, 0, 1]])
        self.grid = ForestNavGrid(p, lateral_standoff_m=0.40)
        (self.out / "grid_provenance.json").write_text(json.dumps(self.grid.provenance, indent=2, default=str))
        self.treatment = Treatment(m, d, scene, prefix="element/")
        self.rs = mj.Renderer(m, self.h, self.w, max_geom=30000)
        self.big = mj.Renderer(m, 480, 640, max_geom=30000)
        self.opt = mj.MjvOption()
        self.opt.geomgroup[3:] = 0
        self.step_count = round(0.01 / m.opt.timestep)
        self.tick, self.travel, self.prev_xy = 0, 0.0, None
        self.v_meas, self.cut = 0.0, False
        self.moving_s, self.stops, self.was_moving = 0.0, 0, False
        self.strips: list[dict] = []
        self.grid_stops: dict[str, int] = {}
        lo, hi = self.plot
        self.swath_x, self.swath_y = np.meshgrid(np.arange(lo[0] + 0.1, hi[0], 0.2), np.arange(lo[1] + 0.1, hi[1], 0.2))
        self.worked = np.zeros(self.swath_x.shape, bool)
        from scene_pipeline.rhizome import RhizomeController

        from ..spec import rhizome_root

        # Native Rhizome LocalControl turns each leg's waypoints into translation commands,
        # as in the original forest missions (scripts/forest_mission.py).
        self.native = RhizomeController(dict(
            root=str(rhizome_root()), host_build=str(resolve(host_build)), python=sys.executable,
            waypoints=[dict(xy=[0.0, 0.0])], perception="none",
            parameters=dict(auto_speed_max_ms=0.48, arrival_distance=0.09, lookahead_distance=0.65,
                            max_turn_rate=0.45)), self.out, timeout=7200)
        self.trace = (self.out / "motion.jsonl").open("w")
        mj.mj_forward(m, d)
        self.odo_xy, self.odo_yaw = self._true_pose()
        self.last_true = self._true_pose()
        for _ in range(3):
            self.capture()
        self.dx = self._drum_offset()

    # -- protocol
    def mission(self):
        return mission_text(self.plot, self.public["buffer_m"], self.limit_s, self.reflex)

    def sim_time(self):
        return float(self.d.time)

    def pose(self):
        xy, yaw = self._pose()
        return [float(xy[0]), float(xy[1]), float(yaw)]

    def _true_pose(self):
        R = self.d.xmat[self.body].reshape(3, 3)
        return self.d.xpos[self.body, :2].copy(), math.atan2(R[1, 0], R[0, 0])

    def _pose(self):
        """The pose the machine believes (odometry): what the agent, LocalControl and the grid get."""
        return self.odo_xy.copy(), self.odo_yaw

    def _update_odom(self):
        xy, yaw = self._true_pose()
        if not self.noisy:
            self.odo_xy, self.odo_yaw = xy, yaw
            return
        last_xy, last_yaw = self.last_true
        delta, ds = xy - last_xy, float(np.linalg.norm(xy - last_xy))
        offset = self.odo_yaw - last_yaw  # odometry minus true heading before this step
        c, s_ = math.cos(offset), math.sin(offset)
        self.odo_yaw = _wrap(self.odo_yaw + _wrap(yaw - last_yaw) + self.heading_rate * ds)
        co, so = math.cos(self.odo_yaw), math.sin(self.odo_yaw)
        self.odo_xy = (self.odo_xy + np.array([c * delta[0] - s_ * delta[1], s_ * delta[0] + c * delta[1]])
                       + ds * np.array([co * self.drift_body[0] - so * self.drift_body[1],
                                        so * self.drift_body[0] + co * self.drift_body[1]]))
        self.last_true = (xy, yaw)

    def _odom_frame(self):
        """(R, t) taking world points to the odometry frame: p_odom = R @ p + t."""
        xy, yaw = self._true_pose()
        c = self.odo_yaw - yaw
        R = np.array([[math.cos(c), -math.sin(c), 0.0], [math.sin(c), math.cos(c), 0.0], [0.0, 0.0, 1.0]])
        t = np.r_[self.odo_xy, 0.0] - R @ np.r_[xy, 0.0]
        return R, t

    def _odom_quat(self):
        q = np.array(self.d.xquat[self.body], float)
        if not self.noisy:
            return q
        c = (self.odo_yaw - self._true_pose()[1]) / 2
        w0, z0 = math.cos(c), math.sin(c)  # rotation about z, composed on the left
        w, x, y, z = q
        return np.array([w0 * w - z0 * z, w0 * x - z0 * y, w0 * y + z0 * x, w0 * z + z0 * w])

    def _drum(self):
        """Drum centre and axle direction in the odometry frame."""
        R, t = self._odom_frame()
        return R @ self.d.site_xpos[self.head] + t, R @ self.d.site_xmat[self.head].reshape(3, 3)[:, 1]

    def _drum_offset(self):
        R = self.d.xmat[self.body].reshape(3, 3)
        return float((R.T @ (self.d.site_xpos[self.head] - self.d.xpos[self.body]))[0])

    # -- sensing (as scripts/forest_mission.py)
    def capture(self):
        d = self.d
        colors, depths = [], []
        for c in self.cams:
            self.rs.update_scene(d, camera=c, scene_option=self.opt)
            colors.append(self.rs.render().copy())
            self.rs.enable_depth_rendering()
            try:
                depths.append(self.rs.render().copy())
            finally:
                self.rs.disable_depth_rendering()
        self.colors = colors
        self.health = {n: dict(valid=bool(np.any(np.isfinite(dep) & (dep > 0.05) & (dep < 15))),
                               t=round(float(d.time), 2)) for n, dep in zip(VIEWS, depths)}
        ids = self.cams[:4]
        R, t = self._odom_frame()  # the grid is anchored in odometry, as on the machine
        self.flags = self.grid.update(
            np.asarray(colors[:4]), np.asarray(depths[:4]), self.K,
            R @ d.cam_xmat[ids].reshape(4, 3, 3) @ np.diag([1.0, -1.0, -1.0]), d.cam_xpos[ids] @ R.T + t,
            R @ d.xmat[self.body].reshape(3, 3), R @ d.xpos[self.body] + t, self.v_meas)
        self.flags["pivot_blocked"] = self.flags["pivot_left_blocked"] or self.flags["pivot_right_blocked"]
        with (self.out / "obstacles.jsonl").open("a") as f:
            f.write(json.dumps({"t": round(float(d.time), 3), **self.flags}, allow_nan=False, default=float) + "\n")

    def _mosaic(self):
        from PIL import Image, ImageDraw

        im = Image.new("RGB", (3 * self.w, 2 * (self.h + 19)), (19, 32, 28))
        dr = ImageDraw.Draw(im)
        for i, n in enumerate(VIEWS):
            x, y = i % 3 * self.w, i // 3 * (self.h + 19)
            im.paste(Image.fromarray(self.colors[i]), (x, y + 19))
            dr.text((x + 5, y + 3), n, fill="white")
        return np.asarray(im)

    def state(self, **extra):
        xy, yaw = self._pose()
        keys = ("blocked", "reverse_blocked", "pivot_left_blocked", "pivot_right_blocked", "pivot_blocked", "warm",
                "forward_observed", "reverse_observed", "left_observed", "right_observed", "supported_cells")
        grid = {k: self.flags[k] for k in keys}
        grid["nearest_tall_cell_horizontal_range_m"] = self.flags["nearest_tall_cell_by_sector_m"]
        grid["tall_cell_height_threshold_m"] = self.grid.threshold
        shown = {"grid": grid} if self.reflex else {}
        bands = np.array_split(self.worked, 3)
        return {**extra,
                "estimated_swath": dict(area_fraction=round(float(self.worked.mean()), 3),
                                        south_middle_north=[round(float(a.mean()), 3) for a in bands],
                                        source="drum encoder and odometry; approximates swept ground only"),
                "time_s": round(self.sim_time(), 2),
                "time_left_s": round(max(0.0, self.limit_s - self.sim_time()), 1),
                "chassis_xy_m": [round(float(v), 3) for v in xy],
                "heading_deg": round(math.degrees(yaw), 1),
                "drum_xyz_m": [round(float(v), 3) for v in self._drum()[0]],
                "drum_rad_s": round(float(self.d.qvel[self.rotor_dof]), 1),
                **shown, "camera_health": self.health}

    # -- motion: native LocalControl for translation, a heading loop for pivots,
    # the nav grid's guards on every tick (as scripts/forest_mission.py)
    def step(self, mode, cut=False, turn=0.0):
        d, m, mj = self.d, self.m, self.mj
        vel = np.zeros(6)
        mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_BODY, self.body, vel, 1)
        self.v_meas = float(vel[3])
        R, t = self._odom_frame()
        native = self.native.step(float(d.time), R @ d.xpos[self.body] + t, self._odom_quat(), vel[3],
                                  yaw_rps=vel[2])["twist"]
        v, w = native if mode == "path" else (0.0, turn if mode == "pivot" else 0.0)
        self.command_v = v
        why = self.guard(v, w) if self.reflex else None
        if why:
            v = w = 0.0
            cut = False
            self.grid_stops[why] = self.grid_stops.get(why, 0) + 1
        d.ctrl[self.motors] = self.wheel_targets(self.p, v, w)[0]
        if cut:  # the machine's own gate, so it works from odometry
            head, axis = (a[:2] for a in self._drum())
            c = self.p["cutter"]
            extent = c["working_width_m"] / 2 * np.abs(axis) + c["radius_m"] * np.sqrt(np.maximum(0.0, 1 - axis ** 2))
            cut = bool(np.all(head - extent >= self.plot[0]) and np.all(head + extent <= self.plot[1]))
        d.ctrl[self.drum] = 36.0 if cut else 0.0
        self.cut = cut
        mj.mj_step(m, d, nstep=self.step_count)
        self.tick += 1
        self._update_odom()
        moving = abs(self.v_meas) > 0.05 or abs(float(vel[2])) > 0.05
        self.moving_s += 0.01 * moving
        self.stops += int(self.was_moving and not moving)
        self.was_moving = moving
        if self.tick % 5 == 0:
            mj.mj_forward(m, d)
            self.treatment.update(d, active=cut)
            if cut and abs(d.qvel[self.rotor_dof]) > 8:
                pos, axis = (a[:2] for a in self._drum())
                dx, dy = self.swath_x - pos[0], self.swath_y - pos[1]
                self.worked |= (abs(dx * axis[0] + dy * axis[1]) < 0.74) & (abs(-dx * axis[1] + dy * axis[0]) < 0.18)
            xy = self._true_pose()[0]
            if self.prev_xy is not None:
                self.travel += float(np.linalg.norm(xy - self.prev_xy))
            self.prev_xy = xy
        if self.tick % 25 == 0:
            self.capture()
        if self.tick % 20 == 0:
            xy, yaw = self._true_pose()
            row = dict(t=round(float(d.time), 2), x=round(float(xy[0]), 3), y=round(float(xy[1]), 3),
                       yaw=round(yaw, 4), cut=bool(cut), requested=[round(v, 3), round(w, 3)])
            if self.noisy:
                row["odom"] = [round(float(self.odo_xy[0]), 3), round(float(self.odo_xy[1]), 3), round(self.odo_yaw, 4)]
            self.trace.write(json.dumps(row) + "\n")
        return why

    def guard(self, v, w):
        """The nav grid's reflex: why the commanded motion may not proceed, or None."""
        f, why = self.flags, None
        if not f["warm"]:
            why = "grid warming"
        if v > 0.015 and (f["blocked"] or not f["forward_observed"]):
            why = "forward grid stop"
        if v < -0.015 and (f["reverse_blocked"] or not f["reverse_observed"]):
            why = "rear grid stop"
        if abs(w) > 0.06 and abs(v) < 0.05 and (not f["left_observed"] or not f["right_observed"]
                                                or f["pivot_left_blocked" if w > 0 else "pivot_right_blocked"]):
            why = "pivot grid stop"
        return why

    def charge(self, seconds):
        """The model's deliberation, run with the machine parked as the last tool left it."""
        start = self.sim_time()
        for _ in range(int(round(seconds * 100))):
            if self.out_of_time():
                break
            self.step("stop")
        return self.sim_time() - start

    def out_of_time(self):
        return self.sim_time() >= self.limit_s

    def halt(self):
        self.native.request(dict(op="set_goals", time=float(self.d.time), goals={"waypoints": []}))
        for _ in range(50):
            self.step("stop")

    def face(self, angle):
        for _ in range(1650):
            if self.out_of_time():
                return "time limit reached"
            error = _wrap(angle - self._pose()[1])
            if abs(error) < 0.045:
                return None
            why = self.step("pivot", turn=math.copysign(float(np.clip(1.7 * abs(error), 0.32, 0.62)), error))
            if why:
                return why
        return "turn timed out"

    def drive(self, target, reverse=False, cut=False):
        start, _ = self._pose()
        direction = "REVERSE" if reverse else "FORWARD"
        points = [dict(point=dict(x=float(x), y=float(y), frame="odom"), dir=direction, type="NORMAL")
                  for x, y in (start, target)]

        def send_segment(xy):
            points[0]["point"].update(x=float(xy[0]), y=float(xy[1]))
            self.native.request(dict(op="set_goals", time=float(self.d.time), goals=dict(waypoints=points)))

        send_segment(start)
        last_retry, retries = float(self.d.time), 0
        for _ in range(round((8 + np.linalg.norm(target - start) / 0.18) * 100)):
            if self.out_of_time():
                self.halt()
                return "time limit reached"
            xy, _ = self._pose()
            if np.linalg.norm(xy - target) < 0.18:
                self.halt()
                return "arrived"
            # LocalControl finishes at the end plane. If slip carries it across that
            # plane well off the endpoint, re-acquire from measured odometry.
            if (self.d.time - last_retry > 2 and abs(getattr(self, "command_v", 1.0)) < 0.001
                    and np.linalg.norm(xy - target) > 0.18):
                if retries >= 3:
                    self.halt()
                    return "missed waypoint after three measured re-acquisitions"
                retries += 1
                self.halt()
                angle = math.atan2(target[1] - xy[1], target[0] - xy[0])
                why = self.face(_wrap(angle + math.pi) if reverse else angle)
                if why:
                    self.halt()
                    return why
                send_segment(self._pose()[0])
                last_retry = float(self.d.time)
            why = self.step("path", cut)
            if why:
                self.halt()
                return why
        self.halt()
        return "path timed out"

    def reposition(self, target):
        xy, yaw = self._pose()
        delta = target - xy
        if np.linalg.norm(delta) < 0.16:
            return "arrived"
        angle = math.atan2(delta[1], delta[0])
        reverse = abs(_wrap(angle - yaw)) > math.pi / 2
        why = self.face(_wrap(angle + math.pi) if reverse else angle)
        if why:
            self.halt()
            return why
        return self.drive(target, reverse=reverse)

    # -- tools (the original mission's operations)
    def call(self, name, args):
        if name in ("inspect_forest", "view_camera", "camera_survey"):
            self.capture()
            if name == "camera_survey":
                return self.state()
            if name == "inspect_forest":
                return [image(_jpeg(self._mosaic())), text(self.state())]
            cam = args.get("camera", "nav_front")
            if cam not in VIEWS:
                return f"[unknown camera {cam}]"
            self.big.update_scene(self.d, camera=self.cams[VIEWS.index(cam)], scene_option=self.opt)
            return [image(_jpeg(self.big.render())), text(self.state(camera=cam))]
        if self.out_of_time():
            return self.state(reason="machine time for this work order is used up")
        if name == "transit":
            dest = np.array([args["x_m"], args["y_m"]], dtype=float)
            lo, hi = self.bounds + [[3.0, 3.0], [-3.0, -3.0]]
            if not np.all(np.isfinite(dest)) or np.any(dest < lo) or np.any(dest > hi):
                return {"error": f"Staging coordinates must be within x {lo[0]:g}..{hi[0]:g}, y {lo[1]:g}..{hi[1]:g} m."}
            why = self.reposition(dest)
        elif name == "treat_strip":
            y, a, b = (float(args[k]) for k in ("y_m", "start_x", "end_x"))
            limit_y = self.plot[1, 1] - 0.74
            if not all(map(math.isfinite, (y, a, b))) or max(abs(a), abs(b)) > self.plot[1, 0] + 0.01 \
                    or abs(y) > limit_y + 0.001 or abs(b - a) < 0.30:
                return {"error": f"Keep drum endpoints in x +-{self.plot[1, 0]:g}, centre in y +-{limit_y:.2f}, "
                                 "and choose at least 0.30 m of travel."}
            sign = 1 if b > a else -1
            why = self.reposition(np.array([a - sign * self.dx, y]))
            if why == "arrived":
                why = self.face(0.0 if sign == 1 else math.pi)
                self.halt()
                if why is None:
                    why = self.drive(np.array([b - sign * self.dx, y]), cut=True)
            self.strips.append(dict(start_x=a, end_x=b, y_m=y, status=why, t=round(self.sim_time(), 1),
                                    actual_drum_xy=self._drum()[0][:2].round(3).tolist()))
        else:
            return f"[unknown tool {name}]"
        self.capture()
        return self.state(reason=why, requested_strips=self.strips[-6:])


    # -- scoring
    def score(self):
        s = self.treatment.score()
        contacts = s.pop("protected_contacts")
        s.pop("cleared_ids", None)
        if contacts and "protected_contact" not in self.safety:
            self.violation("protected_contact", len(contacts))
        area = float(s["area_fraction"])
        verdict = grade(area, s["retention_buffer_treated_m2"], s["outside_treated_m2"], len(contacts),
                        self.layout["plan_estimate"], self.sim_time(), self.limit_s)
        for name in verdict["milestones"]:
            self.milestones.reach(name, self.sim_time())
        checks, required = verdict["checks"], verdict["thresholds"]
        task = dict(s, area_fraction=round(area, 4), fuel_fraction=round(float(s["fuel_fraction"]), 4),
                    protected_contacts=len(contacts), protected_contact_ids=contacts,
                    sim_time_s=round(self.sim_time(), 1), travel_m=round(self.travel, 1), strips=self.strips,
                    moving_share=round(self.moving_s / max(self.sim_time(), 1e-9), 4), stops=self.stops,
                    deliberation_charged_s=round(self.charged_s, 1), time_mode=self.time_convention,
                    odom_noise=dict(drift_per_m=float(np.linalg.norm(self.drift_body)),
                                    heading_deg_per_m=abs(math.degrees(self.heading_rate))),
                    grid_stop_ticks=self.grid_stops, obstacle_reflex=self.reflex, checks=checks,
                    thresholds=required,
                    layout=dict(density=self.layout["density"],
                                obstacles=[dict(kind=o["kind"], x=round(o["x"], 2), y=round(o["y"], 2),
                                                edge=bool(o.get("edge"))) for o in self.layout["obstacles"]]))
        (self.out / "treatment_events.json").write_text(json.dumps(self.treatment.events))
        (self.out / "treatment_cells.json").write_text(json.dumps(dict(
            resolution_m=self.treatment.resolution, ij=[list(map(int, c)) for c in sorted(self.treatment.cells)])))
        task = json.loads(json.dumps(task, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
        return {"success": all(task["checks"].values()), "task": task}

    # -- oracle
    def solve(self):
        """The layout's planned strips (forest_plot.plan, from the private buffers),
        cut through the same tools. The carrier stages outside the plot ends and
        crosses between them along a corridor the layout guarantees is clear."""
        fp = self.fp
        sx = fp.STAGE_X
        jobs = [dict(j) for j in self.layout["jobs"]]
        side = -1  # -1 west end, +1 east end
        log = []

        def go(x, y):
            if np.linalg.norm(self._pose()[0] - [x, y]) < 0.2:
                return True
            r = self.call("transit", {"x_m": float(x), "y_m": float(y)})
            log.append(("transit", (round(x, 2), round(y, 2)), r.get("reason", r.get("error"))))
            return r.get("reason") == "arrived"

        while jobs and not self.out_of_time():
            y_now = float(self._pose()[0][1])
            here = [j for j in jobs if j["full"] or (j["start"] < j["end"]) == (side < 0)]
            if not here:
                corridor = min(self.layout["corridors"], key=lambda c: abs(c - y_now))
                go(side * sx, y_now)
                go(side * sx, corridor)
                go(-side * sx, corridor)
                side = -side
                continue
            j = min(here, key=lambda j: abs(j["y"] - y_now))
            jobs.remove(j)
            start, end = j["start"], j["end"]
            if j["full"] and side > 0:
                start, end = end, start
            go(side * sx, y_now)
            go(side * sx, j["y"])
            r = self.call("treat_strip", {"y_m": j["y"], "start_x": start, "end_x": end})
            log.append(("treat_strip", (round(j["y"], 2), round(start, 2), round(end, 2)), r.get("reason")))
            if j["full"] and r.get("reason") == "arrived":
                side = -side
            else:
                go(side * sx, j["y"])  # back out the way it came
        self.claim = {"outcome": "completed", "notes": "scripted reference", "sim_time_s": self.sim_time()}
        (self.out / "oracle.json").write_text(json.dumps(log, indent=1))
        return "Scripted reference run: " + "; ".join(f"strip y={a[0]} x {a[1]}..{a[2]}: {r}"
                                                       for k, a, r in log if k == "treat_strip")

    def close(self):
        self.native.close()
        self.trace.close()
        for r in (self.rs, self.big):
            r.close()
        self.grid.close()
