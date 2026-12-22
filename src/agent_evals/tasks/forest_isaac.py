"""forest-t2 on Isaac Sim: the forest fuel-treatment mission on the Rhizome stack.

The same seeded plot, work order, tools and grade as the MuJoCo task
(agent_evals.tasks.forest, kept as `forest-t2-mujoco`), with the machine run the way the
transit task runs the rover (docs/eval_config_overrides.md, "Forest carrier"):

- Rhizome's local_control, drive_mux and drive_control drive the carrier's wheel joints
  through the simulated motor bus;
- the machine's pose is the task's `positioning` (scene_pipeline.positioning), the same
  for every arm and for the scripted reference: `simulated`, a position fix (the
  simulator's chassis pose through a noise model, published as /odom), or `odometry`,
  Rhizome's odometry node on wheel speeds and the IMU;
- obstacles are sensed by Rhizome's nav_model obstacle grid from the carrier's four nav
  cameras rendered in Isaac; a blocked direction is held by drive_control with drive_mux
  left in AUTONOMY;
- the stack and the agent run on the wall clock and the simulator near real time
  (`time_convention: running`): the machine's time passes while the model thinks.

The machine's tools are served here and carried out by the machine's tool controller on
the bus (scripts/forest_isaac_nodes.py `Executive`). The agent itself is Rhizome's
ai_agent node on the same bus (`describe()["bus"]`, agent_evals.arms.node): it gets
/odom, /vision/obstacle and nav_model's outputs as it does on the rover, and it keeps
the node's own driving and camera tools (`BUS_ROBOT_TOOLS`): goals it pushes on /nav/goals
are followed by the stack's local_control, as on the rover. Only `turn` is carried out
another way on this machine (a pivot by the tool controller, `services`). Nothing a tool
returns is the simulator's knowledge of the world: pose is /odom, obstacles are
nav_model's outputs, images are the cameras. The simulator's truth is read in three
places only: scoring (`score`), the scripted reference (`solve`, which reads no more than
the layout's plan) and the mission clock.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from ..protocol import SimTask, image, text, tool
from ..spec import host_build as host_build_dir, rhizome_root, station
from .forest_common import COVER_STEPS, VIEWS, describe_machine, grade, mission_text, mission_tools

REPO = Path(__file__).resolve().parents[3]
SCRIPTS = REPO / "scripts"
STAGE_X = 9.8  # scripts/forest_plot.py STAGE_X (not imported: that module needs MuJoCo)

# The node's own tools an arm on the stack's bus keeps beside the task's (ai_agent/tools.py),
# as the rover's agent has them: its state and events, its driving (goals on /nav/goals for
# the stack's local_control, `turn`, `scan`, `stop`), the front and rear nav cameras read from
# the stack's own streams, nav_model's elevation view, and Gemini.
BUS_ROBOT_TOOLS = ("robot_state", "wait_for_event", "gemini_describe", "push_waypoints", "drive_toward", "turn",
                   "scan", "stop", "grab_frame", "pixel_to_ground", "elevation_view", "gemini_points")
# The node's `turn` and `scan` as this machine carries them out: the tool's name, arguments
# and result are the node's; what the description says of how it turns is the machine's.
BUS_DESCRIPTIONS = {
    "turn": ("Face a new heading: turn by `bearing_deg` (+ left, - right) on the spot. This machine pivots about "
             "its centre axle; the obstacle grid's pivot guard refuses a turn that would sweep the body or the "
             "head into something tall (`stopped` then says pivot grid stop, with `grid_stop`). It switches the "
             "drum off and cancels waypoints still out. Use it for any heading change beyond about +/-100 deg, "
             "which push_waypoints refuses, and before a push well off the nose. Returns how far it turned and "
             "why it stopped."),
    "scan": ("Look around and ask Gemini `question` about each direction: grabs the front and rear nav cameras, "
             "turns ~90 deg on the spot (left, or right when the pivot guard refuses left; no turn when it refuses "
             "both), grabs both again, then stops. Returns how far it turned and one answer per view with its "
             "bearing relative to the machine's heading after the scan (0 = ahead, +90 = left, -90 = right, 180 = "
             "behind). With `target` (a short name), each view that sees it also locates it, and every sighting "
             "is fused into a mark of that name in your working memory, with its uncertainty (+/-)."),
}
# How the two ways of moving relate, said to an arm that has both (the node on the bus).
BUS_DRIVING_PROMPT = (
    "There are two ways to move this machine, and either may be used for any part of the job. (1) The machine's "
    "own blocking tools: `transit` and `treat_strip` turn, drive one straight leg and return when it has ended, "
    "with the reason. (2) The node's driving tools, which return at once while the machine moves: "
    "`push_waypoints` (a chain of points for local_control's pure pursuit; frame 'odom' is the plot's frame "
    "here and the points are for the pivot axle, 'body' is +x ahead and +y left of it), `drive_toward`, `stop`, "
    "and `turn` and `scan`, which on this machine turn on the spot and return when the turn is over. A push "
    "replaces the one before it without stopping; `wait_for_event` then reports `approaching` (the push's "
    "`wake_before_s` before its end, timed at 0.48 m/s), `arrived` (within 0.5 m of the last point), `stuck` and "
    "`obstacle`. Pure pursuit steers in arcs and does not turn on the spot, and it follows a chain along the "
    "line through its first two points from wherever the machine stands. A first point far off the nose, or a "
    "chain whose first leg does not start at the machine and along its heading, swings the 4 m body and the "
    "head (2.35 m ahead of the axle) sideways by a metre or so, which neither the pivot guard nor the forward "
    "sweep checks: face the way first and begin a chain where the machine is. On a grid "
    "block the stack holds a pushed leg and resumes it by itself when the block clears; a blocking tool ends "
    "its leg instead. `set_drum` switches the drum while you drive with pushes (it is still held off outside "
    "the plot); `treat_strip` handles the drum itself. One thing moves the machine at a time: a blocking tool "
    "or `turn` cancels waypoints still out and says so, and a push made while a blocking tool runs is "
    "refused. `grab_frame` is the front nav camera (the stack's 640x480 stream with depth), `pixel_to_ground` "
    "projects its pixels, and `elevation_view` is the obstacle grid's own picture; `view_camera` and "
    "`inspect_forest` show all five cameras.")
# The node's config on this machine where its defaults are the rover's (ai_agent.node.yml).
# Filled from the carrier's profile and local_control's settings in `describe`.
BUS_NODE_CONFIG = ("agent_cruise_mps", "coverage_lookahead_m", "camera_x_m", "camera_hfov_deg")
# A strip's centre line stays this far inside the limit at which the drum's end is on the
# plot's edge (scripts/forest_plot.py LANE_EDGE, the reference's own outer lanes): the drum's
# gate has no margin and holds the drum off wherever the machine believes any of it is
# outside, which at the edge itself a fix good to centimetres does half the time.
EDGE_MARGIN_M = 0.06
EDGE = ("(|y_m| <= 2.76)",
        "(|y_m| <= 2.70: the drum's ends then pass 0.06 m inside the plot's sides; nearer the side the drum is "
        "held off whenever positioning puts any of it outside)")
# Said to every arm after the machine brief: how the node's own pose relates to the tools'.
BUS_PROMPT = {
    "simulated": ("The machine has a position fix, good to a few centimetres: every position is in plot "
                  "coordinates. Where the machine's own state gives an odom pose it is the pivot axle, 0.22 m "
                  "ahead of the chassis centre the tools name."),
    "odometry": ("The machine has no position fix: positions come from wheel odometry and the IMU. Where the "
                 "machine's own state gives an odom pose it is the stack's raw odometry, zero where the machine "
                 "was parked, of the pivot axle 0.22 m ahead of the chassis centre; the tools' coordinates are "
                 "the plot's."),
}
# With the grid on: a stop reads the same whichever guard made it.
GRID_STOP_PROMPT = ("A leg or turn the obstacle grid ends says so in `reason` (forward, rear or pivot grid stop), and "
                    "`grid_stop` then says, in the same fields for all three, which motion was stopped, which "
                    "directions are blocked and the nearest thing in the way (robot frame: x ahead, y left). Forward "
                    "and rear stops are also `obstacle` events, listed after the result of the tool call they "
                    "happened during or before; a refused turn raises no event.")
# How this machine's controller stages a strip (scripts/forest_isaac_nodes.py Executive.stage).
STAGING = ("The driver stages with the drum off on a single straight leg to the point behind start_x, faces along "
           "the line",
           "The driver stages with the drum off so that the strip starts on its line: a straight leg to a point on "
           "the line about 1.5 m short of the staging point (the chassis centre 3.85 m behind start_x), a turn "
           "onto the strip's direction there, a run-in along the line to the staging point, and the direction "
           "again at rest; it needs that ground behind start_x clear")


def _jpeg(rgb, quality=84):
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, "JPEG", quality=quality)
    return buf.getvalue()


def resolve(path):
    return None if path is None else Path(os.path.expanduser(path)) if str(path).startswith(("/", "~")) \
        else station() / path


class Stack:
    """One episode's simulator and Rhizome stack (scripts/run_isaac_forest.sh), and the
    ways into it: the tool controller's socket, camera snapshots, the simulator's clock.
    `truth()` is the simulator's chassis pose: for scoring, probes and the mission clock."""

    def __init__(self, run_dir: Path, manifest: Path, profile: Path, *, nav_model: str, isaac: dict | None = None,
                 reflex: bool = True, odometry_noise: dict | None = None, nav_frame_stale_sec: float = 0.25,
                 sim_seconds: float = 900.0, host_build: str = "native-isaac-host312/host",
                 nav_cameras=None, nav_model_config: dict | None = None, positioning: dict | None = None,
                 script: str = "run_isaac_forest.sh", extra_env: dict | None = None):
        # `script`, `extra_env`: another machine's launcher on the same stack interfaces
        # (the dump truck: scripts/run_isaac_haul.sh, agent_evals.tasks.haul_isaac).
        self.run = Path(run_dir).resolve()
        manifest, profile = Path(manifest).resolve(), Path(profile).resolve()
        st = station()
        kit = Path(os.environ.get("ISAAC_ROOT", Path.home() / "isaacsim-6.1/verified"))
        # Kit's bundled torch needs its own CUDA runtime loaded first; the native nodes must not get it.
        isaac_python = self.run / "isaac-python.sh"
        isaac_python.write_text(
            "#!/usr/bin/env bash\n"
            f"export LD_PRELOAD={kit}/exts/isaacsim.pip.nv/pip_prebundle/nvidia/cuda_runtime/lib/libcudart.so.12\n"
            f'exec {kit}/python.sh "$@"\n')
        isaac_python.chmod(0o755)
        positioning = positioning or dict(mode="odometry")
        # Odometry noise is the odometry node's inputs read wrong: it has no meaning with a fix.
        noise = (odometry_noise or {}) if positioning["mode"] == "odometry" else {}
        isaac = isaac or {}
        host = host_build_dir(host_build)  # RHIZOME_HOST_BUILD overrides the task's
        host_paths = [host / "py", st / "native-deps/py"]
        env = {
            **{k: v for k, v in os.environ.items() if k not in ("MUJOCO_GL", "PYOPENGL_PLATFORM")},
            "RHIZOME_ROOT": str(rhizome_root()),
            "RHIZOME_HOST_BUILD": str(host),
            "RHIZOME_PYTHON": "/usr/bin/python3.12",
            "ISAAC_PYTHON": str(isaac_python),
            "NAV_MODEL": str(Path(nav_model).expanduser().resolve()),
            "PYTHONPATH": ":".join(map(str, host_paths)),
            "GST_PLUGIN_PATH": str(st / "native-deps/gst"),
            "ALAMIN_SIM_SECONDS": str(sim_seconds),
            # nav_model's obstacle stop, per arm: on through /settings/navigation, as on the robot.
            "ALAMIN_OBSTACLE_DETECTION": "1" if reflex else "0",
            "ALAMIN_ODOM_DRIFT_PER_M": str(float(noise.get("drift_per_m", 0))),
            "ALAMIN_ODOM_HEADING_DRIFT_DEG_PER_MIN": str(float(noise.get("heading_drift_deg_per_min", 0))),
            "ALAMIN_POSITIONING": json.dumps(positioning),
            "ALAMIN_ISAAC_PROFILE": json.dumps(isaac),
            "ALAMIN_NAV_FRAME_STALE_S": str(nav_frame_stale_sec),
            "ALAMIN_NODE_CUDA_DEVICES": json.dumps(isaac.get("node_cuda_devices") or {}),
            # Probes only: fewer cameras into the grid, or nav_model node config changed.
            "ALAMIN_FOREST_NAV_CAMERAS": ",".join(nav_cameras or ()),
            "ALAMIN_FOREST_NAV_CONFIG": json.dumps(nav_model_config or {}),
            **(extra_env or {}),
        }
        # The stack binds Unix sockets under its directory, whose paths are limited to about
        # 100 characters: it lives at a short path and the run links to it.
        short = st / "runs/.s"
        short.mkdir(parents=True, exist_ok=True)
        self.dir = short / hashlib.sha1(f"{self.run}{os.getpid()}{time.time()}".encode()).hexdigest()[:10]
        (self.run / "stack").symlink_to(self.dir)
        self.log = (self.run / "launcher.log").open("w")
        self.proc = subprocess.Popen(["bash", str(SCRIPTS / script), str(self.dir), str(manifest),
                                      str(profile)], env=env, stdout=self.log, stderr=subprocess.STDOUT,
                                     cwd=self.run, start_new_session=True)

    def wait_ready(self, timeout_s=420.0):
        deadline = time.time() + timeout_s
        while not (self.dir / "executive-ready").exists():
            if self.proc.poll() is not None:
                raise RuntimeError(f"forest stack exited {self.proc.returncode} during startup; see "
                                   f"{self.run}/launcher.log and {self.dir}")
            if time.time() > deadline:
                raise TimeoutError(f"forest stack not ready after {timeout_s:.0f} s; see {self.dir}")
            time.sleep(0.5)

    def rpc(self, op, timeout_s=900.0, **args):
        with socket.socket(socket.AF_UNIX) as s:
            s.settimeout(timeout_s)
            s.connect(str(self.dir / "ipc/exec.sock"))
            with s.makefile("rwb") as wire:
                wire.write(json.dumps(dict(op=op, args=args)).encode() + b"\n")
                wire.flush()
                line = wire.readline()
        if not line:
            raise ConnectionError("the tool controller closed the connection")
        return json.loads(line)

    def truth(self):
        """The simulator's latest chassis sample: (simulated s, x, y, yaw)."""
        with (self.dir / "articulation.jsonl").open("rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 8192))
            line = f.read().splitlines()[-2]  # the last line may be half written
        r = json.loads(line)
        w, x, y, z = r["quat_wxyz"]
        return (r["simulation_s"], r["xyz"][0], r["xyz"][1],
                math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))

    def clock(self):
        return self.truth()[0]

    def snapshot(self, timeout_s=10.0):
        """Every camera's next frame as rendered: {name: (rgb, depth_m)}, and its simulated time."""
        directory = self.dir / "snapshot"
        frames = directory / "frames.npz"
        before = frames.stat().st_mtime_ns if frames.exists() else 0
        (directory / "request").write_text("")
        deadline = time.time() + timeout_s
        while not frames.exists() or frames.stat().st_mtime_ns == before:
            if time.time() > deadline:
                raise TimeoutError("no camera frames from the simulator")
            time.sleep(0.02)
        with np.load(frames) as a:
            names = sorted(k[:-4] for k in a.files if k.endswith("_rgb"))
            return {n: (a[n + "_rgb"], a[n + "_depth_m"]) for n in names}, float(a["simulation_s"])

    def stop(self):
        try:
            (self.dir / "stop").write_text("")
            self.proc.wait(30)
        except Exception:
            pass
        if self.proc.poll() is None:
            try:
                os.killpg(self.proc.pid, 15)
                self.proc.wait(15)
            except Exception:
                try:
                    os.killpg(self.proc.pid, 9)
                except Exception:
                    pass
        self.log.close()


def replay(stack_dir: Path, field: Path, forest: dict, start_s: float = 0.0, end_s: float = math.inf):
    """The cut model run over the simulator's drum trace (drum.jsonl) between two simulated
    times, with the contacts PhysX reported: the score inputs, from ground truth only."""
    from scene_pipeline.forest_cut import CutModel

    cut = CutModel.from_field(field, forest["cutter_radius_m"], forest["cutter_half_width_m"])
    path = stack_dir / "drum.jsonl"
    if path.exists():
        for line in path.open():
            try:
                r = json.loads(line)
            except ValueError:
                continue  # a half-written last line
            if start_s <= r["t"] <= end_s:
                cut.sweep(r["t"], r["pos"], r["axis"], bool(r["on"]) and abs(r["rad_s"]) >= cut.min_speed)
    reports = None
    events = stack_dir / "forest-events.jsonl"
    if events.exists():
        reports = True
        for line in events.open():
            try:
                e = json.loads(line)
            except ValueError:
                continue
            if e.get("type") == "contact_reports_unavailable":
                reports = False
            elif e.get("type") == "protected_contact" and start_s <= e["t"] <= end_s:
                cut.strike(e["id"], e["t"])
    return cut, reports


class ForestMasticatorIsaac(SimTask):
    body_size = (4.05, 1.78)
    milestone_names = [f"cover_{k}" for k in COVER_STEPS]
    time_convention = "running"
    tools = mission_tools(True)  # per instance: see __init__ (obstacle_reflex)

    def __init__(self, out, seed, variant="default", *, assets: str = "runs/forest-masticator",
                 nav_model: str = "~/nav-rgb-validation/nav_rgb_grid_6shdxzvl",
                 host_build: str = "native-isaac-host312/host", limit_s: float = 600.0,
                 obstacle_reflex: bool = True, isaac: dict | None = None, nav_frame_stale_sec: float = 0.25,
                 odometry_noise: dict | None = None, ready_timeout_s: float = 420.0, wall_limit_s: float = 3600.0,
                 positioning: str = "simulated", positioning_noise: dict | None = None,
                 nav_cameras=None, nav_model_config: dict | None = None, **params):
        super().__init__(out, seed, variant, **params)
        self.reflex = bool(obstacle_reflex)
        self.tools = [dict(t, description=t["description"].replace(*STAGING).replace(*EDGE))
                      for t in mission_tools(self.reflex)]
        strip = next(t for t in self.tools if t["name"] == "treat_strip")["description"]
        assert STAGING[1] in strip and EDGE[1] in strip
        self.tools.append(tool(
            "set_drum", "Switch the mulching drum on or off while you drive the machine yourself with "
            "push_waypoints or drive_toward. The drum is still held off wherever any part of it would leave the "
            "plot, and treat_strip, transit and turn each switch it off. Returns the machine's state.",
            {"on": {"type": "boolean"}}, acts=True))
        # Served for the node's own tools, not offered to the model: its `turn` (and scan's
        # turn) as this machine's pivot, and the note of a node tool's call (the mission
        # clock starts with the first tool call, whichever kind).
        self.services = [tool("turn", "", {"bearing_deg": {"type": "number"}}, acts=True), tool("node_tool", "", {"name": {"type": "string"}, "acts": {"type": "boolean"}})]
        from scene_pipeline.positioning import settings as positioning_settings

        # The machine's positioning, for every arm and the reference alike.
        self.positioning = positioning_settings(positioning, positioning_noise, seed=int(seed))
        self.prompt = describe_machine(self.reflex).replace(
            "Simulated time passes only while a tool runs.",
            "The machine's clock runs all the time, also while you think.") + " " + BUS_PROMPT[positioning] \
            + (" " + GRID_STOP_PROMPT if self.reflex else "")
        self.limit_s = float(limit_s)
        self.noise = dict(odometry_noise or {})
        root = resolve(assets)
        robot, templates = root / "robot-bogie", root / "fuel-templates"
        stage = self.out / "isaac-stage"
        if not (stage / "isaac.json").exists():
            # The stage is built by the eval venv's MuJoCo and pxr in a process of its own,
            # so this one never imports MuJoCo or sets its GL backend.
            subprocess.run([sys.executable, str(SCRIPTS / "forest_isaac_stage.py"), str(int(seed)), str(stage),
                            "--assets", str(root)], check=True, env={**os.environ, "MUJOCO_GL": "egl"},
                           stdout=(self.out / "stage-build.log").open("w"), stderr=subprocess.STDOUT)
        self.manifest = json.loads((stage / "isaac.json").read_text())
        self.field = stage / self.manifest["forest"]["scene"]
        self.layout = json.loads((self.field / "layout.json").read_text())
        self.public = json.loads((self.field / "mission.json").read_text())
        self.plot = np.array(self.public["bounds_m"])
        self.bounds = np.array(self.public["operating_bounds_m"])
        self.t0 = None  # simulated time of the first tool call: the mission clock's zero
        self.end_s = None
        self.strips: list[dict] = []
        self.health: dict = {}
        self.last_state: dict = {}
        self.profile = robot / "robot_profile.json"
        self.stack = Stack(self.out, stage / "isaac.json", robot / "robot_profile.json", nav_model=nav_model,
                           isaac=isaac, reflex=self.reflex, odometry_noise=self.noise,
                           nav_frame_stale_sec=nav_frame_stale_sec, sim_seconds=wall_limit_s + 600,
                           host_build=host_build, nav_cameras=nav_cameras, nav_model_config=nav_model_config,
                           positioning=self.positioning)
        try:
            self.stack.wait_ready(ready_timeout_s)
        except Exception:
            self.stack.stop()
            raise
        self.start_truth = self.stack.truth()
        self.last_state = self.stack.rpc("state")

    # -- protocol
    def describe(self):
        d = super().describe()
        # The stack's message bus, for an arm that runs Rhizome's ai_agent: the node joins it
        # (agent_evals.arms.node) and gets /odom, /robot/description, /vision/obstacle and
        # nav_model's outputs from the stack itself, as on the rover.
        from scene_pipeline import forest_machine as fm

        profile = json.loads(self.profile.read_text())
        front = profile["cameras"]["nav_front"]
        aspect = 4 / 3  # the nav streams are 640 by 480
        node_config = dict(
            agent_cruise_mps=fm.LOCAL_CONTROL["auto_speed_max_ms"],
            coverage_lookahead_m=fm.LOCAL_CONTROL["lookahead_distance"],
            camera_x_m=round(front["position_m"][0] - fm.origin_x(profile), 3),
            camera_hfov_deg=round(2 * math.degrees(math.atan(aspect * math.tan(math.radians(front["fovy_deg"]) / 2))), 1))
        assert set(node_config) == set(BUS_NODE_CONFIG)
        d["bus"] = dict(stack=str(self.stack.dir), device="devices/0", config=str(self.stack.dir / "config-0"),
                        robot_tools=list(BUS_ROBOT_TOOLS), descriptions=BUS_DESCRIPTIONS,
                        prompt=BUS_DRIVING_PROMPT, node_config=node_config,
                        # The stack's camera streams and nav_model's elevation image, where the
                        # node looks for them under its own /tmp.
                        tmp={"combo": str(self.stack.dir / "ipc/rover/combo"),
                             "nav_model_elevation.jpg": str(self.stack.dir / "runtime/nav_model_elevation.jpg")})
        return d

    def mission(self):
        return mission_text(self.plot, self.public["buffer_m"], self.limit_s, self.reflex).replace(
            "minutes of machine time", "minutes of machine time, which runs while you deliberate too")

    def sim_time(self):
        """Mission time: simulated seconds since the first tool call."""
        if self.t0 is None:
            return 0.0
        return float((self.end_s if self.end_s is not None else self.stack.clock()) - self.t0)

    def pose(self):
        """The machine's own pose (/odom in plot coordinates), as the last tool result reported it."""
        s = self.last_state
        if not s or "chassis_xy_m" not in s:
            return None
        return [float(s["chassis_xy_m"][0]), float(s["chassis_xy_m"][1]), math.radians(float(s["heading_deg"]))]

    def out_of_time(self):
        return self.sim_time() >= self.limit_s

    # -- sensing: the cameras as rendered, the stack's own obstacle outputs
    def capture(self):
        frames, sim_s = self.stack.snapshot()
        t = round(sim_s - (self.t0 or sim_s), 2)
        self.frames = {n: frames[n][0] for n in VIEWS}
        self.health = {n: dict(valid=bool(np.any(np.isfinite(frames[n][1]) & (frames[n][1] > 0.05)
                                                 & (frames[n][1] < 15))), t=t) for n in VIEWS}

    def _mosaic(self):
        from PIL import Image, ImageDraw

        w, h = 256, 192
        im = Image.new("RGB", (3 * w, 2 * (h + 19)), (19, 32, 28))
        dr = ImageDraw.Draw(im)
        for i, n in enumerate(VIEWS):
            x, y = i % 3 * w, i // 3 * (h + 19)
            im.paste(Image.fromarray(self.frames[n]).resize((w, h), Image.BILINEAR), (x, y + 19))
            dr.text((x + 5, y + 3), n, fill="white")
        return np.asarray(im)

    def state(self, reply=None, **extra):
        s = dict(reply if reply is not None else self.rpc("state"))
        self.last_state = dict(s)
        for key in ("stack", "grid_stop_counts"):  # the stack's internals are logged, not shown
            s.pop(key, None)
        grid = s.get("grid")
        if grid is not None and self.health:
            # Whether each direction's camera returned depth, as the MuJoCo task reports it.
            for key, cam in (("forward", "nav_front"), ("reverse", "nav_rear"), ("left", "nav_left"),
                             ("right", "nav_right")):
                grid[f"{key}_observed"] = bool(self.health[cam]["valid"] and grid.get("cameras_observing"))
        return {**extra, **s, "time_s": round(self.sim_time(), 2),
                "time_left_s": round(max(0.0, self.limit_s - self.sim_time()), 1), "camera_health": self.health}

    # -- tools
    def rpc(self, op, **args):
        """The tool controller, told when the work order's machine time ends: it then stops
        relaying the node's own driving and holds the drum off."""
        if self.t0 is not None:
            args["deadline_sim_s"] = self.t0 + self.limit_s
        return self.stack.rpc(op, **args)

    def call(self, name, args):
        if self.t0 is None:
            self.t0 = self.stack.clock()
        if name == "node_tool":  # one of the node's own tools is being called
            if self.out_of_time():
                return {"proceed": False, "reason": "machine time for this work order is used up"}
            self.last_state = self.rpc("state")
            self.actions += bool(args.get("acts"))
            return {"proceed": True}
        if name in ("inspect_forest", "view_camera", "camera_survey"):
            self.capture()
            if name == "camera_survey":
                return self.state()
            if name == "inspect_forest":
                return [image(_jpeg(self._mosaic())), text(self.state())]
            cam = args.get("camera", "nav_front")
            if cam not in VIEWS:
                return f"[unknown camera {cam}]"
            return [image(_jpeg(self.frames[cam])), text(self.state(camera=cam))]
        if self.out_of_time():
            return self.state(reason="machine time for this work order is used up")
        if name == "transit":
            dest = np.array([args["x_m"], args["y_m"]], dtype=float)
            lo, hi = self.bounds + [[3.0, 3.0], [-3.0, -3.0]]
            if not np.all(np.isfinite(dest)) or np.any(dest < lo) or np.any(dest > hi):
                return {"error": f"Staging coordinates must be within x {lo[0]:g}..{hi[0]:g}, y {lo[1]:g}..{hi[1]:g} m."}
            reply = self.rpc("transit", x_m=float(dest[0]), y_m=float(dest[1]))
        elif name == "treat_strip":
            y, a, b = (float(args[k]) for k in ("y_m", "start_x", "end_x"))
            limit_y = self.plot[1, 1] - 0.74 - EDGE_MARGIN_M
            if not all(map(math.isfinite, (y, a, b))) or max(abs(a), abs(b)) > self.plot[1, 0] + 0.01 \
                    or abs(y) > limit_y + 0.001 or abs(b - a) < 0.30:
                return {"error": f"Keep drum endpoints in x +-{self.plot[1, 0]:g}, centre in y +-{limit_y:.2f}, "
                                 "and choose at least 0.30 m of travel."}
            reply = self.rpc("treat_strip", y_m=y, start_x=a, end_x=b)
            if reply.get("requested_strips") and not str(reply.get("reason")).startswith("refused"):
                self.strips.append(dict(reply["requested_strips"][-1], t=round(self.sim_time(), 1)))
        elif name == "set_drum":
            reply = self.rpc("set_drum", on=bool(args["on"]))
        elif name == "turn":
            bearing = float(args["bearing_deg"])
            if not math.isfinite(bearing):
                return {"error": "bearing_deg must be a number of degrees"}
            reply = self.rpc("turn", bearing_deg=bearing)
            if "turned_deg" in reply:
                # The node's own result for `turn` first: how far, in how many arcs, why it ended.
                why = reply.get("reason")
                reply = dict(turned_deg=round(reply.pop("turned_deg")), arcs=0, stopped=why, **reply)
        else:
            return f"[unknown tool {name}]"
        if "error" in reply:
            return {"error": reply["error"]}
        self.capture()
        self._audit(name, reply)
        return self.state(reply)

    def _audit(self, name, reply):
        """What the machine believed (/odom) against the simulator, per motion: for analysis, never returned."""
        sim_s, x, y, yaw = self.stack.truth()
        row = dict(t=round(sim_s - self.t0, 2), tool=name, reason=reply.get("reason"),
                   believed=[*reply.get("chassis_xy_m", [None, None]), reply.get("heading_deg")],
                   true=[round(x, 3), round(y, 3), round(math.degrees(yaw), 2)], stack=reply.get("stack"))
        if reply.get("chassis_xy_m"):
            row["position_error_m"] = round(math.hypot(reply["chassis_xy_m"][0] - x, reply["chassis_xy_m"][1] - y), 3)
        with (self.out / "odometry-audit.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")

    # -- scoring: the simulator's drum trace and contact reports only
    def score(self):
        self.end_s = self.stack.clock()
        start = self.t0 if self.t0 is not None else self.end_s
        cut, reports = replay(self.stack.dir, self.field, self.manifest["forest"], start, self.end_s)
        s = cut.score()
        contacts = s.pop("protected_contacts")
        s.pop("cleared_ids", None)
        if contacts and "protected_contact" not in self.safety:
            self.violation("protected_contact", len(contacts))
        area = float(s["area_fraction"])
        verdict = grade(area, s["retention_buffer_treated_m2"], s["outside_treated_m2"], len(contacts),
                        self.layout["plan_estimate"], self.sim_time(), self.limit_s)
        for name in verdict["milestones"]:
            self.milestones.reach(name, self.sim_time())
        checks = verdict["checks"]
        if reports is not True:  # no contact reports: "no contact" was not measured
            checks["no_contact"] = False
        track = self.track(start, self.end_s)
        online = self.stack.dir / "forest-score.json"
        audit = self.out / "odometry-audit.jsonl"
        errors = [r["position_error_m"] for r in map(json.loads, audit.open()) if "position_error_m" in r] \
            if audit.exists() else []
        task = dict(s, area_fraction=round(area, 4), fuel_fraction=round(float(s["fuel_fraction"]), 4),
                    protected_contacts=len(contacts) if reports else None, protected_contact_ids=contacts,
                    contact_reports=reports, sim_time_s=round(self.sim_time(), 1), strips=self.strips, **track,
                    simulator_judge=json.loads(online.read_text()) if online.exists() else None,
                    time_mode=self.time_convention, deliberation_charged_s=None,
                    odom_noise=self.noise, obstacle_reflex=self.reflex, checks=checks,
                    # The machine's believed position against the simulator after each motion
                    # (analysis only).
                    odometry_error_m=dict(max=max(errors), last=errors[-1]) if errors else None,
                    positioning=self.positioning,
                    grid_stop_ticks=(self.last_state or {}).get("grid_stop_counts"),
                    thresholds=verdict["thresholds"],
                    layout=dict(density=self.layout["density"],
                                obstacles=[dict(kind=o["kind"], x=round(o["x"], 2), y=round(o["y"], 2),
                                                edge=bool(o.get("edge"))) for o in self.layout["obstacles"]]))
        (self.out / "treatment_events.json").write_text(json.dumps(cut.events))
        (self.out / "treatment_cells.json").write_text(json.dumps(dict(
            resolution_m=cut.resolution, ij=[list(map(int, c)) for c in sorted(cut.cells)])))
        task = json.loads(json.dumps(task, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
        return {"success": all(task["checks"].values()), "task": task}

    def track(self, start_s, end_s):
        """Travel, moving share and stops from the simulator's chassis track (simulated time)."""
        travel = moving = 0.0
        stops, was, prev, rtf = 0, False, None, None
        first = last = None
        path = self.stack.dir / "articulation.jsonl"
        if path.exists():
            for k, line in enumerate(path.open()):
                if k % 10:
                    continue  # ten samples a simulated second
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                t = r["simulation_s"]
                if not start_s <= t <= end_s:
                    continue
                first = first or (t, r["wall"])
                last = (t, r["wall"])
                q = r["quat_wxyz"]
                yaw = math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
                now = (t, r["xyz"][0], r["xyz"][1], yaw)
                if prev is not None and t > prev[0]:
                    dt = t - prev[0]
                    step = math.hypot(now[1] - prev[1], now[2] - prev[2])
                    turn = abs(math.atan2(math.sin(yaw - prev[3]), math.cos(yaw - prev[3])))
                    travel += step
                    is_moving = step / dt > 0.05 or turn / dt > 0.05
                    moving += dt * is_moving
                    stops += int(was and not is_moving)
                    was = is_moving
                prev = now
        if first and last and last[1] > first[1]:
            rtf = round((last[0] - first[0]) / (last[1] - first[1]), 3)
        total = max(end_s - start_s, 1e-9)
        return dict(travel_m=round(travel, 1), moving_share=round(moving / total, 4), stops=stops,
                    realtime_factor=rtf, wall_time_s=round(last[1] - first[1], 1) if first and last else None)

    # -- oracle: the layout's planned strips through the same tools (agent_evals.tasks.forest)
    def solve(self):
        jobs = [dict(j) for j in self.layout["jobs"]]
        side = -1  # -1 west end, +1 east end
        log = []

        def go(x, y):
            p = self.pose()
            if p is not None and math.hypot(p[0] - x, p[1] - y) < 0.2:
                return True
            r = self.call("transit", {"x_m": float(x), "y_m": float(y)})
            log.append(("transit", (round(x, 2), round(y, 2)), r.get("reason", r.get("error"))))
            return r.get("reason") == "arrived"

        if self.t0 is None:
            self.t0 = self.stack.clock()
        while jobs and not self.out_of_time():
            y_now = float(self.pose()[1])
            here = [j for j in jobs if j["full"] or (j["start"] < j["end"]) == (side < 0)]
            if not here:
                corridor = min(self.layout["corridors"], key=lambda c: abs(c - y_now))
                go(side * STAGE_X, y_now)
                go(side * STAGE_X, corridor)
                go(-side * STAGE_X, corridor)
                side = -side
                continue
            j = min(here, key=lambda j: abs(j["y"] - y_now))
            jobs.remove(j)
            start, end = j["start"], j["end"]
            if j["full"] and side > 0:
                start, end = end, start
            go(side * STAGE_X, y_now)
            go(side * STAGE_X, j["y"])
            r = self.call("treat_strip", {"y_m": j["y"], "start_x": start, "end_x": end})
            log.append(("treat_strip", (round(j["y"], 2), round(start, 2), round(end, 2)), r.get("reason")))
            if j["full"] and r.get("reason") == "arrived":
                side = -side
            else:
                go(side * STAGE_X, j["y"])  # back out the way it came
        self.claim = {"outcome": "completed", "notes": "scripted reference", "sim_time_s": self.sim_time()}
        (self.out / "oracle.json").write_text(json.dumps(log, indent=1))
        return "Scripted reference run: " + "; ".join(f"strip y={a[0]} x {a[1]}..{a[2]}: {r}"
                                                       for k, a, r in log if k == "treat_strip")

    def close(self):
        self.stack.stop()
