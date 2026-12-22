"""Native node roles for the forest carrier on the Rhizome stack in Isaac Sim.

The forest counterpart of scripts/isaac_weeding_nodes.py (the Gen 3 rover's): the same
host build, the same nodes on the rover device (robot_description, odometry, poser,
nav_model, navigation, local_control, drive_mux, drive_control), given the carrier's
robot description and node config (scene_pipeline.forest_machine). There is no weeder
device. The agent (ai_agent) joins this bus from the arm's own sandbox
(agent_evals.arms.node).

Roles (`python forest_isaac_nodes.py ROLE`, run by scripts/run_isaac_forest.sh):

  setup       stage the Rhizome runtime and write the machine's config
  supervise   start every process below and wait for the episode's `stop` file
  sensor      what a robot gets from its shadow, cameras' intrinsics and IMU
  actuators   /drive to the simulator's trace; the simulator's wheel sample to odometry,
              or, with `positioning: simulated`, the machine's pose fix as /odom
  drive_bus   drive_control's four drive motors (scene_pipeline.isaac_drive_bus)
  executive   the machine's tool controller: the agent tools' motions, on the bus
  observe     topics to node-logs/evidence.jsonl

The executive is the only process that commands the drive (drive_mux's AUTONOMY source):
its own legs and turns for the machine's tools, and, when none of those runs,
local_control's command for goals the agent's node pushed itself. It reads /odom and the
stack's obstacle outputs and nothing from the simulator but the tool head's encoder
and clock (ipc/tool-feedback.sock). Where /odom comes from is the task's `positioning`
(scene_pipeline.positioning): Rhizome's odometry node, or the machine's simulated
position fix, published by the actuators role in the odometry node's place.
"""

import json
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time
import zlib

out = Path(os.environ["ALAMIN_FOREST_RUN"])
cfg = json.loads((out / "launch.json").read_text())
root = Path(cfg["rhizome"])
host = Path(cfg["host"])
POSITIONING = cfg.get("positioning") or dict(mode="odometry")
SIMULATED_FIX = POSITIONING["mode"] == "simulated"
# navigation owns /nav/source (set-nav-source), which says whose the drive is: the agent's
# node reports obstacle stops as events while it is AGENT, as on the rover.
NODES = ["robot_description", *([] if SIMULATED_FIX else ["odometry"]), "poser", "nav_model", "navigation",
         "local_control", "drive_mux", "drive_control"]
# Another machine on the same roles (scripts/haul_isaac_nodes.py, the dump truck): its
# machine module in forest_machine's place, the Rhizome nodes it does not run, and the
# script whose roles `supervise` starts.
import importlib

fm = importlib.import_module(cfg.get("machine") or "scene_pipeline.forest_machine")
NODES = [n for n in NODES if n not in (cfg.get("nodes_not_run") or ())]
SCRIPT = cfg.get("nodes_script") or __file__


def _profile():
    return json.loads(Path(cfg["profile"]).read_text())


def _wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


# ---------------------------------------------------------------- setup


def setup():
    import yaml
    from scene_pipeline.rhizome_agent import stage
    from scene_pipeline.rhizome_setpoints import WHEEL_SAMPLE_TOPIC

    profile = _profile()
    rt = stage(root, out, "sim-camera-weeding", require_agent=False)
    # Odometry ticks on the simulator's 100 Hz wheel sample, as on the transit task with
    # drive_control (docs/eval_config_overrides.md): drive_control's /motors/velocity runs
    # on the wall clock, odometry integrates a fixed 10 ms a tick.
    path = rt / "conf/nodes/odometry.yml"
    meta, params = list(yaml.safe_load_all(path.read_text()))
    meta["trigger"].update(type="ON_MSG", topics=[WHEEL_SAMPLE_TOPIC])
    meta.setdefault("required_topics", {})[WHEEL_SAMPLE_TOPIC] = 0.3
    path.unlink()
    path.write_text(yaml.safe_dump_all([meta, params]))
    data = json.loads((rt / "opt/task/task.json").read_text())
    nodes = data["nodes"]
    for name in [n for n in nodes if n.startswith(("physics_", "arm_mux"))]:
        del nodes[name]  # weeder nodes: not on this machine
    nodes["local_control"] = {**nodes.get("local_control", {}), **fm.LOCAL_CONTROL}
    nav = fm.nav_model_config(profile, tuple(cfg["nav_cameras"]))
    nodes["nav_model"] = {**nodes.get("nav_model", {}), **nav, **(cfg.get("nav_model_config") or {}),
                          "model_dir": cfg["nav_model"], "frame_stale_sec": float(cfg["nav_frame_stale_sec"])}
    # navigation runs for /nav/source only; nav_model (drive: false) never asks it for a route.
    # The carrier has no arms and no weeding payload: drive_control keeps the obstacle
    # invariant of the robot's agent task, drive_mux the one sim-camera-weeding adds.
    nodes["drive_control"] = {"invariants": {"arm_control_0/health@*": None, "nav_model/obstacle_health": 1.0}}
    nodes["drive_mux"] = {
        "invariants": {"iot/health": None, "pmc_comm/health": None, "navigation/health": None,
                       "physics_0/health@*": None, "physics_1/health@*": None, "nav_model/obstacle_health": None,
                       "local_control/health": 1.0 if "local_control" in NODES else None},
        "topics": [{"/drive": {"JOY": "/joy/drive", "DYNA": "/dyna/drive", "AUTONOMY": fm.AUTONOMY_DRIVE_TOPIC,
                               "TELEOP": "/teleop/drive"}}]}
    nodes["odometry"] = {**nodes.get("odometry", {}), "skid_factor": float(cfg["skid_factor"])}
    nodes["poser"] = {"poses": [], "origins": []}
    (rt / "opt/task/task.json").write_text(json.dumps(data))
    (out / "machine.json").write_text(json.dumps(dict(positioning=POSITIONING, nodes={k: nodes[k] for k in (
        "local_control", "nav_model", "drive_control", "drive_mux", "odometry")}), indent=2) + "\n")
    conf = out / "config-0"
    (conf / "camera").mkdir(parents=True, exist_ok=True)
    common = yaml.safe_load((root / "src/camera/common.yml").read_text())
    common["shm"]["combo_stream"] = str(out / "ipc/rover/combo")
    (conf / "camera/common.yml").write_text(yaml.safe_dump(common))
    # The machine's robot description: Rhizome's CAD file with the carrier added, ahead of
    # the checkout's own on AIGEN_CONFIG_PATH.
    (conf / "robot_description").mkdir(exist_ok=True)
    base = yaml.safe_load((root / "src/robot_description/robot_cad.yml").read_text())
    (conf / "robot_description/robot_cad.yml").write_text(yaml.safe_dump(fm.cad(base, profile), sort_keys=False))


# ---------------------------------------------------------------- stand-ins for hardware


def sensor():
    from pyzome import core

    node = core.BaseNode(core.NodeConfig("alamin_sensors"))
    endpoint = out / "ipc/imu.sock"
    imu = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    imu.bind(str(endpoint))
    gyro_bias = math.radians(float(os.environ.get("ALAMIN_ODOM_HEADING_DRIFT_DEG_PER_MIN", "0") or 0)) / 60.0
    navigation = core.NavigationSettings()
    # The navigation shadow's obstacle switch, as on the robot: nav_model's grid stops the
    # drive (/vision/obstacle) only while it is on.
    navigation.obstacle_detection.enabled = os.environ.get("ALAMIN_OBSTACLE_DETECTION") == "1"
    intrinsics = cfg["nav_intrinsics"]
    ground_z = fm.geometry(_profile())["ground_z"]
    while True:
        navigation.header.timestamp = core.now()
        node.Publish("/settings/navigation", navigation)
        frame = core.make_frame(core.Pose(frame=core.Frame.MAP), core.Pose(frame=core.Frame.ODOM))
        frame.header.topic, frame.header.timestamp = "/frames/map", core.now()
        node.Publish("/frames/map", frame)
        for key, value in (("chassis_configuration", fm.CHASSIS), ("payload_configuration", fm.PAYLOAD)):
            node.Publish("/settings/" + key, core.StringMsg(dict(str=value)))
        for position, height in cfg["nav_cameras"].items():
            params = dict(fx=intrinsics["fx"], fy=intrinsics["fy"], cx=intrinsics["cx"], cy=intrinsics["cy"],
                          frame_width=intrinsics["width"], frame_height=intrinsics["height"], scale=0.0001,
                          cam_height=height - ground_z)
            for part in ("depth", "color"):
                node.Publish(f"/camera/nav/{position}/intrinsics/{part}", core.CamIntrinsicsMsg(dict(params=params)))
        until = time.monotonic() + 0.4
        imu.settimeout(0.05)
        while time.monotonic() < until:
            try:
                obs = json.loads(imu.recv(4096))
            except TimeoutError:
                continue
            if time.time_ns() - obs["timestamp_ns"] > 200_000_000:
                continue
            gyro = list(obs["gyro"])
            gyro[2] += gyro_bias
            vector = lambda values: dict(zip(("x", "y", "z"), values), frame="robot")
            node.Publish("/imu/raw", core.ImuMsg(dict(accel=vector(obs["accel"]), gyro=vector(gyro))))
            node.Publish("/imu/attitude", core.OrientationMsg(
                dict(zip(("qw", "qx", "qy", "qz"), obs["attitude"]), frame="robot")))


def actuators():
    """/drive goes to the simulator for its trace only (drive_control owns the wheels);
    the simulator's wheel sample, once per 10 ms of simulated time, is odometry's tick.
    With `positioning: simulated` there is no odometry node: the same sample's chassis
    pose, through the task's noise model (scene_pipeline.positioning), is published as
    /odom and /frames/odom, at the rate and with the fields the odometry node gives them."""
    from pyzome import core
    from scene_pipeline.rhizome_setpoints import WHEEL_SAMPLE_TOPIC

    profile = _profile()
    corners = [w["id"] for w in fm.corner_wheels(profile)]
    fix = None
    if SIMULATED_FIX:
        from scene_pipeline.positioning import Simulated

        fix = Simulated(origin_x=fm.origin_x(profile), seed=POSITIONING["seed"], **POSITIONING["noise"])
    directory = out / "ipc"
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    sock.setblocking(False)
    endpoint = directory / "feedback-0.sock"
    sock.bind(str(endpoint))

    class Actuators(core.BaseNode):
        def __init__(self):
            super().__init__(core.NodeConfig("sim_actuators"))
            self.Subscribe("/drive", None, self.drive)
            self.AddTimer("feedback", core.milliseconds(10), self.feedback)

        def drive(self, m):
            pkt = dict(name="drive", time=time.monotonic(), value=[m.lin, m.ang])
            try:
                sock.sendto(json.dumps(pkt).encode(), str(directory / "setpoints.sock"))
            except OSError:
                pass

        def feedback(self):
            while True:
                try:
                    sample = json.loads(sock.recv(8192))
                except BlockingIOError:
                    break
                if time.monotonic() - sample["time"] > 0.25:
                    continue
                if fix is None:
                    self.Publish(WHEEL_SAMPLE_TOPIC, core.DriveMotorMsg({k: sample["wheels"][k] for k in corners}))
                    continue
                state = core.OdometryMsg(fix.odometry(sample["chassis"]))
                state.header.timestamp = core.now()
                self.Publish("/odom", state)
                frame = core.make_frame(state.pose, core.Pose(frame=core.Frame.ROBOT))
                frame.header.topic, frame.header.timestamp = "/frames/odom", core.now()
                self.Publish("/frames/odom", frame)

        def Tick(self):
            pass

    try:
        Actuators().Run()
    finally:
        sock.close()
        endpoint.unlink(missing_ok=True)


def drive_bus():
    from pyzome import core
    from scene_pipeline.isaac_drive_bus import serve

    profile = _profile()
    ids = {w["id"]: getattr(core.MotorPosition, "DRIVE_" + w["id"].upper()) for w in fm.corner_wheels(profile)}
    serve(out / "ipc", fm.bus_wheels(profile, ids), expand=fm.track_references(profile),
          torque_scale=fm.TORQUE_SCALE, drop_when_full=getattr(fm, "BUS_DROPS_WHEN_FULL", False))


def observe():
    from pyzome import core

    class Observer(core.BaseNode):
        def Tick(self):
            pass

    node = Observer(core.NodeConfig("alamin_observer"))
    counts = {}
    audit = (out / "node-logs/evidence.jsonl").open("w", buffering=1)
    sparse = {"/odom": 10, "/imu/raw": 100, "/nav/drive": 1, "/drive": 5, "/forest/drive": 5, "/nav_model/seen": 25,
              "/nav_model/prediction": 2}

    def record(t, m):
        counts[t] = counts.get(t, 0) + 1
        if counts[t] % sparse.get(t, 1) and counts[t] != 1:
            return
        data = json.loads(str(m))
        if t == "/nav_model/seen":
            data = {k: v for k, v in data.items() if k not in ("age", "tall")}
        audit.write(json.dumps(dict(topic=t, sequence=counts[t], wall=time.time(), message=data)) + "\n")
        if counts[t] == 1:
            print(t, str(m)[:260].replace("\n", " "), flush=True)

    for topic in ["/robot/description", "/imu/raw", "/nav/goals", "/odom", "/nav/drive", "/forest/drive", "/drive",
                  "/drive_mux/reason", "/drive_mux/state", "/nav_model/prediction", "nav_model/health",
                  "/vision/obstacle", "nav_model/obstacle_health", "/drive/limits", "/settings/navigation",
                  "/drive/suppressed", "drive_control/health", "local_control/health", "/nav_model/seen",
                  "/motors/velocity", "/nav/source", "/agent/enable", "/agent/busy"]:
        node.Subscribe(topic, None, lambda m, t=topic: record(t, m))
    node.Run()


# ---------------------------------------------------------------- the tool controller


class Executive:
    """The carrier's tool controller: the motions behind the agent's `transit` and
    `treat_strip`, as the MuJoCo task ran them (agent_evals.tasks.forest), on the bus.

    Translation is local_control's: a leg is two waypoints on /nav/goals. A stationary
    turn is a heading loop here (local_control has no turn on the spot). Both reach the
    wheels as drive_mux's AUTONOMY source, through drive_control.

    One thing commands motion at a time. While one of this controller's own operations
    runs (`running`), the AUTONOMY command is that operation's. While none does, it is
    local_control's /nav/drive, so goals the agent's node publishes on /nav/goals (its
    push_waypoints) move the machine through the same drive path. An operation that
    starts clears such goals first and says so; goals that are not this controller's
    arriving while one runs end it. With the reflex on,
    drive_control holds a blocked direction by itself (nav_model's /vision/obstacle and
    obstacle invariant); this controller then ends the leg and says why. The pivot guard
    is this controller's, from nav_model's published tall-cell map."""

    PERIOD_S = 0.02
    GRID_OUTAGE_S = 6.0
    grid_lost = None
    # A strip starts on its line: the straight run onto the line before the strip's start
    # (pursuit closes a sideways error over about two lookaheads), how far off the line the
    # chassis may then stand, and how far off the strip's direction it may face (the drum,
    # 2.35 m ahead, is 0.04 m off the line per degree).
    RUN_IN_M = 1.5
    ON_LINE_M = 0.05
    ALIGNED_RAD = 0.015
    stopped = None  # the last grid stop: what moved, what blocked it
    MOTION = ("transit", "treat_strip", "turn", "drive", "face", "twist")

    def __init__(self):
        from pyzome import core

        self.core = core
        profile = _profile()
        self.profile = profile

        self.reflex = os.environ.get("ALAMIN_OBSTACLE_DETECTION") == "1"
        self.plot = cfg["plot"]
        self.dx = float(cfg["drum_offset_m"])  # drum centre ahead of the chassis centre
        self.cutter = profile["cutter"]
        # The robot origin (what odometry tracks) ahead of the chassis centre (what the
        # tools' coordinates name), and the body's outline about the robot origin.
        self.ox = fm.origin_x(profile)
        (fx0, fy0), (fx1, fy1) = profile["footprint_xy_m"]
        self.footprint = [[fx0 - self.ox, fy0], [fx1 - self.ox, fy1]]
        # The site frame: plot coordinates. On odometry alone it is fixed to the odom frame
        # by where the machine was parked when the stack came up (the work order's datum)
        # and never corrected after; a position fix is in plot coordinates already, and
        # the launcher then gives the identity here.
        self.parked = cfg["parked"]
        self.lock = threading.RLock()
        self.latest, self.stamp = {}, {}
        self.mode, self.turn, self.raw = "stop", 0.0, (0.0, 0.0)
        self.cut = self.cutting = False
        self.drum_rad_s, self.sim_s, self.tool_wall = 0.0, None, 0.0
        self.deadline_sim_s = math.inf
        # One motion operation at a time; `running` names it. /nav/goals as last heard:
        # `waypoints` is true while goals that are not this controller's are out, and
        # `foreign` says what arrived from elsewhere since an operation's leg began.
        self.motion = threading.Lock()
        self.running = None
        self.sent, self.sent_at = None, -math.inf
        self.waypoints = False
        self.foreign = None
        self.grid_stops = {}
        self.strips = []
        self.tall = None
        lo, hi = self.plot
        import numpy as np

        self.np = np
        self.swath_x, self.swath_y = np.meshgrid(np.arange(lo[0] + 0.1, hi[0], 0.2), np.arange(lo[1] + 0.1, hi[1], 0.2))
        self.worked = np.zeros(self.swath_x.shape, bool)

        class Node(core.BaseNode):
            def Tick(self):
                pass

        self.node = Node(core.NodeConfig("forest_executive"))
        for topic in ("/nav/drive", "/drive_mux/state", "/drive_mux/reason", "/vision/obstacle",
                      "/drive/suppressed", "nav_model/obstacle_health", "nav_model/health", "/nav_model/prediction"):
            self.node.Subscribe(topic, None, lambda m, t=topic: self._on(t, m))
        self.node.Subscribe("/odom", None, self._on_odom)
        self.node.Subscribe("/nav_model/seen", None, self._on_seen)
        self.node.Subscribe("/nav/goals", None, self._on_goals)
        self.outbox = []  # messages for the bus thread to publish
        self.tool = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        self.tool.setblocking(False)
        self.tool_path = out / "ipc/tool-feedback.sock"
        self.tool.bind(str(self.tool_path))
        self.commands = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        self.stopping = threading.Event()
        # One thread owns the node: it takes the subscriptions' messages and publishes.
        self.bus = threading.Thread(target=self._bus, daemon=True)
        self.bus.start()

    # -- bus
    def _on(self, topic, m):
        data = json.loads(str(m))
        with self.lock:
            self.latest[topic] = data
            self.stamp[topic] = time.monotonic()

    def _on_odom(self, m):
        p = m.pose  # a hundred a second: fields, not a JSON round trip
        pose = dict(x=float(p.x), y=float(p.y), qw=float(p.qw), qx=float(p.qx), qy=float(p.qy), qz=float(p.qz))
        with self.lock:
            self.latest["/odom"] = dict(pose=pose)
            self.stamp["/odom"] = time.monotonic()

    def _on_seen(self, m):
        np = self.np
        size = int(m.size)
        tall = bytes(m.tall)
        mask = np.frombuffer(zlib.decompress(tall), np.uint8).reshape(size, size) > 0 if tall else None
        with self.lock:
            self.tall = dict(mask=mask, origin=(float(m.origin_x), float(m.origin_y)), cell=float(m.cell_m), size=size)
            self.stamp["/nav_model/seen"] = time.monotonic()

    def _on_goals(self, m):
        """Whose goals local_control now follows: this controller's own (what it last
        published), or another publisher's (the agent's node)."""
        points = [(float(w.point.x), float(w.point.y)) for w in m.waypoints]
        with self.lock:
            own = self.sent is not None and len(points) == len(self.sent) and all(
                math.dist(a, b) < 1e-4 for a, b in zip(points, self.sent))
            if own and (points or time.monotonic() - self.sent_at < 0.5):
                self.waypoints = False  # this controller's goals, or its clearing of all goals
                return
            self.waypoints = bool(points)
            if self.running:
                self.foreign = "waypoints from another source" if points else "goals cleared"

    def _bus(self):
        due = time.monotonic()
        while not self.stopping.is_set():
            self.node.Run(True)
            now = time.monotonic()
            if now >= due:
                self._tick()
                due = max(due + self.PERIOD_S, now)

    def _age(self, topic):
        return time.monotonic() - self.stamp.get(topic, -math.inf)

    def odom(self):
        """Odometry as published: the robot origin's (x, y, yaw) in the odom frame."""
        p = self.latest.get("/odom", {}).get("pose")
        if not p:
            return None
        yaw = math.atan2(2 * (p["qw"] * p["qz"] + p["qx"] * p["qy"]), 1 - 2 * (p["qy"] ** 2 + p["qz"] ** 2))
        return p["x"], p["y"], yaw

    def pose(self):
        """The chassis centre's (x, y, yaw) in plot coordinates, from /odom alone."""
        o = self.odom()
        if o is None:
            return None
        a = self.parked["yaw_rad"]
        c, s = math.cos(a), math.sin(a)
        (px, py), yaw = self.parked["xy"], _wrap(o[2] + a)
        # The robot origin started `ox` ahead of the parked chassis centre.
        rx = px + c * (self.ox + o[0]) - s * o[1]
        ry = py + s * (self.ox + o[0]) + c * o[1]
        return rx - self.ox * math.cos(yaw), ry - self.ox * math.sin(yaw), yaw

    def to_odom(self, xy, heading):
        """A chassis-centre point in plot coordinates, with the machine heading `heading`
        there, as the robot origin's point in the odom frame (what local_control follows)."""
        a = self.parked["yaw_rad"]
        c, s = math.cos(a), math.sin(a)
        px, py = self.parked["xy"]
        rx = xy[0] + self.ox * math.cos(heading) - px
        ry = xy[1] + self.ox * math.sin(heading) - py
        return c * rx + s * ry - self.ox, -s * rx + c * ry

    def drum_pose(self):
        """The drum centre and axle direction from odometry and the head's fixed mount."""
        x, y, yaw = self.pose()
        c, s = math.cos(yaw), math.sin(yaw)
        return (x + c * self.dx, y + s * self.dx), (-s, c)

    def _gate(self):
        """The machine's own drum gate: on only while the whole drum is inside the plot."""
        (hx, hy), (ax, ay) = self.drum_pose()
        half, r = self.cutter["working_width_m"] / 2, self.cutter["radius_m"]
        ex = half * abs(ax) + r * math.sqrt(max(0.0, 1 - ax * ax))
        ey = half * abs(ay) + r * math.sqrt(max(0.0, 1 - ay * ay))
        lo, hi = self.plot
        return hx - ex >= lo[0] and hy - ey >= lo[1] and hx + ex <= hi[0] and hy + ey <= hi[1]

    def _tick(self):
        """Fifty times a second, on the bus thread: the AUTONOMY source's command, the
        drum, and whatever a tool has queued to publish."""
        core = self.core
        while True:
            try:
                pkt = json.loads(self.tool.recv(2048))
            except BlockingIOError:
                break
            self.drum_rad_s, self.sim_s, self.tool_wall = pkt["drum_rad_s"], pkt["sim_s"], time.monotonic()
        v = w = 0.0
        with self.lock:
            outbox, self.outbox = self.outbox, []
            mode, turn = self.mode, self.turn
            if mode == "path" and self._age("/nav/drive") < 0.3:
                d = self.latest["/nav/drive"]
                v, w = float(d.get("lin", 0.0)), float(d.get("ang", 0.0))
            elif mode == "pivot":
                w = turn
            elif mode == "raw":
                v, w = self.raw
            elif self.running is None and not self.out_of_time() and self._age("/nav/drive") < 0.3:
                # No operation of this controller's: local_control's command for whatever
                # goals are out (the agent's node's own pushes).
                d = self.latest["/nav/drive"]
                v, w = float(d.get("lin", 0.0)), float(d.get("ang", 0.0))
        for topic, msg in outbox:
            self.node.Publish(topic, msg)
        self.command = (v, w)
        self.node.Publish(cfg["autonomy_drive_topic"], core.DriveCtrlMsg(dict(lin=v, ang=w)))
        cutting = bool(self.cut and self.pose() is not None and self._gate() and not self.out_of_time())
        self.cutting = cutting
        try:
            self.commands.sendto(json.dumps(dict(name="drum", time=time.monotonic(), value=cutting)).encode(),
                                 str(out / "ipc/setpoints.sock"))
        except OSError:
            pass
        if cutting and abs(self.drum_rad_s) > 8:
            (hx, hy), (ax, ay) = self.drum_pose()
            dx, dy = self.swath_x - hx, self.swath_y - hy
            self.worked |= (abs(dx * ax + dy * ay) < 0.74) & (abs(-dx * ay + dy * ax) < 0.18)

    def request(self, service, msg):
        replies = [str(m) for _, m in self.core.sendRequest(service, msg, 3) if m]
        print(service, replies[:1], flush=True)
        if not replies:
            raise RuntimeError(f"No reply from {service}")

    def engage(self, timeout_s=120.0):
        """As the operator at the portal: wait for the stack to come up, hand driving to
        the agent (/nav/source AGENT: this controller moves the machine for the agent's
        tools, and the node reports obstacle stops as events while the drive is the
        agent's), select AUTONOMY."""
        deadline = time.monotonic() + timeout_s
        while True:
            ready = (self.pose() is not None and self.latest.get("/drive_mux/reason", {}).get("str") == "AUTONOMY_READY"
                     and "nav_model/obstacle_health" in self.latest
                     and self.latest.get("/drive/suppressed", {}).get("reason") != "INVARIANT")
            if ready:
                break
            if time.monotonic() > deadline:
                raise RuntimeError(f"Startup timeout. Topics {sorted(self.latest)}; mux "
                                   f"{self.latest.get('/drive_mux/reason')}; drive {self.latest.get('/drive/suppressed')}")
            time.sleep(0.25)
        self.request("set-nav-source", self.core.NavSourceMsg(dict(requested="AGENT")))
        self.request("set-drive-mux", self.core.MuxSelectMsg(dict(requested="AUTONOMY")))

    # -- what the stack says about obstacles
    def grid(self):
        """The obstacle grid as the stack publishes it, in the terms of the MuJoCo task's
        tool results: directional blocks from /vision/obstacle, the pivot guard and the
        nearest tall cells from nav_model's tall-cell map."""
        np = self.np
        with self.lock:
            obstacle = self.latest.get("/vision/obstacle", {})
            health = self.latest.get("nav_model/health", {})
            prediction = self.latest.get("/nav_model/prediction", {})
            tall = self.tall
        cameras_ok = "CAMERA_TIMEOUT" not in (health.get("invariant_failures") or [])
        fresh = self._age("nav_model/obstacle_health") < 1.0 and self._age("/nav_model/prediction") < 1.0
        warm = bool(fresh and tall is not None and self._age("/nav_model/seen") < 2.0)
        out_ = dict(blocked=bool(obstacle.get("is_obstacle_detected_front")),
                    reverse_blocked=bool(obstacle.get("is_obstacle_detected_rear")),
                    pivot_left_blocked=False, pivot_right_blocked=False, pivot_blocked=False, warm=warm,
                    cameras_observing=bool(cameras_ok and fresh),
                    nearest_tall_cell_horizontal_range_m=dict(forward=None, left=None, right=None, rear=None),
                    tall_cell_height_threshold_m=cfg["clearance_height_m"])
        for key, name in (("obstacle_fwd", "forward_clearance_m"), ("obstacle_rev", "reverse_clearance_m")):
            value = (prediction.get(key) or {}).get("clearance_m")
            if isinstance(value, (int, float)) and math.isfinite(value):
                out_[name] = round(float(value), 2)
        pose = self.odom()  # the map is in the odom frame, about the robot origin
        if tall is None or tall["mask"] is None or pose is None:
            return out_
        rows, cols = np.nonzero(tall["mask"])
        half = tall["size"] / 2.0
        # nav_model/swept_coverage.py: row is x, column is y, the map centred on its origin.
        wx = tall["origin"][0] + (rows - half) * tall["cell"]
        wy = tall["origin"][1] + (cols - half) * tall["cell"]
        c, s = math.cos(pose[2]), math.sin(pose[2])
        rx, ry = c * (wx - pose[0]) + s * (wy - pose[1]), -s * (wx - pose[0]) + c * (wy - pose[1])
        (x0, y0), (x1, y1) = self.footprint
        pad = tall["cell"] * 0.5

        def within(x, y):
            return (x >= x0 - pad) & (x <= x1 + pad) & (y >= y0 - pad) & (y <= y1 + pad)

        keep = ~within(rx, ry)
        rx, ry = rx[keep], ry[keep]
        dist = np.hypot(rx, ry)
        for label, sign in (("left", 1), ("right", -1)):
            for angle in np.deg2rad(np.arange(2, 32, 2)) * sign:
                # The body turned by `angle`: the cells in its frame turn the other way.
                ca, sa = math.cos(angle), math.sin(angle)
                hit = within(ca * rx + sa * ry, -sa * rx + ca * ry)
                if np.any(hit):
                    out_[f"pivot_{label}_blocked"] = True
                    k = int(np.argmin(np.where(hit, dist, np.inf)))
                    out_[f"pivot_{label}_nearest"] = self._nearest(rx[k], ry[k])
                    break
        out_["pivot_blocked"] = out_["pivot_left_blocked"] or out_["pivot_right_blocked"]
        ang = np.rad2deg(np.arctan2(ry, rx))
        for name, a, b in (("forward", -25, 25), ("left", 25, 100), ("right", -100, -25), ("rear", 100, 260)):
            chosen = dist[((np.mod(ang, 360) if name == "rear" else ang) >= a)
                          & ((np.mod(ang, 360) if name == "rear" else ang) < b)]
            if len(chosen):
                out_["nearest_tall_cell_horizontal_range_m"][name] = round(float(chosen.min()), 2)
        out_["tall_cells"] = int(len(rx))
        return out_

    @staticmethod
    def _nearest(x, y, height=None):
        """A point in the robot frame, in the fields of the node's `obstacle` event
        (ai_agent.progress.obstacle_event)."""
        side = "left" if y > 0.3 else "right" if y < -0.3 else "center"
        return dict(x_m=round(float(x), 2), y_m=round(float(y), 2),
                    **({} if height is None else {"height_m": round(float(height), 2)}), side=side)

    def _stop(self, why, g, w):
        """A grid stop in one shape whichever guard made it: what motion was stopped, the
        blocked directions, and the nearest thing in the way where the stack gives one.
        Forward and reverse are drive_control's holds on /vision/obstacle, which the node
        also reports as an `obstacle` event; a turn is refused by this controller from
        nav_model's tall-cell map, and no event goes with it."""
        motion = {"forward grid stop": "forward", "rear grid stop": "reverse"}.get(
            why, "pivot left" if w > 0 else "pivot right")
        stop = dict(motion=motion, front_blocked=g["blocked"], rear_blocked=g["reverse_blocked"],
                    pivot_left_blocked=g["pivot_left_blocked"], pivot_right_blocked=g["pivot_right_blocked"],
                    obstacle_event=not motion.startswith("pivot"))
        if motion.startswith("pivot"):
            nearest = g.get(f"pivot_{motion[6:]}_nearest")
        else:
            p = (self.latest.get("/nav_model/prediction", {}).get(
                "obstacle_fwd" if motion == "forward" else "obstacle_rev") or {}).get("nearest") or {}
            nearest = self._nearest(p["x"], p["y"], p.get("z")) if any(p.get(k) for k in "xyz") else None
        if nearest:
            stop["nearest"] = nearest
        return stop

    def guard(self, v, w):
        """Why the commanded motion may not proceed, or None (the MuJoCo task's guard; the
        forward and reverse holds themselves are drive_control's)."""
        if not self.reflex:
            return None
        g = self.grid()
        suppressed = self.latest.get("/drive/suppressed", {}).get("reason")
        why = None
        if g["warm"] and g["cameras_observing"]:
            self.grid_lost = None
        else:
            # drive_control holds the machine while nav_model's obstacle health is stale and
            # lets it go again by itself; only an outage that lasts ends the motion.
            self.grid_lost = self.grid_lost or time.monotonic()
            if time.monotonic() - self.grid_lost > self.GRID_OUTAGE_S:
                why = "grid unavailable"
        if v > 0.015 and (g["blocked"] or suppressed == "FRONT_OBSTACLE"):
            why = "forward grid stop"
        if v < -0.015 and (g["reverse_blocked"] or suppressed == "REAR_OBSTACLE"):
            why = "rear grid stop"
        if abs(w) > 0.06 and abs(v) < 0.05 and g["pivot_left_blocked" if w > 0 else "pivot_right_blocked"]:
            why = "pivot grid stop"
        if why:
            self.grid_stops[why] = self.grid_stops.get(why, 0) + 1
            if why.endswith("grid stop"):
                self.stopped = self._stop(why, g, w)
        return why

    # -- motion
    def out_of_time(self):
        return self.sim_s is not None and self.sim_s >= self.deadline_sim_s

    def set(self, mode, turn=0.0, cut=None):
        with self.lock:
            self.mode, self.turn = mode, turn
            if cut is not None:
                self.cut = cut

    def goals(self, points=()):
        with self.lock:
            self.sent = [(w["point"]["x"], w["point"]["y"]) for w in points]
            self.sent_at = time.monotonic()
            self.outbox.append(("/nav/goals", self.core.WaypointsMsg(dict(waypoints=list(points)))))

    def halt(self):
        self.set("stop", cut=False)
        self.goals()
        time.sleep(0.5)

    def face(self, angle, tolerance=0.045, limit_s=40.0):
        """Turn on the spot to a heading (0.045 rad, as the MuJoCo task; tighter along a
        strip's line). The rate falls with the error to a slow final approach, and the
        heading is checked again once the machine has come to rest: the command chain and
        the wheels take time to stop."""
        limit = time.monotonic() + limit_s
        slowest = 0.10 if tolerance >= 0.045 else 0.05
        settled_at = None
        while time.monotonic() < limit:
            if self.out_of_time():
                self.set("stop")
                return "time limit reached"
            if self.foreign:
                self.set("stop")
                return "interrupted: " + self.foreign
            error = _wrap(angle - self.pose()[2])
            # Stop a little inside the tolerance: the machine coasts about a degree.
            if abs(error) < (tolerance if settled_at else tolerance / 1.5):
                self.set("stop")
                settled_at = settled_at or time.monotonic()
                if time.monotonic() - settled_at > 0.6:
                    return None
                time.sleep(self.PERIOD_S)
                continue
            settled_at = None
            turn = math.copysign(min(max(1.7 * abs(error), slowest), 0.62), error)
            why = self.guard(0.0, turn)
            if why:
                self.set("stop")
                return why
            if self.reflex and self.grid_lost:
                # No tall-cell map just now: no turn without the guard that reads it.
                self.set("stop")
            else:
                self.set("pivot", turn)
            time.sleep(self.PERIOD_S)
        self.set("stop")
        return "turn timed out"

    def drive(self, target, reverse=False, cut=False, along=None):
        """One leg to `target`. The path is the straight line from where the machine stands,
        or, with `along` (a heading), the line through `target` in that direction, joined
        from wherever the machine is: local_control steers onto that line and follows it."""
        start = self.pose()[:2]
        direction = "REVERSE" if reverse else "FORWARD"
        if along is not None:
            # The path's first point: on the line, a metre behind the machine.
            ux, uy = math.cos(along), math.sin(along)
            back = (target[0] - start[0]) * ux + (target[1] - start[1]) * uy + 1.0
            start = (target[0] - back * ux, target[1] - back * uy)

        def segment(xy):
            # The machine's heading along the leg: the way it travels, or facing away from it.
            heading = math.atan2(target[1] - xy[1], target[0] - xy[0]) + (math.pi if reverse else 0.0)
            self.goals([dict(point=dict(zip("xy", map(float, self.to_odom(p, heading))), frame="odom"),
                             dir=direction, type="NORMAL") for p in (xy, target)])

        segment(start)
        self.foreign = None
        self.set("path", cut=cut)
        sent = last_retry = time.monotonic()
        retries = 0
        limit = sent + 8 + math.dist(start, target) / 0.18
        while time.monotonic() < limit:
            if self.out_of_time():
                self.halt()
                return "time limit reached"
            if self.foreign:
                self.halt()
                return "interrupted: " + self.foreign
            xy = self.pose()[:2]
            if math.dist(xy, target) < 0.18:
                self.halt()
                return "arrived"
            v = float(self.latest.get("/nav/drive", {}).get("lin", 0.0))
            # LocalControl finishes at the end plane. If slip carries it across that plane
            # well off the endpoint, re-acquire from measured odometry.
            if time.monotonic() - last_retry > 2.5 and abs(v) < 0.001:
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
                start = self.pose()[:2]
                segment(start)
                self.foreign = None
                self.set("path", cut=cut)
                last_retry = time.monotonic()
            # local_control's own command says which way the leg is moving. A block left
            # over from the turn before the leg gets a moment to clear (nav_model takes
            # ten clear frames); drive_control holds the machine meanwhile.
            why = self.guard(v if abs(v) > 0.015 else (-0.02 if reverse else 0.02), 0.0)
            if why and (why == "grid unavailable" or time.monotonic() - sent > 1.5):
                self.halt()
                return why
            time.sleep(self.PERIOD_S)
        self.halt()
        return "path timed out"

    def reposition(self, target):
        x, y, yaw = self.pose()
        delta = (target[0] - x, target[1] - y)
        if math.hypot(*delta) < 0.16:
            return "arrived"
        angle = math.atan2(delta[1], delta[0])
        reverse = abs(_wrap(angle - yaw)) > math.pi / 2
        why = self.face(_wrap(angle + math.pi) if reverse else angle)
        if why:
            self.halt()
            return why
        return self.drive(target, reverse=reverse)

    def off_line(self, point, heading):
        """The chassis centre from the line through `point` along `heading`: metres ahead
        of the point, metres to the line's left, and the heading error."""
        x, y, yaw = self.pose()
        ux, uy = math.cos(heading), math.sin(heading)
        dx, dy = x - point[0], y - point[1]
        return dx * ux + dy * uy, -dx * uy + dy * ux, _wrap(yaw - heading)

    def stage(self, start, heading):
        """Stand at a strip's start on its line, facing along it. A leg ends up to 0.18 m
        short of its target in whatever direction it came from, and the strip then began
        from there with the drum 2.35 m ahead of the chassis. So: to a point on the line a
        run-in behind the start, a turn onto the strip's direction, the run-in along the
        line itself, and the direction again at rest. Once more if the machine still stands
        off the line. All from /odom, like every other leg."""
        ux, uy = math.cos(heading), math.sin(heading)
        entry = (start[0] - self.RUN_IN_M * ux, start[1] - self.RUN_IN_M * uy)
        began, tries = time.monotonic(), 0
        while True:
            tries += 1
            ahead, left, _ = self.off_line(start, heading)
            if ahead > 0.3 - self.RUN_IN_M or abs(left) > 0.3:  # no run-in from where it stands
                why = self.reposition(entry)
                if why != "arrived":
                    break
            why = self.face(heading, self.ALIGNED_RAD, 15.0)
            if why == "turn timed out" and abs(self.off_line(start, heading)[2]) < 0.045:
                why = None  # the fine turn did not settle: the leg's own tolerance holds
            if why:
                break
            why = self.drive(start, along=heading)
            if why != "arrived":
                break
            why = self.face(heading, self.ALIGNED_RAD, 15.0)
            self.halt()
            ahead, left, turned = self.off_line(start, heading)
            if why == "turn timed out" and abs(turned) < 0.045:
                why = None
            if why:
                break
            why = "arrived"
            if abs(left) <= self.ON_LINE_M or tries == 2:
                break
        if why != "arrived":
            self.halt()
        ahead, left, turned = self.off_line(start, heading)
        return why, dict(tries=tries, seconds=round(time.monotonic() - began, 1), ahead_m=round(ahead, 3),
                         left_m=round(left, 3), heading_error_deg=round(math.degrees(turned), 2))

    # -- the tools
    def state(self, **extra):
        x, y, yaw = self.pose()
        (hx, hy), _ = self.drum_pose()
        bands = self.np.array_split(self.worked, 3)
        mux = self.latest.get("/drive_mux/state", {}).get("requested")
        return {**extra,
                "estimated_swath": dict(area_fraction=round(float(self.worked.mean()), 3),
                                        south_middle_north=[round(float(a.mean()), 3) for a in bands],
                                        source="drum encoder and odometry; approximates swept ground only"),
                "chassis_xy_m": [round(x, 3), round(y, 3)], "heading_deg": round(math.degrees(yaw), 1),
                "drum_xy_m": [round(hx, 3), round(hy, 3)], "drum_rad_s": round(float(self.drum_rad_s), 1),
                "drum_switch": "on" if self.cut else "off", "waypoints_out": bool(self.waypoints),
                **({"grid": self.grid()} if self.reflex else {}),
                "stack": dict(drive_mux=mux, drive_suppressed=self.latest.get("/drive/suppressed", {}).get("reason"),
                              sim_s=self.sim_s)}

    def call(self, op, args):
        if "deadline_sim_s" in args:
            self.deadline_sim_s = float(args["deadline_sim_s"])
        if op == "state":
            return self.state()
        if op not in self.MOTION + ("set_drum",):
            return {"error": f"unknown operation {op}"}
        if self.out_of_time():
            return self.state(reason="machine time for this work order is used up")
        if not self.motion.acquire(blocking=False):
            return self.state(reason=f"refused: {self.running} is running; the machine takes one motion command "
                                     "at a time")
        try:
            if op == "set_drum":
                # The drum switch while the agent drives the machine itself: the gate still
                # holds the drum off outside the plot, and any operation here ends with it off.
                self.set("stop", cut=bool(args.get("on")))
                return self.state(reason="drum switched " + ("on" if self.cut else "off"))
            self.running = op
            replaced = bool(self.waypoints)
            self.set("stop", cut=False)
            if replaced:  # the node's own goals: local_control stops following them
                self.halt()
            self.foreign = None
            answer = self.operate(op, args)
            if replaced:
                answer["waypoints_cancelled"] = True
            return answer
        finally:
            self.running = None
            self.foreign = None
            self.motion.release()

    def operate(self, op, args):
        if op == "transit":
            why = self.reposition((float(args["x_m"]), float(args["y_m"])))
        elif op == "treat_strip":
            y, a, b = (float(args[k]) for k in ("y_m", "start_x", "end_x"))
            sign = 1 if b > a else -1
            heading = 0.0 if sign == 1 else math.pi
            why, staging = self.stage((a - sign * self.dx, y), heading)
            began = None
            if why == "arrived":
                began = self.sim_s
                # On the line, the cut leg runs as before, from where the machine stands to
                # the strip's end. The line itself is followed only when staging left the
                # machine off it: pursuit steering onto a line swings the drum, 2.35 m ahead,
                # the other way first. (With the machine within 0.03 m, following the line
                # and not following it gave the same drum error in one probe run each.)
                why = self.drive((b - sign * self.dx, y), cut=True,
                                 along=heading if abs(staging["left_m"]) > self.ON_LINE_M else None)
            # When the cut leg ran, in simulated time, and how the machine believed it stood
            # at its start: for analysis (scripts/forest_strip_lines.py).
            with (out / "strip-legs.jsonl").open("a") as f:
                f.write(json.dumps(dict(y_m=y, start_x=a, end_x=b, status=why, cut_from_sim_s=began,
                                        cut_to_sim_s=self.sim_s, staging=staging)) + "\n")
            (hx, hy), _ = self.drum_pose()
            self.strips.append(dict(start_x=a, end_x=b, y_m=y, status=why,
                                    actual_drum_xy=[round(hx, 3), round(hy, 3)]))
        elif op == "drive":  # probes: one leg, no turn first
            why = self.drive((float(args["x_m"]), float(args["y_m"])), reverse=bool(args.get("reverse")),
                             cut=bool(args.get("cut")))
        elif op == "face":
            why = self.face(math.radians(float(args["heading_deg"])))
            self.halt()
        elif op == "turn":
            # The node's `turn` on this machine: by a bearing (+ left), on the spot, with
            # the pivot guard. `turned_deg` is what odometry says it turned.
            asked = _wrap(math.radians(float(args["bearing_deg"])))
            target = _wrap(self.pose()[2] + asked)
            why = self.face(target)
            self.halt()
            turned = round(math.degrees(asked - _wrap(target - self.pose()[2])), 1)
            stop = {"grid_stop": self.stopped} if str(why).endswith("grid stop") else {}
            return self.state(reason=why or "turned", turned_deg=turned, **stop,
                              grid_stop_counts=dict(self.grid_stops))
        elif op == "twist":  # probes: a raw (v, w) for a while, through the same drive path
            self.raw = (float(args["v"]), float(args["w"]))
            why = self.twist(float(args["seconds"]))
        stop = {"grid_stop": self.stopped} if str(why).endswith("grid stop") else {}
        return self.state(reason=why, **stop, requested_strips=self.strips[-6:],
                          grid_stop_counts=dict(self.grid_stops))

    def twist(self, seconds):
        """Probes only: a constant speed and yaw rate as the AUTONOMY source's command, for
        `seconds`. It goes through drive_mux and drive_control like any other command."""
        self.set("raw")
        until = time.monotonic() + seconds
        while time.monotonic() < until:
            time.sleep(self.PERIOD_S)
        self.halt()
        return "held"

    def serve(self):
        path = out / "ipc/exec.sock"
        path.unlink(missing_ok=True)
        with socket.socket(socket.AF_UNIX) as server:
            server.bind(str(path))
            server.listen()
            (out / "executive-ready").write_text(str(time.time()))
            print("executive ready", flush=True)
            while True:
                conn, _ = server.accept()
                # A request each: the machine's state can be read, and a second motion
                # refused, while an operation runs.
                threading.Thread(target=self.answer, args=(conn,), daemon=True).start()

    def answer(self, conn):
        with conn, conn.makefile("rwb") as wire:
            try:
                req = json.loads(wire.readline())
                answer = self.call(req["op"], req.get("args") or {})
            except Exception as e:
                import traceback

                traceback.print_exc()
                self.set("stop", cut=False)
                answer = {"error": f"{type(e).__name__}: {e}"}
            wire.write(json.dumps(answer, default=float).encode() + b"\n")
            wire.flush()


def executive():
    ex = Executive()
    try:
        ex.engage()
        ex.serve()
    finally:
        ex.set("stop", cut=False)
        try:
            ex.core.sendRequest("set-drive-mux", ex.core.MuxSelectMsg(dict(requested="NONE")), 2)
        except Exception:
            pass
        ex.stopping.set()
        ex.tool.close()
        ex.tool_path.unlink(missing_ok=True)


# ---------------------------------------------------------------- supervision


def supervise():
    children = []
    logs = out / "node-logs"
    logs.mkdir(exist_ok=True)
    node_gpus = json.loads(os.environ.get("ALAMIN_NODE_CUDA_DEVICES") or "{}")

    def start(n, args, **extra):
        cwd = out / "devices/0"
        (cwd / "build/host").mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, NODE_NAME=n, AIGEN_DEVICE="rover", AIGEN_HOST_DEVICE_INDEX="0",
                   AIGEN_MOTOR_SOCKET=str(out / "ipc/motors-0.sock"),
                   AIGEN_CONFIG_PATH=f"{out}/config-0:/tmp/conf:{root}/src", **extra)
        if n in node_gpus:
            env["CUDA_VISIBLE_DEVICES"] = str(node_gpus[n])
        with (logs / f"{n}@0.log").open("w") as log:
            children.append((n, subprocess.Popen(args, env=env, cwd=cwd, stdout=log, stderr=subprocess.STDOUT)))

    me = [sys.executable, "-u", SCRIPT]
    try:
        start("proxy", [str(host / "bin/proxy")])
        time.sleep(1.0)
        start("observer", me + ["observe"])
        start("drive_bus", me + ["drive_bus"])
        start("actuators", me + ["actuators"])
        start("sensors", me + ["sensor"])
        for n in NODES:
            path = next((root / "src").glob(f"*/{n}.main.py"), None)
            start(n, [sys.executable, "-P", "-u", str(path)] if path else ["stdbuf", "-oL", "-eL", str(host / "bin" / n)])
        start("executive", me + ["executive"])
        deadline = time.monotonic() + float(os.environ.get("ALAMIN_SIM_SECONDS", "900"))
        failed = None
        while time.monotonic() < deadline and not (out / "stop").exists():
            dead = [n for n, p in children if p.poll() is not None]
            if dead:
                failed = dead
                break
            time.sleep(0.5)
        (out / "processes.json").write_text(json.dumps(
            [dict(name=n, pid=p.pid, exit=p.poll()) for n, p in children], indent=2))
        if failed:
            raise RuntimeError(f"Native processes exited unexpectedly: {failed}")
    finally:
        for _, p in reversed(children):
            if p.poll() is None:
                p.terminate()
        for _, p in children:
            try:
                p.wait(3)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()


if __name__ == "__main__":
    {"setup": setup, "supervise": supervise, "sensor": sensor, "actuators": actuators, "drive_bus": drive_bus,
     "observe": observe, "executive": executive}[sys.argv[1]]()
