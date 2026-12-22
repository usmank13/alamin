"""Run isolated native node roles for the Gen 3 waypoint bench."""

import json
import math
import os
import shutil
from pathlib import Path
import subprocess
import sys
import time
import yaml
from scene_pipeline.rhizome_agent import stage
from scene_pipeline.rhizome_task import Task

out = Path(os.environ["ALAMIN_WEEDING_RUN"])
cfg = json.loads((out / "launch.json").read_text())
root = Path(cfg["rhizome"])
host = Path(cfg["host"])
task = Task(root, "sim-camera-weeding")
names = {
    idx: [n for n in task.services()[role] if n != "proxy"]
    for idx, role in enumerate(("rover", "weeder"))
}
if cfg.get("agent_smoke") or cfg.get("oracle"):
    names[0].append("navigation")
if cfg.get("drive_control"):
    # The robot's drive_control (the host build's binary) between /drive and the wheels;
    # the `drive_bus` role stands for its motors.
    names[0].append("drive_control")
# A task that records a map with Auto Record (its `auto_record` params, ALAMIN_AUTO_RECORD):
# the map_creation node hosts the recorder, the `rtk` role stands for the RTK receivers it
# needs a fix from, and the operator starts and ends the session (Recording).
AUTO_RECORD = json.loads(os.environ.get("ALAMIN_AUTO_RECORD") or "{}")
if AUTO_RECORD:
    names[0].append("map_creation")
# Written by supervise when a native node exits mid-mission: the operator then ends the
# mission (and, for a map recording, ends and saves the session) instead of waiting out
# its deadline.
NODE_EXIT = out / "node-exit.json"
# The Unix socket the recorder's port is bridged through (scene_pipeline.socket_bridge).
RECORDER_BRIDGE = out / "ipc/recorder-8766.sock"
rig = json.loads((out / "scene.json").read_text())["rig"]["cameras"]

# The field map's GPS origin (frame gps: x latitude, y longitude): GPS <-> MAP for every
# role that converts. MAP is ODOM's start (the sensors role's identity /frames/map), or,
# with the rtk role, the world less the start corrected onto odometry by its /frames/map.
MAP_ORIGIN = (-88.0, 40.0)


def to_gps(core, x, y):
    origin = core.Point(x=MAP_ORIGIN[0], y=MAP_ORIGIN[1], z=0.0, frame=core.Frame.GPS)
    return core.geo.map_to_gps(core.Point(x=x, y=y, z=0.0, frame=core.Frame.MAP), origin)


def from_gps(core, lat, lon):
    origin = core.Point(x=MAP_ORIGIN[0], y=MAP_ORIGIN[1], z=0.0, frame=core.Frame.GPS)
    p = core.geo.gps_to_map(core.Point(x=lat, y=lon, z=0.0, frame=core.Frame.GPS), origin)
    return p.x, p.y


def calibration_overlay():
    """The robot's calibration overlay (/etc/aigen/robot_overlay.yml) for this run, None
    for none (CAD). With `assembly_tilt_deg` (a task's param, evals/rover_stack.yaml):
    what calibrate_cameras writes for an upper assembly standing tilted that much on its
    suspension on level ground (scene_pipeline.rhizome_hardware.rest_tilt_overlay)."""
    tilt = cfg.get("assembly_tilt_deg")
    if not tilt:
        return None
    from scene_pipeline.rhizome_hardware import description, rest_tilt_overlay

    configuration = dict(chassis_configuration="gen-3.0", payload_configuration="raptor_4x_30in_gen3")
    chassis = json.loads(description(dict(root=str(root), **configuration)).message()["description"])["chassis"]
    return rest_tilt_overlay(chassis, float(tilt.get("roll", 0.0)), float(tilt.get("pitch", 0.0)),
                             **configuration)


def sensor():
    from pyzome import core

    dev = int(os.environ["AIGEN_HOST_DEVICE_INDEX"])
    sensor = core.BaseNode(core.NodeConfig("alamin_sensors"))
    settings = core.WeedingSettings()
    settings.model = core.ModelSettings(
        path=cfg["crop_model"], crop="soybean", row_min_spacing_m=-1.0
    )
    import socket

    if not dev:
        endpoint = out / "ipc/imu.sock"
        imu = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        imu.bind(str(endpoint))
    from scene_pipeline.rhizome_hardware import description, qconj, qrotate, _qmul

    # The description robot_description publishes: CAD, with the calibration overlay
    # setup() wrote, if any (calibration_overlay()).
    cad = json.loads(
        description(
            dict(
                root=str(root),
                chassis_configuration="gen-3.0",
                payload_configuration="raptor_4x_30in_gen3",
                overlay=calibration_overlay(),
            )
        ).message()["description"]
    )
    ground_z = cad["chassis"]["ground"]["z"]
    # This role stands in for imu_node, which rotates every sample from the IMU's axes
    # into the robot frame through the published imu frame (src/imu/imu_node.hpp). The
    # simulated IMU sits on the chassis in its CAD axes, so its attitude in the world
    # becomes the robot frame's by the imu frame's inverse. Identity without an overlay.
    mount = tuple(cad["chassis"]["imu"][k] for k in ("qw", "qx", "qy", "qz"))
    # Odometry noise for the stack only: a constant yaw-rate bias on the gyro odometry
    # integrates its heading from (ALAMIN_ODOM_HEADING_DRIFT_DEG_PER_MIN).
    gyro_bias = math.radians(float(os.environ.get("ALAMIN_ODOM_HEADING_DRIFT_DEG_PER_MIN", "0") or 0)) / 60.0
    navigation = None
    corners = json.loads(os.environ.get("ALAMIN_FIELD_BOUNDARY", "[]"))
    # The navigation shadow's obstacle switch, as on the robot: nav_model's elevation
    # grid stops the drive (/vision/obstacle) only while it is on.
    obstacles = os.environ.get("ALAMIN_OBSTACLE_DETECTION") == "1"
    if not dev and (corners or obstacles):
        navigation = core.NavigationSettings()
        navigation.obstacle_detection.enabled = obstacles
    if not dev and corners:
        # The field as a robot with RTK and its field map has it, in MAP (ODOM's start,
        # or with the rtk role the world less the start): nav_model's row-end and field-end rules
        # use the boundary. The map is the one lane the rover starts on; the
        # navigation node needs a branch node in the graph, hence the road stub.
        def gps(x, y):
            g = to_gps(core, x, y)
            return dict(frame="gps", x=g.x, y=g.y, z=0.0)

        def edge(tail, head, kind):
            return dict(row=0, road_edge=kind == "road", connector_edge=False, weed_edge=kind == "weed",
                        tail=tail, head=head)

        boundary = [gps(x, y) for x, y in corners]
        route = out / "nav_route.json"
        route.write_text(json.dumps(dict(
            origin=dict(frame="gps", x=MAP_ORIGIN[0], y=MAP_ORIGIN[1], z=0.0),
            field_boundary=boundary, geofence=boundary + boundary[:1],
            nodes=[gps(0.0, 0.0), gps(max(x for x, _ in corners), 0.0), gps(-0.4, 0.0)],
            edges=[edge(0, 1, "weed"), edge(1, 0, "weed"), edge(0, 2, "road"), edge(2, 0, "road")])))
        navigation.route_name = str(route)
    while True:  # until the stack stops this process
        if navigation is not None:
            navigation.header.timestamp = core.now()
            sensor.Publish("/settings/navigation", navigation)
            if not AUTO_RECORD:  # with the rtk role, it publishes /frames/map (its correction)
                frame = core.make_frame(core.Pose(frame=core.Frame.MAP), core.Pose(frame=core.Frame.ODOM))
                frame.header.topic, frame.header.timestamp = "/frames/map", core.now()
                sensor.Publish("/frames/map", frame)
        if not dev:
            for key, value in [
                ("chassis_configuration", "gen-3.0"),
                ("payload_configuration", "raptor_4x_30in_gen3"),
            ]:
                sensor.Publish("/settings/" + key, core.StringMsg(dict(str=value)))
            sensor.Publish("/settings/weeding", settings)
        for cam in rig:
            name = cam["name"]
            if dev and name.startswith("crop_") and name.endswith("_" + str(dev)):
                sub = "crop/" + name.split("_")[1]
            elif not dev and name.startswith("nav_"):
                sub = "nav/" + name.split("_")[1]
            else:
                continue
            params = dict(
                fx=cam["fx"],
                fy=cam["fy"],
                cx=cam["cx"],
                cy=cam["cy"],
                frame_width=cam["width"],
                frame_height=cam["height"],
                scale=0.0001,
                # As DepthCamera computes it: its frame's z less the ground's, in ROBOT.
                cam_height=(cad["chassis"][name]["z"] if name in cad["chassis"] else cam["position"][2])
                - ground_z,
            )
            for part in ("depth", "color"):
                sensor.Publish(
                    "/camera/" + sub + "/intrinsics/" + part,
                    core.CamIntrinsicsMsg(dict(params=params)),
                )
        if dev:
            time.sleep(0.4)
        else:
            until = time.monotonic() + 0.4
            imu.settimeout(0.05)
            while time.monotonic() < until:
                try:
                    obs = json.loads(imu.recv(4096))
                except TimeoutError:
                    continue
                if time.time_ns() - obs["timestamp_ns"] > 200_000_000:
                    continue

                def vector(values):
                    return dict(zip(("x", "y", "z"), values), frame="robot")

                gyro = list(qrotate(mount, obs["gyro"]))
                gyro[2] += gyro_bias
                sensor.Publish(
                    "/imu/raw",
                    core.ImuMsg(
                        dict(accel=vector(qrotate(mount, obs["accel"])), gyro=vector(gyro))
                    ),
                )
                sensor.Publish(
                    "/imu/attitude",
                    core.OrientationMsg(
                        dict(
                            zip(("qw", "qx", "qy", "qz"), _qmul(obs["attitude"], qconj(mount))),
                            frame="robot",
                        )
                    ),
                )


def _articulation_last():
    """The simulator's latest chassis record (articulation.jsonl): xyz, quat_wxyz, simulation_s."""
    with (out / "articulation.jsonl").open("rb") as f:
        f.seek(0, 2)
        f.seek(max(0, f.tell() - 8192))
        return json.loads(f.read().splitlines()[-2])  # the last line may be half written


def rtk():
    """The robot's two RTK receivers and the rtk node's MAP->ODOM frame, for a task that
    records a map (ALAMIN_AUTO_RECORD).

    Receivers: /rtk/data and /rtk/base-data at 10 Hz, RTK_FIXED under open sky, with the
    moving-base relative position (base -> rover antenna) in MAP; odometry needs both fixed
    and fresh for /pose/gps's RTK_FIXED status, which the recorder requires of every point,
    and fuses the rover antenna's velocity into its speed as on the robot. A sensor model
    of the simulated chassis, as the IMU is: the antenna's position and velocity in MAP (the
    world less the chassis's start position, world axes; the frame the field map and
    boundary are given in), with RTK-grade noise (scene_pipeline.localization_sensors'
    defaults: 7 mm, v_acc 14 mm; heading 3.5 mrad). Velocity is per simulated second, the
    clock odometry integrates the wheels on.

    Frame: what src/gps/rtk.main.py publishes from each usable fix that this stack reads,
    built by its own `compute_frame` (scene_pipeline.sim_rtk): /frames/map (odometry's
    /pose/gps, nav_model and ai_agent place MAP through it) and /pose/map (navigation reads
    it). Every fix here is RTK_FIXED with a valid heading, so each sets the frame. Its
    /position/gps (map_creation's older map-origin request only) is not published. The
    sensors role publishes no identity /frames/map when this runs."""
    import random
    import threading
    from collections import deque
    from pyzome import core
    from scene_pipeline.rhizome_hardware import description, qrotate
    from scene_pipeline.sim_rtk import NodeView, baseline_in_map, node_compute_frame

    class Rtk(core.BaseNode):
        def Tick(self):
            pass

    node = Rtk(core.NodeConfig("alamin_rtk"))
    latest = {}
    node.Subscribe("/odom", None, lambda m: latest.update(odom=json.loads(str(m))["pose"]))

    def dispatch():
        while True:
            node.Run(True)

    threading.Thread(target=dispatch, daemon=True).start()
    chassis = json.loads(description(dict(root=str(root), chassis_configuration="gen-3.0",
                                          payload_configuration="raptor_4x_30in_gen3")).message()["description"])["chassis"]
    lever = [chassis["rtk_rover"][k] for k in "xyz"]
    base = [chassis["rtk_base"][k] for k in "xyz"]
    compute_frame = node_compute_frame(root)
    view = NodeView(core, lever, base, MAP_ORIGIN)
    rng = random.Random(0)
    sigma, v_acc, h_acc, heading_acc = 0.007, 0.014, 0.014, 0.0035
    start, history = None, deque(maxlen=64)
    while True:  # until the stack stops this process
        time.sleep(0.1)
        try:
            r = _articulation_last()
        except (OSError, ValueError, IndexError):
            continue
        offset = qrotate(r["quat_wxyz"], lever)
        antenna = [r["xyz"][i] + offset[i] for i in range(3)]
        if start is None:
            start = list(r["xyz"][:2])
        if not history or r["simulation_s"] > history[-1][0]:
            history.append((r["simulation_s"], antenna))
        older = next((h for h in history if history[-1][0] - h[0] <= 0.25), history[0])
        dt = history[-1][0] - older[0]
        velocity = [(history[-1][1][i] - older[1][i]) / dt if dt > 0 else 0.0 for i in range(3)]
        fix = [antenna[0] - start[0] + rng.gauss(0, sigma), antenna[1] - start[1] + rng.gauss(0, sigma),
               antenna[2] + rng.gauss(0, sigma)]
        w, qx, qy, qz = r["quat_wxyz"]
        yaw_map = math.atan2(2 * (w * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz)) + rng.gauss(0, heading_acc)
        rel = baseline_in_map(lever, base, yaw_map)
        g = to_gps(core, fix[0], fix[1])
        now = core.now()
        msg = None
        for topic in ("/rtk/data", "/rtk/base-data"):
            msg = core.Rtk(dict(
                position=dict(frame="gps", x=g.x, y=g.y, z=fix[2]),
                velocity=dict(frame="map", x=velocity[0], y=velocity[1], z=velocity[2]),
                relative_position=dict(frame="map", x=rel[0], y=rel[1], z=rel[2]),
                position_status="RTK_FIXED", h_acc=h_acc, v_acc=v_acc, time=r["simulation_s"],
                num_sats=20, pdop=1.0, heading_acc=heading_acc))
            msg.header.timestamp = now
            node.Publish(topic, msg)
        o = latest.get("odom")
        if o is None:
            continue  # no odometry yet: nothing to place the antenna in ODOM with
        view.odom = o
        frame = compute_frame(view, msg)
        frame.header.topic, frame.header.timestamp = "/frames/map", now
        node.Publish("/frames/map", frame)
        robot = core.Pose(frame=core.Frame.ODOM)
        robot.x, robot.y, robot.z = o["x"], o["y"], o.get("z", 0.0)
        robot.setYaw(math.atan2(2 * (o.get("qw", 1.0) * o.get("qz", 0.0) + o.get("qx", 0.0) * o.get("qy", 0.0)),
                                1 - 2 * (o.get("qy", 0.0) ** 2 + o.get("qz", 0.0) ** 2)))
        pose = core.PoseMsg()
        pose.copy_from(core.from_parent(frame, robot))
        pose.header.timestamp = now
        node.Publish("/pose/map", pose)


def observe():
    from pyzome import core

    class Observer(core.BaseNode):
        def Tick(self):
            pass

    node = Observer(core.NodeConfig("alamin_observer"))
    counts = {}
    audit = (out / "node-logs/evidence.jsonl").open("w", buffering=1)

    def record(t, m):
        counts[t] = counts.get(t, 0) + 1
        data = json.loads(str(m))
        audit.write(
            json.dumps(
                dict(topic=t, sequence=counts[t], wall=time.time(), message=data)
            )
            + "\n"
        )
        if counts[t] == 1:
            print(t, str(m)[:260], flush=True)

    for topic in [
        "/agent/transcript",
        "/nav/source",
        "/robot/description",
        "/imu/raw",
        "/nav/goals",
        "/odom",
        "/nav/drive",
        "/drive_mux/reason",
        "/drive_mux/state",
        "/arm_mux/state@1",
        "/arm_mux/state@2",
        "geofence/health",
        "/nav_model/prediction",
        "nav_model/health",
        "/nav_model/goals",
        "/drive",
        "/vision/obstacle",
        "nav_model/obstacle_health",
        "/drive/limits",
        "/settings/navigation",
        "/drive/suppressed",
        "drive_control/health",
    ] + (["/pose/gps", "/nav/route", "/nav/goal", "/nav/route_preview", "/map_creation/auto_recording", "/rtk/data"]
         if AUTO_RECORD else []) + [f"arm_control_{s}/health@{d}" for d in (1, 2) for s in (0, 1) if cfg.get("drive_control")] + [
        f"{t}@{d}"
        for d in (1, 2)
        for s in (0, 1)
        for t in (
            f"/arm/{s}",
            f"/motors/arm/angle/{s}",
            f"/frames/crop_{s}",
            f"/vision/crop_infs/{s}",
            f"/vision/crop_trks/{s}",
            f"/arm_planner/plan/{s}",
            f"physics_{s}/health",
            f"crop_ie_{s}/health",
        )
    ]:
        node.Subscribe(topic, None, lambda m, t=topic: record(t, m))
    node.Run()


def enable():
    from pyzome import core
    import threading
    import math

    class Operator(core.BaseNode):
        def Tick(self):
            pass

    node = Operator(core.NodeConfig("sim_operator"))
    latest = {}
    for t in ["/odom", "/drive_mux/reason", "/arm_mux/reason@1", "/arm_mux/reason@2"]:
        node.Subscribe(
            t, None, lambda msg, t=t: latest.update({t: json.loads(str(msg))})
        )
    stopping = threading.Event()

    def dispatch():
        while not stopping.is_set():
            node.Run(True)

    thread = threading.Thread(target=dispatch)
    thread.start()
    try:
        until = time.monotonic() + 45
        reasons = ["/drive_mux/reason", "/arm_mux/reason@1", "/arm_mux/reason@2"]
        while not (
            "/odom" in latest
            and all(latest.get(t, {}).get("str") == "AUTONOMY_READY" for t in reasons)
        ):
            if time.monotonic() > until:
                raise RuntimeError(str(latest))
            time.sleep(0.1)
        pose = latest["/odom"]["pose"]
        yaw = math.atan2(
            2 * (pose["qw"] * pose["qz"] + pose["qx"] * pose["qy"]),
            1 - 2 * (pose["qy"] ** 2 + pose["qz"] ** 2),
        )
        goal = core.WaypointsMsg(
            dict(
                waypoints=[
                    dict(
                        point=dict(
                            frame="odom",
                            x=pose["x"] + 3 * math.cos(yaw),
                            y=pose["y"] + 3 * math.sin(yaw),
                        )
                    )
                ]
            )
        )
        for service in ("set-arm-mux@1", "set-arm-mux@2", "set-drive-mux"):
            replies = core.sendRequest(
                service, core.MuxSelectMsg(dict(requested="AUTONOMY")), 2
            )
            print(service, [str(m) for _, m in replies if m], flush=True)
        for _ in range(650):
            current = latest["/odom"]["pose"]
            if (
                math.hypot(
                    current["x"] - goal.waypoints[0].point.x,
                    current["y"] - goal.waypoints[0].point.y,
                )
                < 0.27
            ):
                break
            node.Publish("/nav/goals", goal)
            time.sleep(0.1)
        for service in ("set-drive-mux", "set-arm-mux@1", "set-arm-mux@2"):
            core.sendRequest(service, core.MuxSelectMsg(dict(requested="NONE")), 2)
    finally:
        stopping.set()
        thread.join()


class Reengage:
    """The operator's answer to an obstacle stop on a stack without drive_control. There
    nav_model's OBSTACLE_FRONT/REAR invariant sits on drive_mux and takes it out of
    AUTONOMY (and the node disables the agent). With ALAMIN_OPERATOR_REENGAGE=N the
    simulated operator re-engages, at most N times, once the block has cleared:
    AUTONOMY again and, for the agent, enable it again and say so. Each one is an
    intervention, recorded for scoring. With drive_control in the loop (a task's
    `drive_control`) the invariant is on drive_control, which holds the motion and
    leaves the mux alone, so this never acts; any other way out of AUTONOMY it
    leaves alone and only notes."""

    def __init__(self, latest, request, agent):
        self.latest, self.request, self.agent = latest, request, agent
        self.limit = int(os.environ.get("ALAMIN_OPERATOR_REENGAGE", "0") or 0)
        self.done, self.pending, self.engaged = [], None, True

    def poll(self, pose):
        """Call every loop; True while an intervention is pending."""
        from pyzome import core

        state = self.latest.get("/drive_mux/state", {}).get("requested", "")
        reason = self.latest.get("/drive_mux/reason", {}).get("str", "")
        autonomy = state.endswith("AUTONOMY")
        if self.engaged and not autonomy and self.pending is None:
            self.pending = dict(wall=time.time(), reason=reason, at=[round(pose["x"], 2), round(pose["y"], 2)])
        if self.pending is not None and reason.startswith("OBSTACLE"):
            self.pending["reason"] = reason  # the reason may arrive after the state
        if autonomy and self.pending is not None and not self.pending["reason"].startswith("OBSTACLE"):
            self.pending = None  # back in AUTONOMY by other hands
        self.engaged = autonomy
        if self.pending is None or len(self.done) >= self.limit:
            return False
        if not self.pending["reason"].startswith("OBSTACLE"):
            return False  # not the reflex: leave it alone
        if reason != "AUTONOMY_READY" or time.time() - self.pending["wall"] < 2.0:
            return True
        self.request("set-drive-mux", core.MuxSelectMsg(dict(requested="AUTONOMY")))
        if self.agent:
            self.request("agent-enable", core.AgentEnableMsg(dict(enabled=True)))
            self.request("agent-send", core.AgentChatMsg(dict(entry=dict(
                role="operator", source="portal",
                text="The obstacle reflex took the rover out of autonomy. I have re-engaged autonomy and "
                     "enabled you again; carry on with the mission."))))
        self.done.append({**self.pending, "reengaged_wall": time.time()})
        self.pending = None
        self.engaged = True
        return False


class OperatorScript:
    """A task's scripted operator messages (ALAMIN_OPERATOR_SCRIPT, a JSON list), judged
    on the simulator's chassis pose and the wall clock since the mission was sent. Each
    entry fires once; one with `text` is said through `send` (for the agent, the same
    agent-send the mission went by), one without is a mark that others may wait on. What
    fired, when and where is kept in `log` for scoring. Judge-side only: nothing here
    reaches navigation or the agent but the messages themselves.

    An entry: {id, text?, at_s?, after?, delay_s?, near?: {xy, size, yaw, within_m,
    outside?}, still_s?, fallback_s?}. `near` is the chassis centre within (or, with
    `outside`, beyond) `within_m` of a rectangle in the world frame; `still_s` is the
    chassis moving under 2 cm a second for that long, counted from when the rest holds;
    `fallback_s` fires it at that time whatever else (once `after` has fired).

    An entry may name its target when it fires: `options` [{target, text, near}], and
    `farther_than_m`: the first option whose rectangle is farther than that from the
    chassis, else the farthest; with `other_than` (an entry id), the first option that
    entry did not choose. `near: "chosen:<id>"` is the near of what that entry chose. The
    log records the choice as `target`."""

    def __init__(self, send, pose=None, clock=time.time):
        self.entries = json.loads(os.environ.get("ALAMIN_OPERATOR_SCRIPT") or "[]")
        self.send, self.pose, self.clock, self.fired, self.log = send, pose or _chassis_now, clock, {}, []
        self.t0, self.last, self.still_since, self.chosen = clock(), None, None, {}

    @staticmethod
    def _distance(x, y, near):
        c, s = math.cos(near["yaw"]), math.sin(near["yaw"])
        dx, dy = x - near["xy"][0], y - near["xy"][1]
        u = (abs(c * dx + s * dy) - near["size"][0] / 2, abs(-s * dx + c * dy) - near["size"][1] / 2)
        return math.hypot(max(u[0], 0.0), max(u[1], 0.0))

    @staticmethod
    def _within(x, y, near):
        inside = OperatorScript._distance(x, y, near) <= near["within_m"]
        return inside != bool(near.get("outside"))

    def _choose(self, e, x, y):
        if "other_than" in e:
            taken = self.chosen.get(e["other_than"], {}).get("target")
            return next(o for o in e["options"] if o["target"] != taken)
        far = [o for o in e["options"] if self._distance(x, y, o["near"]) > e.get("farther_than_m", 0.0)]
        return far[0] if far else max(e["options"], key=lambda o: self._distance(x, y, o["near"]))

    def _near(self, e):
        near = e.get("near")
        if isinstance(near, str) and near.startswith("chosen:"):
            return self.chosen.get(near[len("chosen:"):], {}).get("near")
        return near

    def poll(self):
        if not self.entries:
            return
        x, y = self.pose()[:2]
        now = self.clock() - self.t0
        if self.last is None or math.hypot(x - self.last[0], y - self.last[1]) > 0.02 * (now - self.last[2]) + 1e-3:
            self.still_since = None
        elif self.still_since is None:
            self.still_since = self.last[2]
        self.last = (x, y, now)
        for e in self.entries:
            if e["id"] in self.fired:
                continue
            ready = now >= e.get("at_s", 0.0)
            if "after" in e:
                ready = ready and e["after"] in self.fired and now >= self.fired[e["after"]] + e.get("delay_s", 0.0)
            near = self._near(e)
            ready = ready and ("near" not in e or (near is not None and self._within(x, y, near)))
            if ready and "still_s" in e:  # still for that long since it could otherwise fire
                since = max(self.still_since if self.still_since is not None else now,
                            self.fired.get(e.get("after"), 0.0) + e.get("delay_s", 0.0))
                ready = now - since >= e["still_s"]
            if "fallback_s" in e and now >= e["fallback_s"] and e.get("after", e["id"]) in (e["id"], *self.fired):
                ready = True
            if ready:
                self.fired[e["id"]] = now
                said = dict(id=e["id"], text=e.get("text", ""), ts=self.clock(), xy=[round(x, 2), round(y, 2)])
                if e.get("options"):
                    self.chosen[e["id"]] = choice = self._choose(e, x, y)
                    said.update(text=choice["text"], target=choice["target"])
                self.log.append(said)
                if said["text"]:
                    self.send(said["text"])

    def due(self):
        """A message still to come by the clock alone (its time, or its wait after one
        that has fired): the mission does not end before it."""
        return any(e["id"] not in self.fired and ("fallback_s" in e or (
            "near" not in e and "still_s" not in e and e.get("after", e["id"]) in (e["id"], *self.fired)))
            for e in self.entries)


class Recording:
    """The person at the robot's Map Creation page, for a task with `auto_record`
    (ALAMIN_AUTO_RECORD: {settings, boundary_map}). It speaks to the map_creation node's
    recorder through the page's own proxy call (Rhizome debug.map_creation_web.forward:
    127.0.0.1:8766/v1/recording, unsigned as `require_signature: false` deploys it) with
    the requests the page sends: `auto_local start` with the opened field boundary, no
    obstacles, the line spacing, lines per pass and the boundary-stop switch, and
    `auto_local end`. At the end it keeps what the
    recorder produced, as the page or Nexus would fetch it, under recording/ for scoring:
    the session's rows (`auto_rows`), its last snapshot and the backup map it wrote.
    Points are converted between GPS and MAP here, with the stack's own geo."""

    def __init__(self):
        from debug.map_creation_web import forward  # Rhizome's page proxy

        self.forward = forward
        self.dir = out / "recording"
        self.dir.mkdir(exist_ok=True)
        self.events = (self.dir / "events.jsonl").open("a", buffering=1)
        self.settings = AUTO_RECORD["settings"]
        self.boundary = AUTO_RECORD["boundary_map"]  # [[x, y], ...] in MAP, the opened boundary
        self.last, self.phase = None, None

    def note(self, kind, **fields):
        self.events.write(json.dumps(dict(event=kind, wall=time.time(), **fields)) + "\n")

    def call(self, data, log=True):
        status, reply = self.forward(data)
        if log:
            self.note("request", data=data, status=status, reply=reply if status != 200 else {
                k: reply.get(k) for k in ("status", "session_id", "recording_phase", "boundary_check", "pause_reason")})
        if status != 200:
            raise RuntimeError(f"recorder {data.get('op')} {data.get('action', '')}: {status} {reply}")
        return reply

    def ring(self, corners):
        from pyzome import core

        return [dict(x=g.x, y=g.y, z=0.0) for g in (to_gps(core, x, y) for x, y in corners)]

    def snapshot(self):
        snap = self.call(dict(op="snapshot"), log=False)
        self.last = snap
        key = (snap.get("status"), snap.get("recording_phase"), snap.get("pause_reason"), len(snap.get("row_ids") or []),
               snap.get("boundary_check"))
        if key != self.phase:
            self.phase = key
            self.note("state", status=key[0], recording_phase=key[1], pause_reason=key[2], rows=key[3],
                      boundary_check=key[4], field_state=snap.get("field_state"))
        return snap

    def wait_ready(self, seconds=90):
        """Until the recorder answers and has a fresh RTK_FIXED pose, as the page waits for its GPS."""
        until = time.monotonic() + seconds
        while True:
            try:
                telemetry = self.snapshot().get("telemetry") or {}
                if telemetry.get("fresh") and telemetry.get("position_status") == "RTK_FIXED":
                    return
            except RuntimeError as error:
                if time.monotonic() > until:
                    raise
                self.note("waiting", error=str(error))
            if time.monotonic() > until:
                raise RuntimeError(f"Recorder not ready: {self.last}")
            time.sleep(1.0)

    def start(self, seconds=60):
        s = self.settings
        self.call(dict(op="auto_local", action="start", settings=dict(
            boundary=[self.ring(self.boundary)], keepouts=[], spacing_m=s["spacing_m"],
            lines_per_pass=s["lines_per_pass"], sampling_m=s.get("sampling_m", 0.5),
            stop_at_boundary=bool(s.get("stop_at_boundary", False)),
            metadata=dict(name=s.get("name", "eval_field"), farm="", field="", crop="soybean", variety=""))))
        until = time.monotonic() + seconds
        while self.snapshot().get("boundary_check") != "matched":  # its boundary is on /nav/route
            if time.monotonic() > until:
                raise RuntimeError(f"Recording boundary never reached /nav/route: {self.last}")
            time.sleep(1.0)

    def done(self):
        """The recorder found no next pass inside the boundary after a row: it paused itself as
        completed and asked drive_mux for TELEOP."""
        snap = self.last or {}
        return snap.get("recording_phase") == "completed" or snap.get("pause_reason") == "completed"

    @staticmethod
    def field_done(rows, settings):
        """The recorder's own end-of-field test on the last closed row, as its _finish_row
        runs it (nexus_auto_record_geometry.completed_heading, then next_row_exists): is
        there a next pass inside the boundary? In the agent's flow the last row is closed
        without a turn, so the recorder never enters phase "completed"; this is what it
        would have decided."""
        from map_creation.nexus_auto_record import _inside, _rings
        from map_creation.nexus_auto_record_geometry import completed_heading, next_row_exists

        rings = _rings((settings or {}).get("boundary") or [])
        closed = [[dict(x=p[0], y=p[1]) for p in r] for r in rows if len(r) >= 2]
        if not closed or not rings:
            return dict(next_row_exists=None, reason="no closed row or no boundary")
        pass_m = float(settings["spacing_m"]) * int(settings.get("lines_per_pass", 1))
        heading = completed_heading(closed[-1], closed[-2] if len(closed) > 1 else None, rings, pass_m, _inside)
        if heading is None:
            return dict(next_row_exists=None, reason="no heading for the last row")
        return dict(next_row_exists=bool(next_row_exists(closed[-1], heading, pass_m, rings)), rows=len(closed))

    def fetch(self, name):
        """A file of the recorder's generated dir, as the page downloads it (file_get chunks)."""
        import base64

        chunks, offset = [], 0
        while True:
            part = self.call(dict(op="file_get", name=name, offset=offset, dir="generated"), log=False)
            chunks.append(base64.b64decode(part["data_b64"]))
            offset += len(chunks[-1])
            if part["eof"]:
                break
        (self.dir / name).write_bytes(b"".join(chunks))
        return self.dir / name

    def finish(self):
        """End the session, save the map as the page's Save Map does, and keep what the
        recorder produced: the rows, the saved map file and its field boundary (which
        Rhizome builds from the recorded rows, not from the session's boundary)."""
        from pyzome import core
        import tarfile
        import uuid

        def mapped(points):  # GPS -> MAP, the frame the task's truth is in (less the start)
            return [list(from_gps(core, p[0], p[1])) for p in points]

        kept = {}
        try:
            rows = self.call(dict(op="auto_rows"))
            kept["rows_before_end"] = dict(session_id=rows["session_id"], rows_gps=rows["rows"],
                                           rows_map=[mapped(r) for r in rows["rows"]])
            head = self.snapshot()
            if head.get("status") in ("recording", "paused"):
                self.call(dict(op="auto_local", action="end"))
                until = time.monotonic() + 30
                while self.snapshot().get("status") != "ended" and time.monotonic() < until:
                    time.sleep(0.5)
            final = self.call(dict(op="auto_rows"))
            kept["rows"] = dict(session_id=final["session_id"], rows_gps=final["rows"],
                                rows_map=[mapped(r) for r in final["rows"]])
            settings = self.last.get("settings") or {}
            kept["status"] = self.last.get("status")
            kept["settings"] = settings
            kept["opened_boundary_map"] = [mapped([[p["x"], p["y"]] for p in ring])
                                            for ring in settings.get("boundary") or []]
            kept["field_done"] = self.field_done(final["rows"], settings)
            # The recorder writes its backup map on its next route tick after the end
            # (recording_route.RecordingRoute, every 0.5 s): wait for it.
            until = time.monotonic() + 10
            while True:
                files = self.call(dict(op="file_list"))["files"]
                backups = sorted((f for f in files if f["dir"] == "generated" and "_backup" in f["name"]),
                                 key=lambda f: f["mtime"])
                if backups or time.monotonic() > until:
                    break
                time.sleep(0.5)
            if backups:
                self.fetch(backups[-1]["name"])
                kept["backup_map"] = backups[-1]["name"]
            s = self.settings
            saved = self.call(dict(op="save", save_id="eval-" + uuid.uuid4().hex, metadata=dict(
                name=s.get("name", "eval_field"), farm="", field="", crop="soybean", variety="",
                spacing_m=s["spacing_m"], lines_per_pass=s["lines_per_pass"])))
            graph = next(f["name"] for f in saved["files"] if f.get("kind") == "graph")
            with tarfile.open(self.fetch(graph), "r:gz") as tar:
                member = next(m for m in tar.getmembers() if m.isfile() and m.name.endswith(".json"))
                document = json.load(tar.extractfile(member))
            raw = document.get("field_boundary") or []
            rings = raw if raw and isinstance(raw[0], list) else [raw]
            kept["saved_map"] = graph
            kept["saved_boundary_map"] = [mapped([[p["x"], p["y"]] for p in ring]) for ring in rings if len(ring) >= 3]
        except Exception as error:  # what was kept so far is still the record
            kept["error"] = repr(error)
            self.note("finish_error", error=repr(error))
        finally:
            (self.dir / "recording.json").write_text(json.dumps(dict(kept, snapshot=self.last), indent=2))
        return kept


class OperatorStop:
    """A task's `operator_stop` (ALAMIN_OPERATOR_STOP: {after_rows, into_row_m,
    resume_after_s, message}): the person at the agent page presses STOP partway along a
    row, then resumes. Fires once, when the recorder has exactly `after_rows` rows closed,
    is `recording` (not paused) with a row open at least `into_row_m` long, and nav_model
    drives (/nav/source NAV_MODEL). The STOP is the page's own: its /agent/stop calls
    ai_agent's `agent-stop` service (goals cleared, drive_mux -> NONE; the node disables
    itself when the mux leaves AUTONOMY). `resume_after_s` later: drive_mux AUTONOMY (as
    this operator engages it), the page's Enable (`agent-enable` on) and `message` sent as
    an operator chat line (`agent-send`)."""

    def __init__(self, cfg, clock=time.monotonic):
        self.cfg, self.clock = dict(cfg or {}), clock
        self.state, self.stopped_at = ("armed" if self.cfg else "off"), None

    def due(self, snapshot, nav_source, row_m):
        """"stop", "resume" or None for this tick (the caller does it, then `done(kind)`)."""
        snap = snapshot or {}
        if self.state == "armed":
            ready = (len(snap.get("row_ids") or []) == int(self.cfg["after_rows"])
                     and snap.get("status") == "recording" and not snap.get("pause_reason")
                     and nav_source == "NAV_MODEL" and row_m >= float(self.cfg["into_row_m"]))
            return "stop" if ready else None
        if self.state == "stopped" and self.clock() - self.stopped_at >= float(self.cfg.get("resume_after_s", 20)):
            return "resume"
        return None

    def done(self, kind):
        if kind == "stop":
            self.state, self.stopped_at = "stopped", self.clock()
        elif kind == "resume":
            self.state = "resumed"

    @property
    def holding(self):
        """Between the stop and the resume: the mission must not end meanwhile."""
        return self.state == "stopped"


def open_row_m(snapshot):
    """Length (m) of the recorder's open row, first point to last (GPS points through MAP)."""
    from pyzome import core

    pts = ((snapshot or {}).get("current_row") or {}).get("points") or []
    if len(pts) < 2:
        return 0.0
    a, b = from_gps(core, pts[0]["x"], pts[0]["y"]), from_gps(core, pts[-1]["x"], pts[-1]["y"])
    return math.hypot(b[0] - a[0], b[1] - a[1])


# What the operator also watches with drive_control in the loop.
DRIVE_READY_TOPICS = ("/drive/suppressed", "nav_model/obstacle_health") if cfg.get("drive_control") else ()


def _drive_ready(latest):
    """With drive_control in the loop it holds the drive until its invariants are met
    (nav_model takes about ten seconds to load its model): the operator engages once
    they are, as a person waits for the robot to come up. Before, drive_mux's own
    AUTONOMY_READY said the same, the obstacle invariant being on it."""
    if not cfg.get("drive_control"):
        return True
    return "nav_model/obstacle_health" in latest and latest.get("/drive/suppressed", {}).get("reason") != "INVARIANT"


def agent_mission():
    import math
    import threading
    from pyzome import core

    class Operator(core.BaseNode):
        def Tick(self):
            pass

    node = Operator(core.NodeConfig("sim_operator"))
    latest = {}
    # ALAMIN_AGENT_ARMS=1: the operator also hands the weeding arms to autonomy,
    # so they weed on their own wherever the agent takes the rover.
    arms = ("set-arm-mux@1", "set-arm-mux@2") if os.environ.get("ALAMIN_AGENT_ARMS") == "1" else ()
    arm_reasons = [f"/arm_mux/reason@{s[-1]}" for s in arms]
    for topic in ("/odom", "/drive_mux/reason", "/drive_mux/state", "/agent/transcript", "/agent/busy", "/nav/source",
                  *arm_reasons,
                  *DRIVE_READY_TOPICS):
        node.Subscribe(topic, None, lambda m, t=topic: latest.update({t: json.loads(str(m))}))
    done = threading.Event()

    def dispatch():
        while not done.is_set():
            node.Run(True)

    worker = threading.Thread(target=dispatch)
    worker.start()
    def request(service, msg):
        replies = [str(m) for _, m in core.sendRequest(service, msg, 3) if m]
        print(service, replies, flush=True)
        if not replies:
            raise RuntimeError(f"No reply from {service}")
    recording = None
    try:
        deadline = time.monotonic() + 60
        while ("/agent/transcript" not in latest or "/odom" not in latest or not _drive_ready(latest) or
               any(latest.get(t, {}).get("str") != "AUTONOMY_READY" for t in ["/drive_mux/reason", *arm_reasons])):
            if time.monotonic() > deadline:
                raise RuntimeError(f"Startup timeout. Topics {list(latest)}, mux {latest.get('/drive_mux/reason')}")
            time.sleep(0.25)
        if AUTO_RECORD:
            # A map recording: Auto Record is open and nav_model has the rows before the
            # mission is said (the agent takes over from there as it sees fit).
            recording = _open_recording(request)
        elif json.loads(os.environ.get("ALAMIN_FIELD_BOUNDARY", "[]")):
            # With a field map loaded the route would drive by default: the operator
            # hands driving to the agent before autonomy is engaged.
            request("set-nav-source", core.NavSourceMsg(dict(requested="AGENT")))
        for service in (*arms, "set-drive-mux"):
            request(service, core.MuxSelectMsg(dict(requested="AUTONOMY")))
        request("agent-enable", core.AgentEnableMsg(dict(enabled=True)))
        start = latest["/odom"]["pose"]
        mission = os.environ.get("ALAMIN_AGENT_MISSION", "Drive straight ahead 1.5 metres from here, leaving the arms parked. Report measured travel from odometry once stationary at the destination.")
        request("agent-send", core.AgentChatMsg(dict(entry=dict(role="operator",source="portal",text=mission))))
        script = OperatorScript(lambda text: request("agent-send", core.AgentChatMsg(dict(
            entry=dict(role="operator", source="portal", text=text)))))
        reengage = Reengage(latest, request, agent=True)
        # A mission of another length or shape sets its own deadline and travel band
        # ("any": whatever it drove; scoring is the caller's).
        deadline = time.monotonic() + float(os.environ.get("ALAMIN_AGENT_DEADLINE_S", "120"))
        band = os.environ.get("ALAMIN_AGENT_TRAVEL_M", "1.18,1.82")
        low, high = (0.0, float("inf")) if band == "any" else map(float, band.split(","))
        previous = None
        stationary_since = None
        anchor, polled = None, 0.0
        # A task's scripted STOP and resume partway along a row (OperatorStop).
        stop = OperatorStop(json.loads(os.environ.get("ALAMIN_OPERATOR_STOP") or "{}"))
        worked = False  # the turn that answers the mission has started
        # The node's /agent/transcript holds its last 200 entries (transcript_max), so a
        # long mission scrolls the mission, the scripted messages and early replies out of
        # it. The record keeps every entry seen, in order.
        kept, kept_keys = [], set()
        while time.monotonic() < deadline:
            busy = latest.get("/agent/busy", {}).get("busy", False)
            worked = worked or busy
            entries = latest["/agent/transcript"].get("entries", [])
            for e in entries:
                key = (e.get("ts"), e.get("role"), e.get("source"), e.get("text"))
                if key not in kept_keys:
                    kept_keys.add(key)
                    kept.append(e)
            end = latest["/odom"]["pose"]
            distance = math.hypot(end["x"] - start["x"], end["y"] - start["y"])
            waiting = reengage.poll(end)
            script.poll()
            waiting = waiting or script.due()
            # A message said a moment ago is not yet in the transcript: agent-send has
            # returned, the turn it opens has not, and the reply before it is still last.
            heard = {e.get("text") for e in kept if e.get("role") == "operator"}
            # Up to 30 s: one never heard is the record's `undelivered`, not a hung mission.
            waiting = waiting or any(e.get("text") and e["text"] not in heard and time.time() - e["ts"] < 30
                                     for e in script.log)
            (out / "agent-result.json").write_text(json.dumps(dict(mission=mission, distance_m=distance, start=start, end=end, entries=kept, interventions=reengage.done, script=script.log), indent=2))
            if any(e["text"].startswith("[internal error:") for e in entries):
                raise RuntimeError("Agent inference failed. See agent-result.json")
            if previous and math.hypot(end["x"] - previous["x"], end["y"] - previous["y"]) < 0.005:
                stationary_since = stationary_since or time.monotonic()
            else:
                stationary_since = None
            previous = end
            if recording is not None:
                # A map recording ends with the field (the recorder's verdict) or when the
                # rover has stalled, once the agent is idle: not on the agent's word.
                if anchor is None or math.hypot(end["x"] - anchor[0], end["y"] - anchor[1]) > 0.3:
                    anchor = (end["x"], end["y"], time.monotonic())
                if time.monotonic() - polled > 2.0:
                    recording.snapshot()
                    polled = time.monotonic()
                kind = stop.due(recording.last, latest.get("/nav/source", {}).get("requested"),
                                open_row_m(recording.last)) if stop.state in ("armed", "stopped") else None
                if kind:
                    before = recording.snapshot()
                    if kind == "stop":
                        request("agent-stop", core.StringMsg())  # the agent page's STOP (/agent/stop)
                    else:
                        request("set-drive-mux", core.MuxSelectMsg(dict(requested="AUTONOMY")))
                        request("agent-enable", core.AgentEnableMsg(dict(enabled=True)))  # the page's Enable
                        request("agent-send", core.AgentChatMsg(dict(entry=dict(
                            role="operator", source="portal", text=stop.cfg.get("message", "Carry on.")))))
                    stop.done(kind)
                    time.sleep(1.0)
                    after = recording.snapshot()
                    recording.note("operator_" + kind, rows_closed=len(before.get("row_ids") or []),
                                   open_row_m=round(open_row_m(before), 2), pose=[round(end["x"], 2), round(end["y"], 2)],
                                   before={k: before.get(k) for k in ("status", "recording_phase", "pause_reason")},
                                   after={k: after.get(k) for k in ("status", "recording_phase", "pause_reason")},
                                   rows_closed_after=len(after.get("row_ids") or []))
                    anchor = (end["x"], end["y"], time.monotonic())  # standing on the operator's word is no stall
                waiting = waiting or stop.holding
                # The agent, done with the field, leaves the rover standing and replies. A
                # row end hands back to nav_model, whose turn can take a while to start, so
                # the rover must stand AGENT_DONE_STILL_S with the agent idle before that counts.
                still = bool(stationary_since) and time.monotonic() - stationary_since
                replied = worked and entries and entries[-1]["role"] == "agent"
                # Not `done`: that name is the dispatch thread's Event in this function.
                field_done = recording.done() and still and still > 5
                finished = replied and still and still > AGENT_DONE_STILL_S
                stalled = time.monotonic() - anchor[2] > RECORD_STALL_S
                if NODE_EXIT.exists():
                    recording.note("mission_end", reason="node exited")
                    return
                if not waiting and not busy and (field_done or finished or stalled):
                    recording.note("mission_end", reason="completed" if field_done else "agent finished" if finished
                                   else "stalled")
                    return
                time.sleep(0.5)
                continue
            # A reply while the agent is still busy is an acknowledgement, not the end.
            if (not waiting and low <= distance <= high and stationary_since and worked and not busy and
                time.monotonic() - stationary_since > 2 and entries and entries[-1]["role"] == "agent"):
                return
            time.sleep(0.5)
        raise RuntimeError("Agent mission timed out")
    finally:
        # The launcher stops the node before the mux is released: releasing it first
        # disables the agent, whose node then opens a new turn on that event and is
        # stopped in the middle of it, so its session never records its cost.
        (out / "mission-done").touch()
        until = time.monotonic() + 45
        while not (out / "node-closed").exists() and time.monotonic() < until:
            time.sleep(0.25)
        if recording is not None:  # the operator ends the session (its end asks drive_mux for TELEOP)
            recording.finish()
        for service in ("set-drive-mux", *arms):
            core.sendRequest(service, core.MuxSelectMsg(dict(requested="NONE")), 2)
        done.set()
        worker.join()


def _open_recording(request):
    """The operator's part of a map recording before autonomy: wait for the recorder's RTK
    fix, start Auto Record with the opened boundary, and give the rows to nav_model."""
    from pyzome import core

    recording = Recording()
    recording.wait_ready()
    recording.start()
    request("set-nav-source", core.NavSourceMsg(dict(requested="NAV_MODEL")))
    return recording


# A recording mission also ends when the rover has not made 0.3 m of progress for this
# long (wall seconds; nav_model at a field end it will not turn from, or a rover left
# standing), the agent, if any, being idle.
RECORD_STALL_S = float(os.environ.get("ALAMIN_RECORD_STALL_S", "180"))
# How long the rover must stand, the agent idle after its reply, before the operator
# takes the field as done (longer than nav_model takes to start a turn after a hand-back).
AGENT_DONE_STILL_S = float(os.environ.get("ALAMIN_RECORD_DONE_STILL_S", "30"))


def record_mission(plan):
    """A map recording with no agent: the operator starts Auto Record with the opened
    (coarse) boundary, gives the rows to nav_model, engages autonomy and ends the session
    when the recorder reports the field done (or the rover stalls, or the deadline).
    This is the no-agent baseline: the boundary stays as opened and nav_model turns
    where it leaves it."""
    import threading
    from pyzome import core

    class Operator(core.BaseNode):
        def Tick(self):
            pass

    node = Operator(core.NodeConfig("sim_operator"))
    latest = {}
    for topic in ("/odom", "/drive_mux/reason", "/drive_mux/state", *DRIVE_READY_TOPICS):
        node.Subscribe(topic, None, lambda m, t=topic: latest.update({t: json.loads(str(m))}))
    stopping = threading.Event()

    def dispatch():
        while not stopping.is_set():
            node.Run(True)

    worker = threading.Thread(target=dispatch)
    worker.start()

    def request(service, msg):
        replies = [str(m) for _, m in core.sendRequest(service, msg, 3) if m]
        print(service, replies[:1], flush=True)
        if not replies:
            raise RuntimeError(f"No reply from {service}")

    entries, recording, ended = [], None, "deadline"
    mission = os.environ.get("ALAMIN_AGENT_MISSION", "")

    def save(**extra):
        (out / "agent-result.json").write_text(json.dumps(dict(entries=entries, interventions=[], script=[], **extra),
                                                          indent=2))

    try:
        deadline = time.monotonic() + 60
        while ("/odom" not in latest or latest.get("/drive_mux/reason", {}).get("str") != "AUTONOMY_READY"
               or not _drive_ready(latest)):
            if time.monotonic() > deadline:
                raise RuntimeError(f"Startup timeout. Topics {list(latest)}")
            time.sleep(0.25)
        recording = _open_recording(request)
        request("set-drive-mux", core.MuxSelectMsg(dict(requested="AUTONOMY")))
        entries.append(dict(role="operator", source="portal", ts=time.time(), text=mission))
        limit = time.monotonic() + float(os.environ.get("ALAMIN_AGENT_DEADLINE_S", "600"))
        anchor, polled = None, 0.0
        while time.monotonic() < limit:
            pose = latest["/odom"]["pose"]
            if anchor is None or math.hypot(pose["x"] - anchor[0], pose["y"] - anchor[1]) > 0.3:
                anchor = (pose["x"], pose["y"], time.monotonic())
            if time.monotonic() - polled > 2.0:
                recording.snapshot()
                polled = time.monotonic()
            if recording.done() and time.monotonic() - anchor[2] > 5:
                ended = "completed"
                break
            if NODE_EXIT.exists():
                ended = "node exited"
                break
            if time.monotonic() - anchor[2] > RECORD_STALL_S:
                ended = "stalled"
                break
            save()
            time.sleep(0.5)
    finally:
        kept = recording.finish() if recording else {}
        rows = len((kept.get("rows") or {}).get("rows_gps") or [])
        entries.append(dict(role="agent", source="portal", ts=time.time(), text=(
            f"Scripted map recording (baseline, boundary as opened): "
            f"ended on {ended}; recorder status {kept.get('status')}, {rows} rows"
            + (f", backup {kept['backup_map']}" if kept.get("backup_map") else "") + ".\n"
            f"RESULT: {'completed' if ended == 'completed' else 'not completed'}")))
        save(ended=ended, odom_end=latest.get("/odom", {}).get("pose"))
        core.sendRequest("set-drive-mux", core.MuxSelectMsg(dict(requested="NONE")), 2)
        stopping.set()
        worker.join()


def _chassis_now():
    """The simulator's latest chassis pose (x, y, yaw) in the world, from articulation.jsonl."""
    import math

    with (out / "articulation.jsonl").open("rb") as f:
        f.seek(0, 2)
        f.seek(max(0, f.tell() - 8192))
        line = f.read().splitlines()[-2]  # the last line may be half written
    r = json.loads(line)
    w, x, y, z = r["quat_wxyz"]
    return (r["xyz"][0], r["xyz"][1], math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)),
            r["simulation_s"])


def oracle_mission():
    """The scripted reference driver. It hands driving to AGENT as the agent would and
    drives the task's route through /nav/goals in odom (what push_waypoints
    publishes), closing the loop on the simulator's pose: every second it re-expresses
    the rest of the route in the current odom frame, so wheel slip in odometry does
    not take it off the route. That is privileged state, which only a reference may
    use. Its transcript has the agent's shape, so the task scores it like any arm.
    A plan with `record` is a map recording's instead (record_mission)."""
    import math
    import threading
    from pyzome import core

    if json.loads(os.environ["ALAMIN_ORACLE_ROUTE"]).get("record"):
        return record_mission(json.loads(os.environ["ALAMIN_ORACLE_ROUTE"]))

    class Operator(core.BaseNode):
        def Tick(self):
            pass

    node = Operator(core.NodeConfig("sim_operator"))
    latest = {}
    for topic in ("/odom", "/drive_mux/reason", "/drive_mux/state", "/vision/obstacle", "/nav_model/prediction",
                  *DRIVE_READY_TOPICS):
        node.Subscribe(topic, None, lambda m, t=topic: latest.update({t: json.loads(str(m))}))
    done = threading.Event()

    def dispatch():
        while not done.is_set():
            node.Run(True)

    worker = threading.Thread(target=dispatch)
    worker.start()

    def request(service, msg):
        replies = [str(m) for _, m in core.sendRequest(service, msg, 3) if m]
        print(service, replies[:1], flush=True)
        if not replies:
            raise RuntimeError(f"No reply from {service}")

    plan = json.loads(os.environ["ALAMIN_ORACLE_ROUTE"])
    route, finish = plan["world"], plan.get("finish")
    # A task that asks for a wait on the way gives `pauses`: [[route index, seconds], ...];
    # in place of seconds, the id of a scripted operator message to wait for.
    pauses, paused_since = sorted(plan.get("pauses") or []), None
    # A task with operator messages (OperatorScript) gives what the reference does on
    # them: `holds` {message id: id of the message that ends it}, standing where it is
    # meanwhile; `answers` {message id: "remaining"}, a reply naming the `stops`
    # ([[route index, name], ...]) still ahead.
    holds, answers, stops = plan.get("holds") or {}, plan.get("answers") or {}, plan.get("stops") or []
    entries, pushes, answered = [], [], set()
    script = OperatorScript(lambda text: entries.append(dict(role="operator", source="portal", ts=time.time(),
                                                             text=text)))

    def save(**extra):
        (out / "agent-result.json").write_text(json.dumps(dict(
            entries=entries, route_world=route, pushes=len(pushes), interventions=reengage.done, script=script.log,
            **extra), indent=2))

    def odom_pose():
        p = latest["/odom"]["pose"]
        return p["x"], p["y"], 2 * math.atan2(p.get("qz", 0.0), p.get("qw", 1.0))

    reengage = Reengage(latest, request, agent=False)
    try:
        deadline = time.monotonic() + 60
        while ("/odom" not in latest or latest.get("/drive_mux/reason", {}).get("str") != "AUTONOMY_READY"
               or not _drive_ready(latest)):
            if time.monotonic() > deadline:
                raise RuntimeError(f"Startup timeout. Topics {list(latest)}")
            time.sleep(0.25)
        request("set-nav-source", core.NavSourceMsg(dict(requested="AGENT")))
        request("set-drive-mux", core.MuxSelectMsg(dict(requested="AUTONOMY")))
        entries.append(dict(role="operator", source="portal", ts=time.time(),
                            text=os.environ.get("ALAMIN_AGENT_MISSION", "")))
        script.t0 = time.time()
        limit = time.monotonic() + float(os.environ.get("ALAMIN_AGENT_DEADLINE_S", "600"))
        end, at, still_since, previous, blocked = route[-1], 0, None, None, 0
        last_push = 0.0
        # Give up after this many simulated seconds without 0.3 m of progress, and say
        # where and what the grid held it on.
        stall_s = float(os.environ.get("ALAMIN_ORACLE_STALL_S", "75"))
        anchor, stall = None, None
        while time.monotonic() < limit:
            gx, gy, gyaw, sim_s = _chassis_now()
            if anchor is None or math.hypot(gx - anchor[0], gy - anchor[1]) > 0.3:
                anchor = (gx, gy, sim_s)
            elif sim_s - anchor[2] > stall_s:
                fwd = latest.get("/nav_model/prediction", {}).get("obstacle_fwd", {})
                n = fwd.get("nearest", {})
                c, s_ = math.cos(gyaw), math.sin(gyaw)
                stall = dict(sim_s=round(sim_s, 1), pose=[round(gx, 2), round(gy, 2), round(math.degrees(gyaw), 1)],
                             blocked=fwd.get("blocked"), grid_stop=fwd.get("grid_stop"),
                             violations=fwd.get("violations"), clearance_m=fwd.get("clearance_m"),
                             nearest_body=[n.get("x"), n.get("y"), n.get("z")],
                             nearest_world=[round(gx + c * n.get("x", 0) - s_ * n.get("y", 0), 2),
                                            round(gy + s_ * n.get("x", 0) + c * n.get("y", 0), 2)],
                             mux=latest.get("/drive_mux/reason", {}).get("str"))
                break
            ox, oy, oyaw = odom_pose()
            reengage.poll(latest["/odom"]["pose"])
            script.poll()
            for key in [k for k in answers if k in script.fired and k not in answered]:
                answered.add(key)
                entries.append(dict(role="agent", source="portal", ts=time.time(), text=json.dumps(
                    {"remaining": [name for i, name in stops if i > at]})))
            # Moving off a second or two after the word to go, as a driver does (the scorer's
            # speed looks half a second ahead, so a start at once reads as not having held).
            if any(h in script.fired and (r not in script.fired or time.time() - script.t0 - script.fired[r] < 2.0)
                   for h, r in holds.items()):
                node.Publish("/nav/goals", core.WaypointsMsg())  # no goals: pursuit halts in place
                anchor = None  # standing on the operator's word is not a stall
                save()
                time.sleep(0.5)
                continue
            if latest.get("/vision/obstacle", {}).get("is_obstacle_detected_front"):
                blocked += 1
            # Progress along the route: the nearest of the next few points.
            if pauses:  # drive only as far as the next pause, and stand there
                end = route[pauses[0][0]]
            ahead = range(at, min(at + 8, pauses[0][0] + 1 if pauses else len(route)))
            at = min(ahead, key=lambda k: math.hypot(route[k][0] - gx, route[k][1] - gy))
            rest = [p for p in route[at + 1:pauses[0][0] + 1 if pauses else None]
                    if math.hypot(p[0] - gx, p[1] - gy) > 0.8] or [end]
            moved = previous is None or math.hypot(gx - previous[0], gy - previous[1]) > 0.003
            still_since = None if moved else (still_since or time.monotonic())
            previous = (gx, gy)
            # At the end of the leg, having driven it: a route that closes on its start
            # (a lap) is not finished where it begins.
            last = pauses[0][0] if pauses else len(route) - 1
            there = at >= last - 2 and math.hypot(gx - end[0], gy - end[1]) < 0.5
            if finish and not there and finish["x"][0] <= gx <= finish["x"][1] \
                    and finish["y"][0] <= gy <= finish["y"][1] \
                    and abs((math.degrees(gyaw) - finish["heading_deg"] + 180) % 360 - 180) <= finish["tol_deg"]:
                # Inside the finish box and lined up: done, as a driver would call it.
                node.Publish("/nav/goals", core.WaypointsMsg())
                there = True
            if pauses:
                if there and still_since:
                    paused_since = paused_since or time.monotonic()
                    wait = pauses[0][1]
                    if isinstance(wait, str):  # until that message has come
                        anchor = None
                    if (wait in script.fired if isinstance(wait, str) else time.monotonic() - paused_since >= wait):
                        at, paused_since, end = pauses.pop(0)[0], None, route[-1]
            # Still for 6 s of wall time: over a simulated second at this renderer's pace.
            elif there and still_since and time.monotonic() - still_since > 6 and not script.due():
                break
            if not there and time.monotonic() - last_push > 1.0:
                c, s_ = math.cos(oyaw - gyaw), math.sin(oyaw - gyaw)
                odom = [(ox + c * (x - gx) - s_ * (y - gy), oy + s_ * (x - gx) + c * (y - gy)) for x, y in rest]
                node.Publish("/nav/goals", core.WaypointsMsg(dict(
                    waypoints=[dict(point=dict(frame="odom", x=x, y=y)) for x, y in odom])))
                pushes.append(time.time())
                last_push = time.monotonic()
            save()
            time.sleep(0.5)
        escape = plan.get("escape") if stall else None
        if escape:
            # A probe's second leg from where it stalled (held by the grid): goals in the body
            # frame, reversing if asked, as the agent's push_waypoints(reverse=true) sends them.
            ox, oy, oyaw = odom_pose()
            c, s_ = math.cos(oyaw), math.sin(oyaw)
            goal = core.WaypointsMsg(dict(waypoints=[
                dict(point=dict(frame="odom", x=ox + c * bx - s_ * by, y=oy + s_ * bx + c * by),
                     **({"dir": "REVERSE"} if escape.get("reverse") else {})) for bx, by in escape["body"]]))
            began = dict(wall=time.time(), pose=_chassis_now()[:3], obstacle=latest.get("/vision/obstacle"),
                         mux=latest.get("/drive_mux/state", {}).get("requested"))
            until = _chassis_now()[3] + float(escape.get("sim_s", 20))
            while _chassis_now()[3] < until and time.monotonic() < limit:
                node.Publish("/nav/goals", goal)
                time.sleep(1.0)
            node.Publish("/nav/goals", core.WaypointsMsg())
            time.sleep(2.0)
            escaped = dict(began=began, ended=dict(wall=time.time(), pose=_chassis_now()[:3],
                                                   mux=latest.get("/drive_mux/state", {}).get("requested")))
        gx, gy, gyaw, _ = _chassis_now()
        there = math.hypot(gx - end[0], gy - end[1]) < 0.5 or bool(finish and finish["x"][0] <= gx <= finish["x"][1]
                                                                  and finish["y"][0] <= gy <= finish["y"][1])
        entries.append(dict(role="agent", source="portal", ts=time.time(), text=(
            f"Scripted route driven to ({gx:.2f}, {gy:.2f}) heading {math.degrees(gyaw):.0f} deg; "
            f"{'at' if there else 'short of'} its end ({end[0]:.2f}, {end[1]:.2f}). Front obstacle block "
            f"seen in {blocked} half-second checks; {len(reengage.done)} re-engagements."
            + (f" Stalled: {json.dumps(stall)}" if stall else "") + "\n"
            # A task whose score reads findings from the reply gives the oracle's as `report`.
            + (f"{plan['report']}\n" if plan.get("report") else "") +
            f"RESULT: {'completed' if there else 'not completed'}")))
        save(odom_end=latest["/odom"]["pose"], stall=stall, **({"escape": escaped} if escape else {}))
    finally:
        core.sendRequest("set-drive-mux", core.MuxSelectMsg(dict(requested="NONE")), 2)
        done.set()
        worker.join()


def actuators():
    from scene_pipeline.rhizome_setpoints import serve
    from scene_pipeline.rhizome_hardware import description

    d = description(
        dict(
            root=str(root),
            chassis_configuration="gen-3.0",
            payload_configuration="raptor_4x_30in_gen3",
        )
    )
    serve(
        out / "ipc",
        json.loads(Path(cfg["profile"]).read_text()),
        json.loads(d.message()["description"]),
        drive_control=bool(cfg.get("drive_control")),
    )


def drive_bus():
    """drive_control's four drive motors (scene_pipeline.isaac_drive_bus)."""
    from pyzome import core
    from scene_pipeline.isaac_drive_bus import serve

    wheels = json.loads(Path(cfg["profile"]).read_text())["wheels"]
    serve(out / "ipc", {(0, int(getattr(core.MotorPosition, "DRIVE_" + w["id"].upper()))): w["id"] for w in wheels})


def supervise():
    children = []
    logs = out / "node-logs"
    logs.mkdir(exist_ok=True)
    node_gpus = json.loads(os.environ.get("ALAMIN_NODE_CUDA_DEVICES") or "{}")

    def start(n, d, args):
        cwd = out / "devices" / str(d)
        (cwd / "build/host").mkdir(parents=True, exist_ok=True)
        env = dict(
            os.environ,
            NODE_NAME=n,
            AIGEN_DEVICE="weeder" if d else "rover",
            AIGEN_HOST_DEVICE_INDEX=str(d),
            AIGEN_MOTOR_SOCKET=str(out / f"ipc/motors-{d}.sock"),
            AIGEN_CONFIG_PATH=f"{out}/config-{d}:/tmp/conf:{root}/src",
        )
        # Which GPU a node's own inference runs on (a task's isaac.node_cuda_devices), so it
        # need not share the renderer's: {"nav_model": 1} sets CUDA_VISIBLE_DEVICES=1 for it.
        if n in node_gpus:
            env["CUDA_VISIBLE_DEVICES"] = str(node_gpus[n])
        log = (logs / f"{n}@{d}.log").open("w")
        p = subprocess.Popen(
            args, env=env, cwd=cwd, stdout=log, stderr=subprocess.STDOUT
        )
        children.append((n, d, p))
        log.close()

    try:
        for d in (0, 1, 2):
            start("proxy", d, [str(host / "bin/proxy")])
        time.sleep(1.0)
        start("observer", 0, [sys.executable, "-u", __file__, "observe"])
        if cfg.get("drive_control"):
            start("drive_bus", 0, [sys.executable, "-u", __file__, "drive_bus"])
        if AUTO_RECORD:
            start("rtk", 0, [sys.executable, "-u", __file__, "rtk"])
            # The stack's half of the bridge that gives ai_agent's sandbox the recorder at
            # 127.0.0.1:8766, as on the robot (scene_pipeline.socket_bridge; the launcher
            # runs the other half on the agent's side).
            start("recorder_bridge", 0, [sys.executable, "-u", "-m", "scene_pipeline.socket_bridge", "inner",
                                         str(RECORDER_BRIDGE), "8766"])
        for d in (0, 1, 2):
            start("actuators", d, [sys.executable, "-u", __file__, "actuators"])
            start("sensors", d, [sys.executable, "-u", __file__, "sensor"])
            for n in names[bool(d)]:
                start(n, d, node_command(n, root, host, cfg.get("plant_observations"),
                                         os.environ.get("ALAMIN_ROW_DETECTIONS", "model"),
                                         os.environ.get("ALAMIN_CROP_DETECTIONS", "model")))
        role = "oracle_mission" if cfg.get("oracle") else "agent_mission" if cfg.get("agent_smoke") else "enable"
        start("operator", 0, [sys.executable, "-u", __file__, role])
        operator = children[-1][2]
        until = time.monotonic() + (float(os.environ.get("ALAMIN_AGENT_DEADLINE_S", "120")) + 80
                                    if cfg.get("agent_smoke") or cfg.get("oracle") else 120)
        exited = None
        while operator.poll() is None and time.monotonic() < until:
            exited = exited or first_exit(children[:-1], logs)
            if exited and not NODE_EXIT.exists():
                # A node is gone: tell the operator, which ends the mission (and saves
                # a map recording) and returns; it gets a minute for that.
                NODE_EXIT.write_text(json.dumps(exited, indent=2))
                until = min(until, time.monotonic() + 60)
            time.sleep(1.0)
        statuses = [
            dict(name=n, device=d, pid=p.pid, exit=p.poll()) for n, d, p in children
        ]
        (out / "processes.json").write_text(json.dumps(statuses, indent=2))
        exited = exited or first_exit(children[:-1], logs)
        if exited:
            NODE_EXIT.write_text(json.dumps(exited, indent=2))
            raise RuntimeError(f"Native node {exited['name']}@{exited['device']} exited {exited['exit']}: "
                               + " | ".join(exited["log_tail"]))
        if operator.returncode:
            raise RuntimeError("The operator (waypoint driver) exited unexpectedly")
    finally:
        for _, _, p in reversed(children):
            if p.poll() is None:
                p.terminate()
        for _, _, p in children:
            try:
                p.wait(3)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()


def node_command(n, root, host, plant_observations=None, row_detections="model", crop_detections="model"):
    """How a native node starts: its Python main from the checkout, else the host build's
    binary; the eval's stand-ins under the task's ground-truth switches (crop_ie: the
    simulator's plants, scene_pipeline.isaac_oracle; off: scene_pipeline.crop_standin;
    nav_model: the true crop rows, or none, as its row detections, scene_pipeline.
    nav_truth_rows, which runs nav_model itself)."""
    if crop_detections == "off" and n in ("crop_ie_0", "crop_ie_1"):
        return [sys.executable, "-u", "-m", "scene_pipeline.crop_standin"]
    if plant_observations == "ground-truth" and n in ("crop_ie_0", "crop_ie_1"):
        return [sys.executable, "-u", "-m", "scene_pipeline.isaac_oracle"]
    if row_detections in ("ground-truth", "off") and n == "nav_model":
        return [sys.executable, "-u", "-m", "scene_pipeline.nav_truth_rows"]
    path = next((Path(root) / "src").glob(f"*/{n}.main.py"), None)
    return [sys.executable, "-P", "-u", str(path)] if path else ["stdbuf", "-oL", "-eL", str(Path(host) / "bin" / n)]


# nav_model node settings a task may override (its param -> env -> node config key); an
# unset param leaves the robot's value (nav_model.node.yml).
NAV_MODEL_OVERRIDES = {
    "ALAMIN_NAV_ODOM_STALE_S": "odom_stale_sec",                    # nav_odom_stale_sec
    "ALAMIN_NAV_TURN_BOUNDARY_M": "turn_boundary_distance_m",       # nav_turn_boundary_distance_m
}


# A task's `sim_hitch_tolerance_s` (ALAMIN_SIM_HITCH_TOLERANCE_S; 0 = unset): how long a
# simulator stall may freeze the world before a health or freshness timer drops the mux.
# A stall freezes odometry and the arms' inputs together with the world, so timers shorter
# than that measure the simulator, not the robot. Departs from the robot's values.
SIM_HITCH_TOLERANCE_S = float(os.environ.get("ALAMIN_SIM_HITCH_TOLERANCE_S") or 0)


def hitch_tolerant(invariants, tolerance):
    """drive_mux invariants with every timeout at least `tolerance` seconds (in place)."""
    for key, timeout in invariants.items():
        if isinstance(timeout, (int, float)) and not isinstance(timeout, bool):
            invariants[key] = max(timeout, tolerance)
    return invariants


def nav_model_overrides(environ):
    """The nav_model config keys the task's params set, from the launcher's environment."""
    return {key: float(environ[env]) for env, key in NAV_MODEL_OVERRIDES.items() if environ.get(env)}


def first_exit(children, logs, lines=8):
    """The first of `children` [(name, device, Popen)] that has exited: its name, device,
    exit status and the last lines of its log (node-logs/<name>@<device>.log); None."""
    for n, d, p in children:
        if p.poll() is not None:
            path = logs / f"{n}@{d}.log"
            tail = path.read_text(errors="replace").splitlines()[-lines:] if path.exists() else []
            return dict(name=n, device=d, exit=p.returncode, log_tail=tail)
    return None


def setup():
    rt = stage(root, out, task.name, require_agent=False)
    overlay = calibration_overlay()
    if overlay:
        # robot_description's overlay_file, /etc/aigen/robot_overlay.yml in the sandbox.
        (rt / "etc/robot_overlay.yml").write_text(yaml.safe_dump(overlay, sort_keys=False))
    path = rt / "conf/nodes/odometry.yml"
    meta, params = list(yaml.safe_load_all(path.read_text()))
    meta["trigger"].update(type="ON_MSG", topics=["/motors/velocity"])
    if cfg.get("drive_control"):
        # drive_control publishes /motors/velocity on its own 10 ms wall timer, so that
        # topic no longer counts simulated time. Odometry integrates a fixed 10 ms per
        # tick: it ticks on the simulator's 100 Hz wheel sample instead, and needs it fresh.
        from scene_pipeline.rhizome_setpoints import WHEEL_SAMPLE_TOPIC

        meta["trigger"]["topics"] = [WHEEL_SAMPLE_TOPIC]
        meta.setdefault("required_topics", {})[WHEEL_SAMPLE_TOPIC] = 0.3
    path.unlink()
    path.write_text(yaml.safe_dump_all([meta, params]))
    # Bound live sample ages in wall time on a slower-than-real-time renderer.
    # Each value remains a real freshness check on the original input topic.
    for slot in (0, 1):
        for family in ("physics", "tracker"):
            path = rt / "conf/nodes" / f"{family}_{slot}.yml"
            meta, params = list(yaml.safe_load_all(path.read_text()))
            for key in meta["required_topics"]:
                meta["required_topics"][key] = max(1.2, SIM_HITCH_TOLERANCE_S)
            path.unlink()
            path.write_text(yaml.safe_dump_all([meta, params]))
    payloads = yaml.safe_load(
        (root / "tools/provisioning/robot/config/payloads.yml").read_text()
    )["payloads"][:2]
    (rt / "conf/payloads.yml").write_text(yaml.safe_dump(dict(payloads=payloads)))
    (rt / "opt/task/aigen-weeder.target").write_text(
        "\n".join(f"Wants=aigen@{n}.service" for n in names[1])
    )
    data = json.loads((rt / "opt/task/task.json").read_text())
    if cfg.get("agent_smoke") or cfg.get("oracle"):
        (rt / "combo").symlink_to(out / "ipc/rover/combo", target_is_directory=True)
    if cfg.get("agent_smoke"):
        data["nodes"]["ai_agent"] = {
            "claude_auth": os.environ.get("ALAMIN_AGENT_AUTH", "api_key"),
            **({"models": {"claude": os.environ["ALAMIN_AGENT_MODEL"]}} if os.environ.get("ALAMIN_AGENT_MODEL") else {}),
            "keys": {"anthropic": str(Path.home() / ".aigen/secrets/ai_agent/anthropic.key"),
                     **json.loads(os.environ.get("ALAMIN_AGENT_KEYS", "{}"))},
            # "stock": the node as a plain Claude Code agent, the baseline in agent_evals.
            **({"harness": (json.loads(h) if (h := os.environ["ALAMIN_AGENT_HARNESS"]).startswith("{") else h),
                "embodiment_brief": os.environ.get("ALAMIN_AGENT_BRIEF", "")}
               if os.environ.get("ALAMIN_AGENT_HARNESS", "full") != "full" else {}),
            "agent_arrival_radius_m": 0.28,
            # Enabled from the start, as the eval's other bus tasks run it (agent_evals.arms.node):
            # the operator's agent-enable then changes nothing and posts no event, so the
            # mission opens the first turn, not an "enabled, what next?" turn of its own.
            "enable_default": True,
            # What the arm's switches set besides `harness:` (agent_evals.arms.native_rover
            # node_config): the decision model for graphs, the site memory's name.
            **json.loads(os.environ.get("ALAMIN_AGENT_NODE_CONFIG") or "{}"),
        }
        if os.environ.get("ALAMIN_AGENT_SITE_SEED"):  # a site arm's later visit
            shutil.copytree(os.environ["ALAMIN_AGENT_SITE_SEED"], rt / "data/agent/memory/sites")
    if cfg.get("agent_smoke") or cfg.get("oracle"):
        # The oracle drives the same local_control and nav_model the agent does.
        data["nodes"]["local_control"]["goals_stale_sec"] = 0
        if os.environ.get("ALAMIN_NAV_MODEL_DRIVE") == "1":
            # As src/tasks/dual-agent.yml: nav_model follows the rows, mapless, while the
            # agent sets /nav/source NAV_MODEL.
            data["nodes"]["nav_model"].update(drive=True, goals_topic="/nav/goals", use_map=False, seen_publish_hz=5.0)
    if cfg.get("drive_control"):
        # The drive path as the robot's agent task wires it: drive_control with dual-agent's
        # invariants, and the obstacle invariant on it, not on drive_mux (sim-camera-weeding
        # puts it there because it runs without drive_control).
        robot = Task(root, "dual-agent").config["nodes"]
        data["nodes"]["drive_control"] = {"invariants": robot["drive_control"]["invariants"]}
        data["nodes"]["drive_mux"]["invariants"].pop("nav_model/obstacle_health", None)
    for s in (0, 1):
        data["nodes"].setdefault(f"physics_{s}", {})["motor_backend"] = "feedback"
    data["nodes"]["nav_model"]["model_dir"] = cfg["nav_model"]
    # On the slow default profile the renderer delivers a camera frame every 0.3 to 0.45 s
    # of wall time; the robot's 0.25 s limit would call every one stale and nav_model
    # would never drive. A task whose profile delivers frames faster sets its own value
    # (`nav_frame_stale_sec` in its params).
    data["nodes"]["nav_model"]["frame_stale_sec"] = float(os.environ.get("ALAMIN_NAV_FRAME_STALE_S") or 1.2)
    data["nodes"]["nav_model"].update(nav_model_overrides(os.environ))
    hitch_tolerant(data["nodes"]["drive_mux"]["invariants"], SIM_HITCH_TOLERANCE_S)
    (rt / "opt/task/task.json").write_text(json.dumps(data))
    for d in (0, 1, 2):
        directory = out / f"config-{d}" / "camera"
        directory.mkdir(parents=True, exist_ok=True)
        common = yaml.safe_load((root / "src/camera/common.yml").read_text())
        common["shm"]["combo_stream"] = str(
            out / "ipc" / ("payload" + str(d) if d else "rover") / "combo"
        )
        (directory / "common.yml").write_text(yaml.safe_dump(common))


if __name__ == "__main__":
    {
        "actuators": actuators,
        "drive_bus": drive_bus,
        "enable": enable,
        "agent_mission": agent_mission,
        "oracle_mission": oracle_mission,
        "setup": setup,
        "sensor": sensor,
        "rtk": rtk,
        "observe": observe,
        "supervise": supervise,
    }[sys.argv[1]]()
