"""Native node roles for the dump truck on the Rhizome stack in Isaac Sim.

The roles of scripts/forest_isaac_nodes.py with the truck's machine module
(scene_pipeline.truck_machine, launch.json `machine`): setup, supervise, sensor,
actuators, drive_bus and observe are that script's, unchanged. The Rhizome nodes are the
same host build (robot_description, poser, nav_model, navigation, drive_mux,
drive_control) less local_control, whose pure pursuit turns on a point the truck cannot.

    executive   the truck's driver in local_control's place, and its tool controller

The driver follows /nav/goals (the agent's push_waypoints, or this controller's own legs
for the scripted reference and probes) from /odom and publishes the speed and yaw rate
local_control would, as drive_mux's AUTONOMY source. It reads nothing about the world:
the obstacle stop is drive_control's, from nav_model's /vision/obstacle, and this
controller only reports it. The machine's own controls (the loader's radio, the hoist)
are passed to the truck (ipc/truck.sock).
"""

import json
import math
import os
import socket
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import forest_isaac_nodes as F  # noqa: E402  (reads the run's launch.json)

out, cfg, fm = F.out, F.cfg, F.fm
D = fm.DRIVER


def _wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


class Executive:
    PERIOD_S = 0.02

    def __init__(self):
        from pyzome import core

        self.core = core
        self.wheelbase = F._profile()["wheelbase_m"]
        self.lock = threading.RLock()
        self.latest, self.stamp = {}, {}
        self.goals, self.at = [], 0  # [(x, y, reverse)] in odom, and the one being driven to
        self.status = "idle"         # idle | driving | arrived | waypoint behind this gear
        self.own = None              # the goals this controller last published itself
        self.command = (0.0, 0.0)

        class Node(core.BaseNode):
            def Tick(self):
                pass

        self.node = Node(core.NodeConfig("truck_executive"))
        for topic in ("/drive_mux/state", "/drive_mux/reason", "/vision/obstacle", "/drive/suppressed",
                      "nav_model/obstacle_health", "nav_model/health", "/nav_model/prediction"):
            self.node.Subscribe(topic, None, lambda m, t=topic: self._on(t, m))
        self.node.Subscribe("/odom", None, self._on_odom)
        self.node.Subscribe("/nav/goals", None, self._on_goals)
        self.outbox = []
        self.stopping = threading.Event()
        self.bus = threading.Thread(target=self._bus, daemon=True)
        self.bus.start()

    # -- bus
    def _on(self, topic, m):
        data = json.loads(str(m))
        with self.lock:
            self.latest[topic], self.stamp[topic] = data, time.monotonic()

    def _on_odom(self, m):
        p = m.pose
        yaw = math.atan2(2 * (p.qw * p.qz + p.qx * p.qy), 1 - 2 * (p.qy ** 2 + p.qz ** 2))
        with self.lock:
            self.latest["/odom"], self.stamp["/odom"] = (float(p.x), float(p.y), yaw), time.monotonic()

    def _on_goals(self, m):
        """New goals replace the ones out, as local_control takes them. Points are odom
        unless a waypoint says the robot frame (the node's body-frame pushes)."""
        pose = self.latest.get("/odom")
        goals = []
        for w in json.loads(str(m)).get("waypoints") or []:
            point = w.get("point") or {}
            x, y = float(point.get("x", 0.0)), float(point.get("y", 0.0))
            if str(point.get("frame", "odom")).upper() == "ROBOT" and pose:
                c, s = math.cos(pose[2]), math.sin(pose[2])
                x, y = pose[0] + c * x - s * y, pose[1] + s * x + c * y
            goals.append((x, y, str(w.get("dir", "FORWARD")).upper() == "REVERSE"))
        with self.lock:
            self.goals, self.at = goals, 0
            self.status = "driving" if goals else "idle"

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

    def _tick(self):
        """Fifty times a second: the driver's command, as local_control publishes its own."""
        v = w = 0.0
        with self.lock:
            outbox, self.outbox = self.outbox, []
            pose = self.latest.get("/odom") if self._age("/odom") < 0.5 else None
            if pose and self.status == "driving":
                v, w = self._pursue(pose)
        for topic, msg in outbox:
            self.node.Publish(topic, msg)
        self.command = (v, w)
        self.node.Publish(cfg["autonomy_drive_topic"], self.core.DriveCtrlMsg(dict(lin=v, ang=w)))

    def _pursue(self, pose):
        """Steer at the current goal with the truck's own steering law (the proportional
        law of the truck's point-to-point driver, scripts/haul_mission.py `drive`)."""
        x, y, yaw = pose
        while self.at < len(self.goals):
            gx, gy, reverse = self.goals[self.at]
            dist = math.hypot(gx - x, gy - y)
            last = self.at == len(self.goals) - 1
            if dist >= (D["arrival_m"] if last else D["lookahead_m"] / 2):
                break
            self.at += 1
        else:
            self.status = "arrived"
            return 0.0, 0.0
        sgn = -1.0 if reverse else 1.0
        aim = _wrap(math.atan2(gy - y, gx - x) - yaw - (math.pi if reverse else 0.0))
        if abs(aim) > math.radians(82):
            self.status = "waypoint behind this gear"
            return 0.0, 0.0
        remaining = dist + sum(math.dist(a[:2], b[:2]) for a, b in zip(self.goals[self.at:], self.goals[self.at + 1:]))
        top = D["reverse_mps"] if reverse else D["forward_mps"]
        speed = sgn * min(top, max(D["min_mps"], top * remaining / D["slow_within_m"]))
        steer = max(-D["max_steer_rad"], min(D["max_steer_rad"], sgn * D["steer_gain"] * aim))
        return speed, speed * math.tan(steer) / self.wheelbase

    # -- the stack, as the operator at the portal
    def request(self, service, msg):
        replies = [str(m) for _, m in self.core.sendRequest(service, msg, 3) if m]
        print(service, replies[:1], flush=True)
        if not replies:
            raise RuntimeError(f"No reply from {service}")

    def engage(self, timeout_s=180.0):
        """As the operator at the portal: wait for the stack, hand driving to the agent,
        select AUTONOMY. drive_mux says AUTONOMY_READY once, which may be before this
        process is listening (nothing on this machine delays it as local_control's health
        does on the others), so after a while the request is made anyway and its effect
        checked on /drive_mux/state."""
        began = time.monotonic()
        while True:
            up = "/odom" in self.latest and "nav_model/obstacle_health" in self.latest
            ready = self.latest.get("/drive_mux/reason", {}).get("str") == "AUTONOMY_READY"
            if up and (ready or time.monotonic() - began > 25.0):
                break
            if time.monotonic() - began > timeout_s:
                raise RuntimeError(f"Startup timeout. Topics {sorted(self.latest)}")
            time.sleep(0.25)
        self.request("set-nav-source", self.core.NavSourceMsg(dict(requested="AGENT")))
        deadline = time.monotonic() + 30.0
        while self.latest.get("/drive_mux/state", {}).get("requested") != "AUTONOMY":
            if time.monotonic() > deadline:
                raise RuntimeError(f"drive_mux did not take AUTONOMY: {self.latest.get('/drive_mux/state')} "
                                   f"{self.latest.get('/drive_mux/reason')}")
            self.request("set-drive-mux", self.core.MuxSelectMsg(dict(requested="AUTONOMY")))
            time.sleep(1.0)

    # -- the truck's own controls
    def truck(self, op, timeout_s=900.0, **args):
        with socket.socket(socket.AF_UNIX) as s:
            s.settimeout(timeout_s)
            s.connect(str(out / "ipc/truck.sock"))
            with s.makefile("rwb") as wire:
                wire.write(json.dumps(dict(op=op, args=args)).encode() + b"\n")
                wire.flush()
                line = wire.readline()
        if not line:
            raise ConnectionError("the truck closed the connection")
        return json.loads(line)

    def push(self, points, reverse=False):
        """Goals on /nav/goals, as the agent's node pushes them."""
        msg = self.core.WaypointsMsg(dict(waypoints=[
            dict(point=dict(frame="odom", x=float(x), y=float(y)), **({"dir": "REVERSE"} if reverse else {}))
            for x, y in points]))
        with self.lock:
            self.outbox.append(("/nav/goals", msg))

    def state(self, **extra):
        with self.lock:
            pose = self.latest.get("/odom")
            obstacle = self.latest.get("/vision/obstacle", {})
            suppressed = self.latest.get("/drive/suppressed", {}).get("reason")
            prediction = self.latest.get("/nav_model/prediction", {})
            status, at, goals = self.status, self.at, len(self.goals)
        s = dict(self.truck("state"), driver=status, goals_left=max(0, goals - at),
                 blocked=bool(obstacle.get("is_obstacle_detected_front")),
                 reverse_blocked=bool(obstacle.get("is_obstacle_detected_rear")),
                 drive_held=suppressed if suppressed not in (None, "NONE") else None,
                 grid_fresh=bool(self._age("nav_model/obstacle_health") < 1.0))
        for key, name in (("obstacle_fwd", "forward_clearance_m"), ("obstacle_rev", "reverse_clearance_m")):
            value = (prediction.get(key) or {}).get("clearance_m")
            if isinstance(value, (int, float)) and math.isfinite(value):
                s[name] = round(float(value), 2)
        if pose:
            s.update(odom_xy_m=[round(pose[0], 2), round(pose[1], 2)], heading_deg=round(math.degrees(pose[2]), 1))
        return {**s, **extra}

    def drive(self, points, reverse=False, timeout_s=180.0, held_s=8.0):
        """One pushed chain, waited for (the scripted reference and probes): how it ended."""
        self.push(points, reverse)
        time.sleep(0.3)
        deadline, held_since = time.monotonic() + timeout_s, None
        while time.monotonic() < deadline:
            with self.lock:
                status = self.status
                suppressed = self.latest.get("/drive/suppressed", {}).get("reason")
                commanding = abs(self.command[0]) > 0.01
            if status != "driving":
                return status
            # drive_control holds a blocked direction and lets go by itself; a hold that
            # lasts ends this leg, and says whose it was.
            holding = commanding and suppressed not in (None, "NONE")
            held_since = (held_since or time.monotonic()) if holding else None
            if held_since and time.monotonic() - held_since > held_s:
                self.push([])
                return f"held by the stack: {suppressed}"
            time.sleep(0.1)
        self.push([])
        return "leg time limit"

    def call(self, op, args):
        if op == "state":
            return self.state()
        if op in ("request_load", "set_hoist", "finish"):
            self.push([])  # the machine works standing still
            time.sleep(0.2)
            answer = self.truck(op, **args)
            return answer if op == "finish" or "error" in answer else self.state(result=answer["result"])
        if op == "drive":
            why = self.drive([tuple(p) for p in args["points"]], bool(args.get("reverse")),
                             float(args.get("timeout_s", 180.0)))
            return self.state(reason=why)
        if op == "stop":
            self.push([])
            return self.state(reason="stopped")
        raise ValueError(f"unknown operation {op!r}")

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
                threading.Thread(target=self.answer, args=(conn,), daemon=True).start()

    def answer(self, conn):
        with conn, conn.makefile("rwb") as wire:
            try:
                req = json.loads(wire.readline())
                answer = self.call(req["op"], req.get("args") or {})
            except Exception as e:
                import traceback

                traceback.print_exc()
                answer = {"error": f"{type(e).__name__}: {e}"}
            wire.write(json.dumps(answer, default=float).encode() + b"\n")
            wire.flush()


def executive():
    ex = Executive()
    try:
        ex.engage()
        ex.serve()
    finally:
        try:
            ex.core.sendRequest("set-drive-mux", ex.core.MuxSelectMsg(dict(requested="NONE")), 2)
        except Exception:
            pass
        ex.stopping.set()


if __name__ == "__main__":
    {"setup": F.setup, "supervise": F.supervise, "sensor": F.sensor, "actuators": F.actuators,
     "drive_bus": F.drive_bus, "observe": F.observe, "executive": executive}[sys.argv[1]]()
