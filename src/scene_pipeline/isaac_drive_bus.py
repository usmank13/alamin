"""The drive motors, as rhizome's drive_control finds them on its CAN bus, for the Isaac rover stack.

On the robot drive_control talks to four ODrives: it configures each one's velocity
loop, sends it a velocity reference and a feed-forward torque every 10 ms, and reads
back its speed, angle and torque. A host build of drive_control reaches its motors
through `AIGEN_MOTOR_SOCKET` instead (rhizome src/base_control/external_motors.cpp);
this serves that socket and stands for the ODrives and nothing above them:

    drive_control  --requests-->  DriveBus  --"wheels" packets-->  IsaacSetpoints
                   <--feedback--            <--wheel samples-----  (the PI loop, every physics step)

The velocity loop itself runs in the simulator (`scene_pipeline.wheel_drive`), where
the ODrive's runs on the motor: here a reference is only passed on. The gains
drive_control configures are converted to the wheel and passed on too.

It runs as its own process so that a request is answered at once, whatever the
simulator's loop is doing. A sample is the simulator's latest; while the simulator
stalls (a slow render) the motors report where they were, as a stopped world would.
"""

import json
import math
import signal
import socket
import time

from .external_motors import MotorSocketServer
from .wheel_drive import from_rhizome


def _finite(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("Expected a finite number")
    return float(value)


class DriveBus:
    """`MotorSocketServer` adapter. `wheels` maps (CAN interface, motor id) to the wheel's
    name in the simulator's samples; `send(name, value)` reaches the simulator."""

    def __init__(self, wheels, send, refresh=None, torque_scale=1.0):
        # `torque_scale`: wheel N m of this machine per N m drive_control speaks of. 1 for the
        # Gen 3. A machine with other drives behind the same protocol (the forest carrier)
        # gets drive_control's loop in proportion: gains, limits, feed-forward and the
        # torque reported back are all scaled alike.
        self.torque_scale = float(torque_scale)
        self.motors = dict(wheels)
        self.send = send
        self.refresh = refresh  # brings `sample` up to date before it is read
        self.sample = None
        self.enabled = {key: False for key in self.motors}
        self.params = {key: None for key in self.motors}
        self.refs = {key: (0.0, 0.0) for key in self.motors}
        self.last = max(self.motors)  # drive_control commands its motors in id order, every tick

    def emit(self):
        self.send("wheels", {wheel: list(self.refs[key]) for key, wheel in self.motors.items()})

    def stop(self, keys):
        """A connection dropped or misbehaved: its motors coast to their watchdog."""
        for key in keys:
            self.enabled[key], self.refs[key] = False, (0.0, 0.0)
        self.emit()

    def feedback(self, key):
        if self.refresh:
            self.refresh()
        if self.sample is None:
            raise ValueError("No wheel sample from the simulator yet")
        wheel = self.motors[key]
        return dict(error_vec=0, temperature=25.0, load_position=0.0,
                    position=_finite(self.sample["wheel_angles"][wheel]),
                    velocity=_finite(self.sample["wheels"][wheel]),
                    torque=_finite(self.sample["wheel_torques"][wheel]) / self.torque_scale)

    def handle(self, request):
        if type(request.get("version")) is not int or request["version"] != 1:
            raise ValueError("Unsupported external motor protocol version")
        key = (request["interface"], request["motor_id"])
        if key not in self.motors:
            raise ValueError(f"Unmapped motor {key}")
        if request["controller"] != "ODRIVE":
            raise ValueError("The simulated drive motors are ODrives")
        op, value = request["op"], request.get("value")
        if op == "ping":
            if self.refresh:
                self.refresh()
            return self.sample is not None
        if op == "get_feedback":
            return self.feedback(key)
        if op == "get_errors":
            return 0
        if op == "reset":
            self.enabled[key], self.params[key], self.refs[key] = False, None, (0.0, 0.0)
            self.send("unwind", True)
            self.emit()
        elif op == "clear":
            pass  # no errors are modelled
        elif op == "enable":
            self.enabled[key] = True
        elif op == "configure":
            if not isinstance(value, dict) or value.get("mode") != "VELOCITY":
                raise ValueError("The simulated drive motors run the ODrive velocity loop only")
            gains = {k: _finite(value[k]) for k in ("kp", "ki", "max_integrator", "max_torque")}
            if min(gains.values()) < 0:
                raise ValueError("Motor gains and limits must be nonnegative")
            self.params[key] = gains
            # One loop setting for the four wheels: drive_control configures them alike.
            loop = from_rhizome(request["motor_config"], nominal_integrator_limit=gains["max_integrator"],
                                gains=gains, max_torque=gains["max_torque"])
            self.send("wheel_loop", {k: loop[k] * self.torque_scale
                                     for k in ("kp", "ki", "max_integrator", "max_torque")})
        elif op == "command":
            if not isinstance(value, dict):
                raise ValueError("A command needs a motor reference")
            ref = (_finite(value["velocity_ref"]), _finite(value["torque_ref"]) * self.torque_scale)
            # An ODrive that is idle or not yet configured takes no input.
            live = self.enabled[key] and self.params[key] is not None and value.get("mode") == "VELOCITY"
            self.refs[key] = ref if live else (0.0, 0.0)
            if key == self.last:
                self.emit()  # one packet per drive_control tick, the four references together
            return self.feedback(key)
        elif op == "unwind":
            self.send("unwind", True)
        else:
            # Encoder zeroing and calibration, provisioning: nothing drive_control does while driving.
            raise ValueError(f"Unsupported drive motor operation: {op}")
        return None


def serve(directory, wheels, expand=None, torque_scale=1.0, drop_when_full=False):
    """Serve `directory`/motors-0.sock until terminated. Wheel samples arrive on
    feedback-bus.sock; packets for the simulator go to setpoints.sock. `expand` turns the
    motors' references into the simulated wheels' when one motor stands for more than
    one wheel (a track: scene_pipeline.forest_machine.track_references); `torque_scale`:
    see DriveBus. `drop_when_full`: a simulator that is not reading its socket (it is busy
    with something else than stepping) loses packets instead of holding a motor's answer up
    until drive_control gives the motor up."""
    samples = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    samples.setblocking(False)
    endpoint = directory / "feedback-bus.sock"
    samples.bind(str(endpoint))
    out = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    out.setblocking(not drop_when_full)

    def send(name, value):
        if expand is not None and name == "wheels":
            value = expand(value)
        packet = dict(name=name, time=time.monotonic(), value=value)
        try:
            out.sendto(json.dumps(packet).encode(), str(directory / "setpoints.sock"))
        except OSError:
            pass  # the simulator has gone; drive_control's requests are still answered

    def terminate(signum, frame):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, terminate)
    def refresh():
        packet = None
        while True:
            try:
                packet = samples.recv(8192)
            except BlockingIOError:
                break
        if packet is not None:
            bus.sample = json.loads(packet)

    bus = DriveBus(wheels, send, refresh, torque_scale)
    try:
        with MotorSocketServer(directory / "motors-0.sock", bus) as server:
            print("drive bus serving", server.path, sorted(bus.motors.items()), flush=True)
            while True:
                server.poll(0.1)
    finally:
        samples.close()
        out.close()
        endpoint.unlink(missing_ok=True)
