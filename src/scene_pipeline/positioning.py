"""A machine's positioning, as a task setting (`positioning` in a task's params).

    odometry    the stack's own odometry node: wheel speeds and the IMU, no fix. What the
                rover tasks run.
    simulated   the machine has a positioning system the eval does not model part by part
                (GNSS antennas, a base station, the fusion): the pose the stack and the
                agent get on /odom and /frames/odom is the simulator's chassis pose with
                a noise model on it, and the odometry node is not run.

Only the machine's own pose comes from the simulator here, never anything about the
world around it. Scoring reads the simulator's pose directly and is not touched.

The noise is slow, not white: a first-order Gauss-Markov process per axis and one on
heading (stationary sigma, correlation time), which is how a carrier-phase fix errs
(multipath, residual atmosphere and the heading baseline wander over tens of seconds;
sample-to-sample jitter is millimetres). The defaults are an RTK-grade fix: 2 cm per
horizontal axis and 0.3 degrees of heading at one sigma, correlated over 30 s. A
receiver's sheet gives about 1 cm + 1 ppm horizontally in the open and a dual-antenna
heading of about 0.2 to 0.3 degrees on a 1 m baseline; 2 cm allows for a machine
working beside trees. A task sets its own under `positioning_noise`.

Nothing here imports the bus or a simulator: `Simulated.odometry` turns the simulator's
chassis sample into the fields of an OdometryMsg, and a launcher's node role publishes it.
"""

from __future__ import annotations

import math
import random

MODES = ("simulated", "odometry")
DEFAULT_NOISE = dict(horizontal_sigma_m=0.02, heading_sigma_deg=0.3, correlation_s=30.0)


def settings(mode: str, noise: dict | None = None, seed: int = 0) -> dict:
    """The setting as a launcher carries it: {"mode", "noise", "seed"}, checked."""
    if mode not in MODES:
        raise ValueError(f"positioning: {mode!r} is not one of {MODES}")
    unknown = set(noise or {}) - set(DEFAULT_NOISE)
    if unknown:
        raise ValueError(f"positioning_noise has no {sorted(unknown)}; it takes {sorted(DEFAULT_NOISE)}")
    merged = {k: float(v) for k, v in {**DEFAULT_NOISE, **(noise or {})}.items()}
    if min(merged.values()) < 0:
        raise ValueError("positioning_noise values must not be negative")
    return dict(mode=mode, noise=merged, seed=int(seed))


class GaussMarkov:
    """A zero-mean process with stationary standard deviation `sigma` and correlation
    time `tau_s`, advanced by elapsed time. It starts from a draw of its own
    distribution: a fix is as wrong at the first sample as at any other."""

    def __init__(self, sigma: float, tau_s: float, rng: random.Random):
        self.sigma, self.tau, self.rng = float(sigma), float(tau_s), rng
        self.value = rng.gauss(0.0, self.sigma) if self.sigma > 0 else 0.0

    def step(self, dt: float) -> float:
        if self.sigma <= 0 or dt <= 0:
            return self.value
        keep = math.exp(-dt / self.tau) if self.tau > 0 else 0.0
        self.value = keep * self.value + math.sqrt(1.0 - keep * keep) * self.rng.gauss(0.0, self.sigma)
        return self.value


def _yaw(q):
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


class Simulated:
    """The simulator's chassis sample as the machine's pose fix.

    `origin_x`: the robot origin (what /odom tracks) ahead of the chassis body's origin
    (what the simulator reports). The frame is the simulator's world frame, which the
    tasks that use this lay their site out in; z is height above where the machine
    started. Speeds are the true motion over the last `SPEED_WINDOW_S`."""

    SPEED_WINDOW_S = 0.05

    def __init__(self, origin_x: float = 0.0, seed: int = 0, horizontal_sigma_m: float = 0.0,
                 heading_sigma_deg: float = 0.0, correlation_s: float = 30.0):
        rng = random.Random(f"positioning:{seed}")
        self.origin_x = float(origin_x)
        self.ex = GaussMarkov(horizontal_sigma_m, correlation_s, rng)
        self.ey = GaussMarkov(horizontal_sigma_m, correlation_s, rng)
        self.eyaw = GaussMarkov(math.radians(heading_sigma_deg), correlation_s, rng)
        self.z0 = self.last_s = None
        self.history: list[tuple[float, float, float, float]] = []  # (sim s, x, y, yaw), true
        self.error = (self.ex.value, self.ey.value, self.eyaw.value)

    def odometry(self, chassis: dict) -> dict:
        """`chassis`: {"sim_s", "xyz", "quat_wxyz"} of the chassis body. Returns the
        OdometryMsg's fields: the robot origin's pose in the odom frame, and its twist."""
        t = float(chassis["sim_s"])
        w, qx, qy, qz = (float(v) for v in chassis["quat_wxyz"])
        yaw = _yaw((w, qx, qy, qz))
        x = float(chassis["xyz"][0]) + self.origin_x * math.cos(yaw)
        y = float(chassis["xyz"][1]) + self.origin_x * math.sin(yaw)
        if self.z0 is None:
            self.z0 = float(chassis["xyz"][2])
        dt = 0.0 if self.last_s is None else t - self.last_s
        self.last_s = t
        self.error = (self.ex.step(dt), self.ey.step(dt), self.eyaw.step(dt))
        ex, ey, eyaw = self.error
        # The heading error turns the whole attitude about the vertical.
        c, s = math.cos(eyaw / 2), math.sin(eyaw / 2)
        quat = dict(qw=c * w - s * qz, qx=c * qx - s * qy, qy=c * qy + s * qx, qz=c * qz + s * w)
        self.history.append((t, x, y, yaw))
        while len(self.history) > 2 and t - self.history[1][0] >= self.SPEED_WINDOW_S:
            self.history.pop(0)
        t0, x0, y0, yaw0 = self.history[0]
        v = wz = 0.0
        if t > t0:
            v = ((x - x0) * math.cos(yaw) + (y - y0) * math.sin(yaw)) / (t - t0)
            wz = math.atan2(math.sin(yaw - yaw0), math.cos(yaw - yaw0)) / (t - t0)
        return dict(pose=dict(frame="odom", x=x + ex, y=y + ey, z=float(chassis["xyz"][2]) - self.z0, **quat),
                    twist=dict(v=v, w=wz))
