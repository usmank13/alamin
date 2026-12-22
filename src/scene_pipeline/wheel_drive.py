"""The Gen 3 drive motor's velocity loop, as the robot runs it, for simulated wheels.

On the robot drive_control sends each ODrive a velocity reference and a
feed-forward torque every 10 ms, and the ODrive closes a PI velocity loop on the
motor (rhizome src/base_control: drive_control.hpp, controls.hpp
DRIVE_VELOCITY_PARAMS_36V, odrive.hpp):

    torque = clip(kp * error + integrator + feed_forward, +-max_torque)
    integrator = clip(integrator + ki * error * dt, +-max_integrator)

The integrator is what lets a wheel hold its speed against a steady load; a
proportional-only velocity drive (the simulator's built-in one) settles short of
the reference by load / gain, which on a skid turn is most of the reference.

Rhizome's gains are in the ODrive's units, motor Nm per motor rev/s, sent as
kp / 2 pi and ki / 2 pi; at the wheel, through the gear ratio G on both speed and
torque, they are kp * G^2 / (2 pi)^2 Nm s/rad and ki * G^2 / (2 pi)^2 Nm/rad
(`from_rhizome`). Limits are wheel Nm (odrive.hpp divides them by G for the motor).
"""

import math

import numpy as np

# rhizome src/base_control/controls.hpp DRIVE_VELOCITY_PARAMS_36V (bus voltage > 28 V, ODrive)
RHIZOME_36V = dict(kp=6.3, ki=18.9)


def from_rhizome(motor_config, *, nominal_integrator_limit=42.0, angular_ff_slope=-100.0, gains=RHIZOME_36V,
                 max_torque=None):
    """Loop settings at the wheel from the robot description's chassis drive motor config
    (`chassis.drive.motor.config`) and drive_control.node.yml's values. With drive_control
    in the loop, `gains`, the integrator limit and `max_torque` are the ControllerParams it
    configures the drives with."""
    scale = float(motor_config["gear_ratio"]) ** 2 / (2 * math.pi) ** 2
    limit = float(motor_config["max_torque"])
    return dict(model="velocity_pi", kp=gains["kp"] * scale, ki=gains["ki"] * scale,
                max_integrator=float(nominal_integrator_limit),
                max_torque=limit if max_torque is None else min(limit, float(max_torque)),
                angular_ff_torque=float(motor_config["angular_ff_torque"]),
                angular_ff_slope=abs(float(angular_ff_slope)))


class VelocityLoop:
    """PI velocity loops for wheels, stepped once per physics step. Speeds in rad/s and
    torques in Nm at the wheel, positive driving the rover forward; `side` is +1 for a
    left wheel and -1 for a right one."""

    def __init__(self, side, *, kp, ki, max_integrator, max_torque, angular_ff_torque=0.0, angular_ff_slope=0.0,
                 **_):
        self.side = np.asarray(side, dtype=float)
        self.kp, self.ki = float(kp), float(ki)
        self.max_integrator, self.max_torque = float(max_integrator), float(max_torque)
        self.ff_torque, self.ff_slope = float(angular_ff_torque), float(angular_ff_slope)
        self.integrator = np.zeros(len(self.side))

    def feed_forward(self, angular):
        """drive_control's turn feed-forward: clip(slope * ang, +-limit), pushing the left
        wheels back and the right wheels forward for a left turn."""
        return -self.side * float(np.clip(self.ff_slope * angular, -self.ff_torque, self.ff_torque))

    def step(self, reference, measured, angular, dt, feed_forward=None):
        """`feed_forward`: the torque each wheel was sent with its reference (drive_control's
        own, when it is in the loop), in place of the one worked out here from `angular`."""
        error = np.asarray(reference, dtype=float) - np.asarray(measured, dtype=float)
        feed = self.feed_forward(angular) if feed_forward is None else np.asarray(feed_forward, dtype=float)
        torque = np.clip(self.kp * error + self.integrator + feed, -self.max_torque, self.max_torque)
        self.integrator = np.clip(self.integrator + self.ki * error * dt, -self.max_integrator, self.max_integrator)
        return torque

    def configure(self, *, kp, ki, max_integrator, max_torque, **_):
        """New gains and limits, as an ODrive takes them while running (the integrator stays)."""
        self.kp, self.ki = float(kp), float(ki)
        self.max_integrator, self.max_torque = float(max_integrator), float(max_torque)
        self.integrator = np.clip(self.integrator, -self.max_integrator, self.max_integrator)

    def reset(self):
        self.integrator[:] = 0.0
