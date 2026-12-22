"""A controller that uses only the public joint port. No simulator imports."""


class SpeedControl:
    def __init__(self, joints, rig, config):
        self.joints = joints
        self.shaft = joints.index(config.get("joint", "shaft"))
        self.target = config.get("speed_rad_s", 2.0)
        self.joints.enable_effort(self.shaft)

    def before_step(self):
        error = self.target - self.joints.velocity(self.shaft)
        self.joints.set_effort(self.shaft, max(-0.1, min(0.1, 0.2 * error)))

    def close(self):
        self.joints.set_effort(self.shaft, 0.0)
