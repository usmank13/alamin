"""Effort control for a single articulation, independent of the robot stack."""
import math
from typing import Protocol

import numpy as np


class JointIO(Protocol):
    """Resolve once at bind time. Angles are radians, rates rad/s and efforts N m."""

    timestep: float

    def index(self, name: str) -> int: ...
    def enable_effort(self, index: int) -> None: ...
    def position(self, index: int) -> float: ...
    def velocity(self, index: int) -> float: ...
    def effort(self, index: int) -> float:
        """Last command, not measured load."""
        ...
    def set_effort(self, index: int, value: float) -> None: ...


class MujocoJoints:
    def __init__(self, model, data):
        self.model = model
        self.data = data
        self.timestep = model.opt.timestep

    def index(self, name):
        import mujoco
        joint = self.model.joint(name)
        if joint.type[0] != mujoco.mjtJoint.mjJNT_HINGE:
            raise ValueError('Motor bindings require hinge joints')
        return joint.id

    def enable_effort(self, index):
        import mujoco
        model = self.model
        for aid in range(model.nu):
            if (model.actuator_trntype[aid] == mujoco.mjtTrn.mjTRN_JOINT
                    and model.actuator_trnid[aid, 0] == index):
                model.actuator_gainprm[aid] = 0
                model.actuator_biasprm[aid] = 0
        self.set_effort(index, 0.)

    def position(self, index):
        return float(self.data.qpos[self.model.jnt_qposadr[index]])

    def velocity(self, index):
        return float(self.data.qvel[self.model.jnt_dofadr[index]])

    def effort(self, index):
        return float(self.data.qfrc_applied[self.model.jnt_dofadr[index]])

    def set_effort(self, index, value):
        self.data.qfrc_applied[self.model.jnt_dofadr[index]] = value


class IsaacJoints:
    """Output-shaft radians and commanded Nm on an initialized SingleArticulation."""

    def __init__(self, articulation, timestep, joint_names=None):
        self.articulation = articulation
        if type(timestep) not in (int, float) or not math.isfinite(timestep) or timestep <= 0:
            raise ValueError('Physics timestep must be positive')
        self.timestep = float(timestep)
        self.names = joint_names or {}
        self.efforts = {}

    def index(self, name):
        dof_name = self.names.get(name, name)
        index = self.articulation.get_dof_index(dof_name)
        if index is None or index < 0:
            raise ValueError(f"Unknown articulation joint {dof_name!r}")
        from omni.physics.tensors import DofType
        if hasattr(self.articulation, "view"):
            if self.articulation.view.dof_types[index] != DofType.Rotation:
                raise ValueError("Motor bindings require revolute joints")
            return index
        # SingleArticulation's legacy dof_properties broadcasts the first DOF
        # type. Query the underlying tensor articulation by joint name instead.
        kind, = self.articulation._articulation_view.get_dof_types([dof_name])
        if kind != DofType.Rotation:
            raise ValueError('Motor bindings require revolute joints')
        return index

    def enable_effort(self, index):
        if hasattr(self.articulation, 'view'):
            self.articulation.view.set_dof_gains(0., 0., dof_indices=[index])
        else:
            self.articulation.get_articulation_controller().switch_dof_control_mode(index, 'effort')
        self.set_effort(index, 0.)

    def position(self, index):
        return float(self.articulation.get_joint_positions(joint_indices=[index])[0])

    def velocity(self, index):
        return float(self.articulation.get_joint_velocities(joint_indices=[index])[0])

    def effort(self, index):
        return self.efforts[index]

    def set_effort(self, index, value):
        self.articulation.set_joint_efforts(np.array([value], dtype=np.float32), joint_indices=[index])
        self.efforts[index] = value
