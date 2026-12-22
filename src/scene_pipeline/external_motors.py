"""MuJoCo hardware adapter for Rhizome's host external-motor protocol.

Call server.poll(), adapter.apply(), then mj_step() on the simulation thread.
The socket endpoint identifies a device; (CAN interface, motor ID) identifies a
motor within it. Bindings use output-shaft radians and Nm, not rotor units.
"""
from dataclasses import dataclass
import json
import math
from pathlib import Path
import selectors
import socket
import time

import numpy as np


@dataclass(frozen=True)
class MotorBinding:
    joint: str
    sign: int = 1
    temperature_c: float = 25.0
    load_offset_rad: float = 0.0
    encoder_zeroed: bool = False


@dataclass
class _Motor:
    binding: MotorBinding
    index: int
    config: dict | None = None
    params: dict | None = None
    reference: dict | None = None
    enabled: bool = False
    zeroed: bool = False
    offset: float = 0.0
    integral: float = 0.0
    error: int = 0
    last_command: float = -math.inf


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError('Expected a finite number')
    return float(value)


def _fields(value, names):
    if not isinstance(value, dict) or set(value) != set(names):
        raise ValueError(f'Expected fields: {names}')
    return {k: _number(v) if k != 'mode' else v for k, v in value.items()}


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
        self.timestep = _number(timestep)
        if self.timestep <= 0:
            raise ValueError('Physics timestep must be positive')
        self.names = joint_names or {}
        self.efforts = {}

    def index(self, name):
        dof_name = self.names.get(name, name)
        index = self.articulation.get_dof_index(dof_name)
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


class ExternalMotors:
    """Shared motor electronics, output-shaft controls and watchdog."""

    def __init__(self, joints, bindings, *, watchdog_s=0.25, clock=time.monotonic):
        if _number(watchdog_s) <= 0:
            raise ValueError('watchdog_s must be positive')
        self.joints = joints
        self.watchdog_s, self.clock = watchdog_s, clock
        self.motors = {}
        for key, binding in bindings.items():
            if (len(key) != 2 or any(type(n) is not int or n < 0 for n in key)
                    or binding.sign not in (-1, 1)):
                raise ValueError('Bindings need nonnegative (interface, motor ID) and sign +/-1')
            _number(binding.temperature_c)
            _number(binding.load_offset_rad)
            index = joints.index(binding.joint)
            if any(m.index == index for m in self.motors.values()):
                raise ValueError('A joint cannot have multiple motor owners')
            self.motors[key] = _Motor(binding, index, zeroed=binding.encoder_zeroed)
        for motor in self.motors.values():
            joints.enable_effort(motor.index)

    def stop(self, keys, error=1):
        for key in keys:
            m = self.motors[key]
            m.enabled, m.reference, m.error = False, None, error
            self.joints.set_effort(m.index, 0.)

    def _expire(self, key):
        m = self.motors[key]
        if m.enabled and self.clock() - m.last_command > self.watchdog_s:
            # ODrive CAN axis_error WATCHDOG_TIMER_EXPIRED; native MotorManager handles recovery.
            self.stop([key], error=0x01000000)

    def feedback(self, key):
        self._expire(key)
        m = self.motors[key]
        sign = m.binding.sign
        return dict(error_vec=m.error, temperature=m.binding.temperature_c,
                    position=sign * self.joints.position(m.index) + m.offset,
                    load_position=(sign * self.joints.position(m.index) + m.binding.load_offset_rad) % (2 * math.pi),
                    velocity=sign * self.joints.velocity(m.index),
                    torque=sign * self.joints.effort(m.index))

    def handle(self, request):
        if type(request.get('version')) is not int or request['version'] != 1:
            raise ValueError('Unsupported external motor protocol version')
        key = (request['interface'], request['motor_id'])
        if any(type(n) is not int for n in key) or key not in self.motors:
            raise ValueError(f'Unmapped motor {key}')
        if request['controller'] != 'ODRIVE':
            raise ValueError('This adapter currently models ODRIVE output-shaft controls only')
        m = self.motors[key]
        config = request['motor_config']
        if not isinstance(config, dict) or _number(config['max_torque']) <= 0:
            raise ValueError('Motor config requires positive max_torque')
        if m.config is not None and m.config != config:
            raise ValueError('Motor configuration changed during the run')
        m.config = dict(config)
        self._expire(key)
        op, value = request['op'], request.get('value')
        if op == 'ping':
            return True
        if op in ('get_feedback', 'get_errors'):
            feedback = self.feedback(key)
            return feedback if op == 'get_feedback' else feedback['error_vec']
        if op == 'reset':
            self.stop([key])
            m.error, m.integral, m.params = 0, 0.0, None
        elif op == 'clear':
            m.error = 0
        elif op == 'enable':
            if m.error:
                raise ValueError('Clear motor errors before enabling')
            m.enabled, m.reference, m.last_command = True, None, self.clock()
        elif op == 'configure':
            params = _fields(value, ('mode', 'kp', 'ki', 'kd', 'max_integrator',
                                    'max_torque', 'ff_torque', 'position_target', 'velocity_target'))
            if params['mode'] not in ('IDLE', 'VELOCITY', 'POSITION', 'IMPEDANCE', 'TORQUE'):
                raise ValueError('Unsupported motor control mode')
            if any(params[k] < 0 for k in ('kp', 'ki', 'kd', 'max_integrator', 'max_torque')):
                raise ValueError('Motor gains and limits must be nonnegative')
            m.params, m.reference, m.integral = params, None, 0.0
            self.joints.set_effort(m.index, 0.)
        elif op == 'command':
            ref = _fields(value, ('mode', 'position_ref', 'velocity_ref', 'torque_ref'))
            if m.params is None or ref['mode'] != m.params['mode']:
                raise ValueError('Command mode must match configured mode')
            m.reference, m.last_command = ref, self.clock()
            return self.feedback(key)
        elif op == 'zeroed':
            return m.zeroed
        elif op == 'zero_encoder':
            m.offset -= _number(value)
            m.zeroed = True
        elif op == 'set_absolute_position':
            m.offset = _number(value) - m.binding.sign * self.joints.position(m.index)
        elif op == 'unwind':
            m.integral = 0.0
        else:
            raise ValueError(f'Unsupported motor operation: {op}')
        return None

    def apply(self):
        """Apply bounded motor torque before each physics step; never set qpos/qvel."""
        for key, m in self.motors.items():
            self._expire(key)
            torque = 0.0
            if m.enabled and not m.error and m.params is not None and m.reference is not None:
                p, r = m.params, m.reference
                f = self.feedback(key)
                if p['mode'] in ('POSITION', 'VELOCITY'):
                    velocity = r['velocity_ref']
                    if p['mode'] == 'POSITION':
                        velocity += p['kp'] * (r['position_ref'] - f['position'])
                    error = velocity - f['velocity']
                    m.integral = float(np.clip(m.integral + p['ki'] * error * self.joints.timestep,
                                               -p['max_integrator'], p['max_integrator']))
                    torque = (p['kd'] if p['mode'] == 'POSITION' else p['kp']) * error + m.integral
                elif p['mode'] == 'IMPEDANCE':
                    torque = p['kp'] * (r['position_ref'] - f['position']) + p['kd'] * (r['velocity_ref'] - f['velocity'])
                if p['mode'] != 'IDLE':
                    # The ODrive backend forwards command torque only; config ff_torque is MAB-specific.
                    torque += r['torque_ref']
                limit = min(p['max_torque'], m.config['max_torque'])
                torque = float(np.clip(torque, -limit, limit))
            self.joints.set_effort(m.index, m.binding.sign * torque)


class MujocoMotors(ExternalMotors):
    def __init__(self, model, data, bindings, **kwargs):
        super().__init__(MujocoJoints(model, data), bindings, **kwargs)


class MotorSocketServer:
    """Single-threaded Unix packet server; poll on the physics thread."""
    def __init__(self, path, adapter):
        self.path = Path(path)
        if not self.path.is_absolute():
            raise ValueError('Motor socket path must be absolute')
        self.adapter = adapter
        self.selector = selectors.DefaultSelector()
        self.listener = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        self.owners = {}
        self.clients = {}
        try:
            # Never unlink an existing endpoint: it may belong to another run.
            self.listener.bind(str(self.path))
            self.path.chmod(0o600)
            self.listener.listen()
            self.listener.setblocking(False)
            self.selector.register(self.listener, selectors.EVENT_READ)
        except Exception:
            self.listener.close()
            self.selector.close()
            raise

    def _drop(self, client):
        keys = self.clients.pop(client)
        self.adapter.stop(keys)
        for key in keys:
            self.owners.pop(key, None)
        self.selector.unregister(client)
        client.close()

    def poll(self, timeout=0):
        for event, _ in self.selector.select(timeout):
            client = event.fileobj
            if client is self.listener:
                client, _ = self.listener.accept()
                client.setblocking(False)
                self.clients[client] = set()
                self.selector.register(client, selectors.EVENT_READ)
                continue
            try:
                packet, _, flags, _ = client.recvmsg(65536)
                if not packet or flags & socket.MSG_TRUNC:
                    self._drop(client)
                    continue
                try:
                    request = json.loads(packet)
                    if not isinstance(request, dict):
                        raise ValueError('Request must be an object')
                    key = (request.get('interface'), request.get('motor_id'))
                    if any(type(n) is not int for n in key) or key not in self.adapter.motors:
                        raise ValueError('Unmapped motor')
                    owner = self.owners.get(key)
                    if owner is not None and owner is not client:
                        raise ValueError('Motor is owned by another connection')
                    self.owners[key] = client
                    self.clients[client].add(key)
                    value = self.adapter.handle(request)
                    response = dict(version=1, ok=True, value=value)
                except (ValueError, KeyError, TypeError) as error:
                    self.adapter.stop(self.clients[client])
                    response = dict(version=1, ok=False, error=str(error))
                client.send(json.dumps(response, allow_nan=False).encode())
            except (OSError, ValueError):
                self._drop(client)

    def close(self):
        for client in list(self.clients):
            self._drop(client)
        self.selector.close()
        self.listener.close()
        self.path.unlink(missing_ok=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
