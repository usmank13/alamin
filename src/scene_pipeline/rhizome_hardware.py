"""Bind the simulated robot's joints to the selected Rhizome hardware contract."""
from contextlib import ExitStack
import json
import os
from pathlib import Path

from .external_motors import MotorBinding, MotorSocketServer, MujocoJoints, ExternalMotors


def description(config):
    """The robot description from this Rhizome checkout's CAD, with config['overlay'] (a
    robot_overlay.yml's contents) over it when given, as robot_description resolves it."""
    import yaml
    from robot_description.resolve import resolve
    root=Path(config['root'])
    return resolve(yaml.safe_load((root/'src/robot_description/robot_cad.yml').read_text()),
                   yaml.safe_load((root/'src/base_control/tools.yml').read_text()),
                   config['chassis_configuration'],config['payload_configuration'],config.get('overlay'))


def _qmul(a, b):
    """Hamilton product of (w, x, y, z) quaternions."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (aw*bw - ax*bx - ay*by - az*bz, aw*bx + ax*bw + ay*bz - az*by,
            aw*by - ax*bz + ay*bw + az*bx, aw*bz + ax*by - ay*bx + az*bw)


def qrotate(q, v):
    """v (x, y, z) rotated by the (w, x, y, z) quaternion q."""
    w, x, y, z = _qmul(_qmul(q, (0.0, *v)), (q[0], -q[1], -q[2], -q[3]))
    return (x, y, z)


def qconj(q):
    return (q[0], -q[1], -q[2], -q[3])


def tilt_quat(roll_deg, pitch_deg):
    """(w, x, y, z): roll about the robot's x, then pitch about its y."""
    import math
    r, p = math.radians(roll_deg) / 2, math.radians(pitch_deg) / 2
    return _qmul((math.cos(p), 0.0, math.sin(p), 0.0), (math.cos(r), math.sin(r), 0.0, 0.0))


def rest_tilt_overlay(chassis_cad, roll_deg, pitch_deg, chassis_configuration, payload_configuration):
    """The calibration overlay calibrate_cameras writes for an upper assembly that stands
    tilted by (roll, pitch) on its suspension, on level ground at rest: the IMU's rotation
    and the nav cameras' poses, each the CAD one turned by the tilt about the robot origin
    (docs/nodes/robot_description, "the upper assembly's tilt at calibration"). The IMU's
    translation stays CAD, as camera_rig_solver leaves it. chassis_cad: the resolved
    description's `chassis` section without an overlay."""
    tilt = tilt_quat(roll_deg, pitch_deg)
    entries = {}
    for name in ('imu', 'nav_front', 'nav_rear'):
        cad = chassis_cad[name]
        if cad.get('frame', 'robot') != 'robot':
            raise ValueError(f'{name}: expected a pose in the robot frame')
        w, x, y, z = _qmul(tilt, (cad['qw'], cad['qx'], cad['qy'], cad['qz']))
        entry = dict(qx=x, qy=y, qz=z, qw=w)
        if name != 'imu':
            entry.update(zip('xyz', qrotate(tilt, (cad['x'], cad['y'], cad['z']))))
        entries[name] = {k: round(v, 9) for k, v in entry.items()}
    return dict(chassis_configuration=chassis_configuration, payload_configuration=payload_configuration,
                algorithm=dict(name='eval_rest_tilt', version='1'), chassis=entries)


def _resolve_bindings(profile, config):
    from pyzome import core
    limits = {}
    bindings={0:{}}
    for wheel in profile['wheels']:
        mid=int(getattr(core.MotorPosition,'DRIVE_'+wheel['id'].upper()))
        polarity=1 if wheel['id'].endswith('left') else -1
        bindings[0][0,mid]=MotorBinding('element/'+wheel['id'],int(wheel['drive_sign']*polarity))
    if config.get('weeding_test'):
        from .rhizome_task import Task
        task=Task(config['root'],config['task'])
        resolved=json.loads(description(config).message()['description'])
        arms=[]
        for pid,items in sorted(resolved['payloads'].items(),key=lambda pair:int(pair[0])):
            bindings[int(pid)]={}
            for name,item in sorted(items.items()):
                if not name.startswith('arm_'):
                    continue
                arms.append((int(pid),name,item))
        if len(arms)!=len(profile['arms']):
            raise ValueError('Scene and selected Rhizome payload have different arm counts')
        for physical,(pid,name,item) in zip(profile['arms'],arms):
            cfg=item['config']
            node=task.node('arm_control_'+name.removeprefix('arm_'))['config']
            for axis,sign in zip(('yaw','pitch'),physical['motor_to_joint_sign']):
                # Mechanical stops extend beyond software operating extents.
                extent=cfg['extents'][axis]
                if axis=='pitch':
                    low=cfg['mount']['pitch']['hardstop']-node['calibration']['hardstop_offset']
                    high=max(extent['max'],node['calibration']['yaw_zero_pitch']+.1)
                else:
                    low=min(extent['min'],cfg['mount']['yaw']['hardstop'])
                    high=max(extent['max'],-cfg['mount']['yaw']['hardstop'])
                limits['element/'+physical[axis+'_joint']] = sorted([sign*low,sign*high])
                load_offset=cfg['zero']['yaw']['load']+cfg['mount']['yaw']['hardstop'] if axis=='yaw' else 0
                mid=int(getattr(core.MotorPosition,node['motor_ids'][axis]))
                bindings[pid][0,mid]=MotorBinding('element/'+physical[axis+'_joint'],sign,load_offset_rad=load_offset,encoder_zeroed=True)
    return bindings, limits


def set_mujoco_limits(model, limits):
    for joint, value in limits.items():
        jid = model.joint(joint).id
        model.jnt_range[jid] = value
        model.jnt_solref[jid] = [.004,1]
        model.jnt_solimp[jid,:3] = [.99,.999,.001]


def motor_bindings(model, profile, config):
    bindings, limits = _resolve_bindings(profile, config)
    set_mujoco_limits(model, limits)
    return bindings


def export_bridge(config, profile):
    """Resolve hardware IDs with the native host Python before starting an engine."""
    from dataclasses import asdict
    bindings, limits = _resolve_bindings(profile, config)
    return dict(motors=[dict(device=device,interface=bus,motor_id=mid,binding=asdict(binding))
                        for device,items in bindings.items() for (bus,mid),binding in items.items()],
                joint_limits_rad=limits)


class RhizomeMotorAdapter:
    """One simulated motor endpoint per Rhizome device, polled on the physics thread."""

    def __init__(self, model, data, bindings, socket_dir=Path('/tmp')):
        self._open(MujocoJoints(model, data), bindings, socket_dir)

    @classmethod
    def from_joints(cls, joints, bindings, socket_dir):
        """Use the same native Rhizome endpoints with any effort-controlled engine."""
        adapter = cls.__new__(cls)
        adapter._open(joints, bindings, Path(socket_dir))
        return adapter

    def _open(self, io, bindings, socket_dir):
        owners = [io.index(binding.joint) for device in bindings.values() for binding in device.values()]
        if len(owners) != len(set(owners)):
            raise ValueError('A joint cannot have multiple motor owners')
        self.devices = {}
        self.servers = []
        with ExitStack() as opening:
            for device, joints in bindings.items():
                motors = ExternalMotors(io, joints)
                server = MotorSocketServer(socket_dir / f'motors-{device}.sock', motors)
                self.servers.append(opening.enter_context(server))
                self.devices[device] = motors
            self._resources = opening.pop_all()

    def before_step(self):
        for motors in self.devices.values():
            motors.apply()
        self.poll()

    def poll(self):
        for server in self.servers:
            server.poll(0)

    def close(self):
        try:
            for motors in self.devices.values():
                motors.stop(motors.motors)
        finally:
            self._resources.close()


def from_launch(model, data):
    """Open the motor endpoints specified by a native control run's launch file."""
    from .rhizome_install import inspect_install

    config = json.loads(Path(os.environ['ALAMIN_RHIZOME_LAUNCH']).read_text())
    if not config.get('control_test'):
        raise ValueError('The selected launch must enable native motor control')
    install = inspect_install(config['root'], config['host_build'])
    from pyzome import core
    if not Path(core.__file__).resolve().is_relative_to(Path(install['host_build']) / 'py'):
        raise ValueError('Set PYTHONPATH to the selected Rhizome host build and source')
    profile = json.loads((Path(config['scene']) / 'robot_profile.json').read_text())
    return RhizomeMotorAdapter(model, data, motor_bindings(model, profile, config))
