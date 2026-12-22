"""Serve native motor requests while the Isaac process is rendering cameras."""
import fcntl
import json
import mmap
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np


class Measurements:
    def __init__(self, directory, names, dt, *, create):
        self.names = names
        self.timestep = dt
        self.file = (directory / 'joint-state').open('w+b' if create else 'r+b')
        if create:
            self.file.truncate((len(names) * 3 + 1) * 8)
        self.memory = mmap.mmap(self.file.fileno(), 0)
        data = np.frombuffer(self.memory, dtype=np.float64)
        self.tick, self.data = data[:1], data[1:].reshape(3, len(names))

    def lock(self):
        fcntl.flock(self.file, fcntl.LOCK_EX)

    def unlock(self):
        fcntl.flock(self.file, fcntl.LOCK_UN)

    def close(self):
        del self.data, self.tick
        self.memory.close()
        self.file.close()


class IsaacMotorIO:
    def __init__(self, joints, bindings, socket_dir, host_python):
        import os
        self.art = joints.articulation
        self.temp = tempfile.TemporaryDirectory(dir=socket_dir)
        directory = Path(self.temp.name)
        names = [entry['binding']['joint'] for entry in bindings]
        self.indices = np.array([joints.index(n) for n in names])
        if len(set(self.indices)) != len(names):
            raise ValueError('Duplicate articulation motor binding')
        for idx in self.indices:
            joints.enable_effort(idx)
        cfg = dict(motors=bindings, names=names, timestep=joints.timestep, socket_dir=str(socket_dir))
        (directory / 'config.json').write_text(json.dumps(cfg))
        self.state = Measurements(directory, names, joints.timestep, create=True)
        self.state.data[0] = self.art.get_joint_positions(joint_indices=self.indices)
        self.state.data[1] = self.art.get_joint_velocities(joint_indices=self.indices)
        env = os.environ.copy()
        env['PYTHONPATH'] = str(Path(__file__).resolve().parents[1])
        # System Python and Kit may use different native library versions.
        env.pop('PYTHONHOME', None)
        env.pop('LD_LIBRARY_PATH', None)
        self.worker = subprocess.Popen([host_python,'-m',__name__,str(directory)],env=env)
        try:
            deadline = time.monotonic()+10
            while not (directory/'ready').exists():
                self.check()
                if time.monotonic()>deadline:
                    raise TimeoutError('Isaac motor IPC worker startup')
                time.sleep(.02)
        except BaseException:
            self.close()
            raise

    def check(self):
        if self.worker.poll() is not None:
            raise RuntimeError(f'Motor IPC process exited {self.worker.returncode}')

    def before_step(self):
        self.check()
        pos = self.art.get_joint_positions(joint_indices=self.indices)
        vel = self.art.get_joint_velocities(joint_indices=self.indices)
        self.state.lock()
        try:
            self.state.data[0] = pos
            self.state.data[1] = vel
            self.state.tick[0] += 1
            effort = self.state.data[2].copy()
        finally:
            self.state.unlock()
        self.art.set_joint_efforts(effort.astype(np.float32), joint_indices=self.indices)

    def close(self):
        self.worker.terminate()
        try:
            self.worker.wait(4)
        except subprocess.TimeoutExpired:
            self.worker.kill()
            self.worker.wait()
        self.state.close()
        self.temp.cleanup()


def serve(directory):
    import signal
    from .external_motors import MotorBinding
    from .rhizome_hardware import RhizomeMotorAdapter
    cfg = json.loads((directory/'config.json').read_text())
    state = Measurements(directory, cfg['names'], cfg['timestep'], create=False)
    class Joints:
        timestep = state.timestep
        def index(self, name): return state.names.index(name)
        def position(self, index): return float(state.data[0,index])
        def velocity(self, index): return float(state.data[1,index])
        def effort(self, index): return float(state.data[2,index])
        def set_effort(self, index, value): state.data[2,index] = value
        def enable_effort(self, index): self.set_effort(index, 0.)
    bindings = {}
    for item in cfg['motors']:
        bindings.setdefault(item['device'], {})[item['interface'],item['motor_id']] = MotorBinding(**item['binding'])
    ports = RhizomeMotorAdapter.from_joints(Joints(),bindings,Path(cfg['socket_dir']))
    running = True
    def stop(*args):
        nonlocal running
        running = False
    signal.signal(signal.SIGTERM, stop)
    (directory/'ready').touch()
    previous = -1
    try:
        while running:
            state.lock()
            try:
                ports.poll()
                tick = int(state.tick[0])
                if tick != previous:
                    for motors in ports.devices.values():
                        motors.apply()
                    previous = tick
            finally:
                state.unlock()
            time.sleep(.0001)
    finally:
        ports.close()
        state.close()


if __name__ == '__main__':
    serve(Path(sys.argv[1]))
