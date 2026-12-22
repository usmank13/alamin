"""Native motor, sensor and scoring hooks for the Rhizome manifest bridge.

All resources belong to the calling runtime's ExitStack. No Isaac or native
imports are needed to validate a binding or run the MuJoCo motor protocol.
"""
from dataclasses import dataclass
import json
import os
from pathlib import Path
from typing import Callable

from .external_motors import MotorBinding
from .rhizome_hardware import RhizomeMotorAdapter


@dataclass
class NativeSession:
    before_step: Callable | None
    after_step: Callable
    publish: Callable | None
    streaming: bool


def bindings_for(bridge, engine):
    """Validate exclusive motor ownership before opening an engine or sockets."""
    setpoints = bridge.get('setpoint_profile')
    if setpoints and (engine != 'isaac' or bridge.get('motors')):
        raise ValueError('Isaac setpoints require exclusive control of the articulation')
    bindings = {}
    owners = set()
    for item in bridge.get('motors', []):
        address = (item["device"], item["interface"], item["motor_id"])
        if any(type(value) is not int or value < 0 for value in address):
            raise ValueError("Expected nonnegative integer device, interface and motor_id")
        group = bindings.setdefault(item['device'], {})
        key = (item['interface'], item['motor_id'])
        if key in group:
            raise ValueError(f'Duplicate motor binding {key} on device {item["device"]}')
        binding = MotorBinding(**item["binding"])
        if binding.joint in owners:
            raise ValueError("A joint cannot have multiple motor owners")
        owners.add(binding.joint)
        group[key] = binding

    if "imu" in bridge and engine != "isaac":
        raise ValueError("The IMU datagram bridge requires Isaac")
    if bridge.get("cut_evaluation_bundle") and not setpoints:
        raise ValueError("Cut evaluation requires the Isaac arm profile")
    if "oracle_depth_m" in bridge and not bridge.get("cut_evaluation_bundle"):
        raise ValueError("Ground-truth observations need the scored field bundle")
    return bindings


def connect(resources, args, config, bridge, bindings, runtime, joints, dt):
    setpoints = bridge.get("setpoint_profile")
    imu = None
    if 'imu' in bridge:
        from scene_pipeline.isaac_imu import IsaacImu
        sensor = bridge['imu']
        imu = IsaacImu(runtime.imu_sensor, args.socket_dir / sensor['endpoint'])
        resources.callback(imu.close)
    if config["engine"] == "isaac" and args.bridge:
        from isaacsim.core.version import get_version
        info = dict(version=list(get_version()), physics_backend=config.get("physics_backend", "physx"), timestep_s=dt)
        (args.bridge.parent / "physics-runtime.json").write_text(json.dumps(info, indent=2))
    rig = runtime.rig
    ports = None
    if bindings:
        args.socket_dir.mkdir(parents=True,exist_ok=True)
        if config['engine'] == 'isaac' and bridge.get('motor_io_python'):
            from scene_pipeline.isaac_motor_io import IsaacMotorIO
            ports = IsaacMotorIO(joints, bridge['motors'], args.socket_dir.resolve(),
                                 bridge['motor_io_python'])
        else:
            ports = RhizomeMotorAdapter.from_joints(joints, bindings, args.socket_dir.resolve())
        resources.callback(ports.close)
    if setpoints:
        from scene_pipeline.isaac_setpoints import IsaacSetpoints
        args.socket_dir.mkdir(parents=True,exist_ok=True)
        profile = json.loads((args.bridge.parent / setpoints).read_text())
        ports = IsaacSetpoints(joints, profile, args.socket_dir, physics=config.get('physics'))
        resources.callback(ports.close)
    judge = None
    if bridge.get('cut_evaluation_bundle'):
        import omni.usd
        from scene_pipeline.isaac_cut_evaluator import CutEvaluator
        bundle = json.loads((args.bridge.parent / bridge['cut_evaluation_bundle']).read_text())
        judge = CutEvaluator(bundle, profile['arms'], joints.articulation,
                             omni.usd.get_context().get_stage())
        events_path = args.socket_dir.parent / 'blade-contacts.json'
        events_path.write_text('[]\n')
    forest = None
    if bridge.get('forest'):
        # The forest task's ground truth and tool head (scene_pipeline.isaac_forest_judge).
        import omni.usd
        from scene_pipeline.isaac_forest_judge import ForestJudge
        forest = ForestJudge(Path(bridge['forest']['field']), config['forest'], joints, ports,
                             omni.usd.get_context().get_stage(), args.socket_dir.parent, dt,
                             feedback=args.socket_dir / 'tool-feedback.sock')
        resources.callback(forest.close)
    oracle = None
    if 'oracle_depth_m' in bridge:
        from scene_pipeline.isaac_oracle import PlantObservations
        oracle = PlantObservations(args.socket_dir.parent/'ground-truth',bundle,profile['arms'],
                                   rig,bridge['oracle_depth_m'])
    writers = {}
    streams = bridge.get('cameras', {})
    by_name = {spec.name:spec for spec in rig.cameras}
    if streams:
        from scene_pipeline.rhizome_camera import ShmCamera, combo_frame
    # `camera_resample`: a stream is published on another pinhole model than its camera
    # renders (one set of intrinsics for cameras with different lenses); pixels the
    # camera does not see are black with no depth.
    resample = {}
    for name, models in (bridge.get('camera_resample') or {}).items():
        from scene_pipeline.forest_machine import resample_maps
        resample[name] = resample_maps(models['source'], models['target'])

    def resampled(name):
        if name not in resample:
            return None
        rows, cols, outside = resample[name]

        def prepare(rgb, depth_m):
            rgb, depth_m = rgb[rows, cols], depth_m[rows, cols]
            rgb[outside] = 0
            depth_m[outside] = 0
            return rgb, depth_m

        return prepare

    # `snapshots`: every camera's frame as rendered, written when asked for (a file
    # `request` in the directory), for whoever shows the cameras to an agent.
    snapshots = args.socket_dir.parent / 'snapshot' if bridge.get('snapshots') else None
    if snapshots:
        snapshots.mkdir(exist_ok=True)
    for name, endpoint in streams.items():
        if name not in by_name:
            raise ValueError(f"Bridge names unknown camera {name!r}")
        spec = by_name[name]
        if not {'rgb','depth'}.issubset(spec.modalities):
            raise ValueError(f'Rhizome RGB-D stream requires rgb and depth for {name}')
        writer = ShmCamera(str(args.socket_dir.resolve()/endpoint), spec.width, spec.height, fps=args.fps)
        writers[name] = writer
        resources.callback(writer.close)
    prepare_stream = {name: resampled(name) for name in writers}
    pusher = None
    if writers and config.get('capture_async_push'):
        from sim_harness.runtime import FramePusher
        pusher = FramePusher()
        resources.callback(pusher.close)
    imu_stride = max(1, round(1 / (dt * float(config['imu_hz'])))) if config.get('imu_hz') else 1
    dump_every = round(float(os.environ.get('ALAMIN_CAMERA_DUMP_S') or 0) * args.fps)
    dump_dir = args.socket_dir.parent / 'camera-dump'
    if dump_every:
        dump_dir.mkdir(exist_ok=True)

    def publish(frames, capture_ns, tick, next_capture):
        if oracle:
            oracle.capture(capture_ns, joints.articulation.get_world_pose(), judge.events)
        for name, writer in writers.items():
            f, prepare = frames[name], prepare_stream[name]
            if pusher:
                pusher.put(writer, f.rgb, f.depth_m, capture_ns, prepare)
            else:
                rgb, depth_m = prepare(f.rgb, f.depth_m) if prepare else (f.rgb, f.depth_m)
                writer.push(combo_frame(rgb, depth_m, capture_ns))
        if snapshots and (snapshots / 'request').exists():
            import numpy as np
            arrays = {}
            for name, f in frames.items():
                arrays[name + '_rgb'] = f.rgb
                arrays[name + '_depth_m'] = f.depth_m.astype(np.float32)
            np.savez(snapshots / 'frames.tmp.npz', simulation_s=tick * dt, wall_ns=capture_ns or 0, **arrays)
            (snapshots / 'frames.tmp.npz').replace(snapshots / 'frames.npz')
            (snapshots / 'request').unlink(missing_ok=True)
        if dump_every and next_capture % dump_every == 0:
            # What the stack was sent, kept for looking at (render settings checks).
            import numpy as np
            for name in writers:
                f = frames[name]
                np.savez_compressed(dump_dir / f'{name}-{tick*dt:08.2f}.npz', rgb=f.rgb,
                                    depth_m=f.depth_m.astype(np.float32))

    def after_step(tick, timing):
        if judge and tick % 4 == 0:
            before = len(judge.events)
            judge.step((tick+1)*dt)
            if len(judge.events) != before:
                events_path.write_text(json.dumps(list(judge.events.values()),indent=2)+'\n')
        if forest:
            forest.step((tick+1)*dt)
        timing.lap('cut_judge')
        if imu and (tick + 1) % imu_stride == 0:
            imu.publish()
        timing.lap('imu')

    return NativeSession(
        before_step=ports.before_step if ports is not None else None,
        after_step=after_step,
        publish=publish if writers or snapshots or oracle else None,
        streaming=bool(writers),
    )
