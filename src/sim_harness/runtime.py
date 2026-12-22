"""Run exported or user-authored scene manifests through a common runtime interface."""
import argparse
from contextlib import ExitStack, contextmanager
import json
import math
from pathlib import Path
import time

from .camera_backends import IsaacCameraAdapter, MujocoCameraAdapter
from .manifest import RuntimeManifest


class CaptureClock:
    """Express frames in elapsed simulation seconds without hiding engine drift."""

    def __init__(self):
        self.origin = None
        self.max_drift = None

    def align(self, frames, elapsed):
        if not frames:
            return
        stamp = next(iter(frames.values())).time_s
        if not math.isfinite(stamp) or any(frame.time_s != stamp for frame in frames.values()):
            raise ValueError("Expected finite, synchronized camera timestamps")
        if self.origin is None:
            self.origin = stamp
        relative = stamp - self.origin
        self.max_drift = max(self.max_drift or 0.0, abs(relative - elapsed))
        for frame in frames.values():
            frame.time_s = relative


class Timing:
    """Where the run loop's wall time goes, by section, written as one JSON line per
    `every_s` simulated seconds (cumulative seconds per section, and the window's
    real-time factor). `idle` is the realtime pacing sleep: time the loop had spare."""

    def __init__(self, path, every_s=5.0):
        self.file = open(path, "w", buffering=1) if path else None
        self.every_s = every_s
        self.total = {}
        self.mark = time.perf_counter()
        self.window = (0.0, self.mark, {})

    def lap(self, section):
        now = time.perf_counter()
        self.total[section] = self.total.get(section, 0.0) + now - self.mark
        self.mark = now

    def add(self, section, seconds):
        """Move time already lapped into `inside` out to a finer section."""
        self.total[section] = self.total.get(section, 0.0) + seconds

    def report(self, sim_s, captures):
        if self.file is None or sim_s - self.window[0] < self.every_s:
            return
        sim0, wall0, before = self.window
        now = time.perf_counter()
        spent = {k: round(v - before.get(k, 0.0), 4) for k, v in self.total.items()}
        self.file.write(json.dumps(dict(simulation_s=round(sim_s, 3), captures=captures,
                                        rtf=round((sim_s - sim0) / (now - wall0), 3),
                                        window_wall_s=round(now - wall0, 3), window=spent)) + "\n")
        self.window = (sim_s, now, dict(self.total))

    def close(self):
        if self.file:
            self.file.close()


class FramePusher:
    """Hands camera frames to their SHM publishers on a worker thread, in order, so the
    physics loop does not wait on the publishers. At most a few frames wait; when the
    publishers fall behind, the loop waits for them as before."""

    def __init__(self):
        import queue
        import threading
        from scene_pipeline.rhizome_camera import combo_frame
        self.encode = combo_frame
        self.queue = queue.Queue(maxsize=12)
        self.error = None
        self.thread = threading.Thread(target=self.work, daemon=True)
        self.thread.start()

    def work(self):
        while True:
            item = self.queue.get()
            if item is None:
                return
            writer, rgb, depth_m, capture_ns, prepare = item
            try:
                if self.error is None:
                    if prepare is not None:
                        rgb, depth_m = prepare(rgb, depth_m)
                    writer.push(self.encode(rgb, depth_m, capture_ns))
            except Exception as error:  # surfaced on the loop's next put
                self.error = error

    def put(self, writer, rgb, depth_m, capture_ns, prepare=None):
        """`prepare(rgb, depth_m)` is applied on the worker thread before the frame is sent."""
        if self.error is not None:
            raise self.error
        self.queue.put((writer, rgb, depth_m, capture_ns, prepare))

    def close(self):
        import queue
        try:
            self.queue.put(None, timeout=10)
        except queue.Full as error:
            raise TimeoutError("Timed out stopping the camera publisher") from error
        self.thread.join(10)
        if self.thread.is_alive():
            raise TimeoutError("Timed out draining camera frames")
        if self.error is not None:
            raise self.error


def shift_bodies(stage, paths, offset):
    """Move an assembled robot by `offset` metres before physics starts: every body
    directly under the robot's root is translated alike, so joints keep their pose.
    The edit lives in the open stage only; the scene file is not rewritten."""
    from pxr import Gf, UsdGeom
    depths = [p.count('/') for p in set(paths)]
    for path in sorted(set(paths)):
        if path.count('/') != min(depths):
            continue  # a part carried by one of the bodies
        op = UsdGeom.Xformable(stage.GetPrimAtPath(path)).GetOrderedXformOps()[0]
        if op.GetOpType() != UsdGeom.XformOp.TypeTranslate:
            raise ValueError(f'{path}: expected a translate as its first transform')
        op.Set(op.Get() + type(op.Get())(*offset))


@contextmanager
def open_runtime(manifest, *, motors=False, joint_limits=None, imu=None, duration_s=None):
    """Open a scene in the active engine. Start SimulationApp first for Isaac."""
    from .joints import IsaacJoints, MujocoJoints

    scene = RuntimeManifest.load(manifest)
    config, rig, stage = scene.config, scene.rig, scene.stage
    joints = None
    sensor = None
    backend = config.get("physics_backend", "physx")
    if motors and config["engine"] == "isaac" and not config.get("articulation"):
        raise ValueError("Isaac motor control requires an articulation path")
    with ExitStack() as resources:
        if config['engine'] == 'mujoco':
            from .scene import load_scene
            model, data = load_scene(stage)
            scene.check_step(float(model.opt.timestep))
            if joint_limits:
                from scene_pipeline.rhizome_hardware import set_mujoco_limits
                set_mujoco_limits(model, joint_limits)
            runtime = MujocoCameraAdapter(model, data, rig, class_ids=config.get('class_ids'),
                                          camera_names=config.get('camera_names'),
                                          double_sided=(config.get('render') or {}).get('double_sided', False))
            if motors:
                joints = MujocoJoints(model, data)
            dt = float(model.opt.timestep)
        elif config['engine'] == 'isaac':
            from isaacsim.core.simulation_manager import SimulationManager
            modern = hasattr(SimulationManager, "switch_physics_engine")
            if backend == "newton" and not modern:
                raise RuntimeError("Newton requires an Isaac installation with selectable physics engines")
            if modern:
                from isaacsim.core.experimental.utils.stage import open_stage
                opened, _ = open_stage(str(stage))
            else:
                from isaacsim.core.utils.stage import open_stage
                opened = open_stage(str(stage))
            if not opened:
                raise RuntimeError(f'Isaac could not open {stage}')
            if any(config.get('spawn_offset_m') or ()):
                import omni.usd
                shift_bodies(omni.usd.get_context().get_stage(), config['parents'].values(), config['spawn_offset_m'])
            if joint_limits:
                import omni.usd
                from pxr import UsdPhysics
                stage_usd = omni.usd.get_context().get_stage()
                for name, bounds in joint_limits.items():
                    # Absolute joint prim paths avoid ambiguities across articulations.
                    joint = UsdPhysics.RevoluteJoint.Get(stage_usd, config['joint_paths'][name])
                    if not joint:
                        raise ValueError(f'Expected a revolute joint for {name}')
                    joint.CreateLowerLimitAttr(math.degrees(bounds[0]))
                    joint.CreateUpperLimitAttr(math.degrees(bounds[1]))
            dt = float(config['timestep_s'])
            if modern:
                from .isaac_physics import start
                world, art, sensor = start(config, backend, resources, motors, imu, duration_s)
            else:
                from isaacsim.core.api import World
                from isaacsim.core.prims import SingleArticulation
                world = World(stage_units_in_meters=1., physics_dt=dt, rendering_dt=dt)
                resources.callback(world.clear_instance)
                resources.callback(world.stop)
                art = None
                if motors:
                    art = world.scene.add(SingleArticulation(config['articulation'], name='controlled_robot'))
                if imu:
                    from isaacsim.sensors.physics import IMUSensor
                    sensor = IMUSensor(config['parents'][imu['parent']] + '/AlaminIMU',
                                       name='alamin_imu', frequency=100,
                                       translation=imu.get('translation'))
                    world.scene.add(sensor)
                world.reset()
            if motors:
                joints = IsaacJoints(art, dt, config.get('joints'))
            runtime = IsaacCameraAdapter(world, rig, parents=config.get('parents'),
                                         class_ids=config.get('class_ids'))
        else:
            raise ValueError(f"Unknown engine {config['engine']}")
        runtime.imu_sensor = sensor
        resources.callback(runtime.close)
        yield runtime, joints, dt


def run(args, scene=None):
    scene = scene or RuntimeManifest.load(args.manifest)
    config = scene.config
    adapter = getattr(args, "adapter", None)
    if adapter and args.bridge:
        raise ValueError("Choose one controller, --adapter or --bridge")
    bridge = {}
    if args.bridge:
        from scene_pipeline.rhizome_runtime import bindings_for, connect
        bridge = json.loads(args.bridge.read_text())
        bindings = bindings_for(bridge, config["engine"])
    motors = bool(adapter or bridge.get("motors") or bridge.get("setpoint_profile"))
    with ExitStack() as resources:
        runtime, joints, dt = resources.enter_context(open_runtime(scene, motors=motors,
                                                                joint_limits=bridge.get('joint_limits_rad'), imu=bridge.get('imu'), duration_s=args.seconds))
        if config['engine'] == 'isaac' and (config.get('render') or {}).get('settings'):
            # Again now the stage is open: opening one resets some render settings.
            import carb
            for key, value in config['render']['settings'].items():
                carb.settings.get_settings().set(key, value)
        if args.fps > 1/dt:
            raise ValueError('Capture rate exceeds physics rate')
        rig = runtime.rig
        native = connect(resources, args, config, bridge, bindings, runtime, joints, dt) if args.bridge else None
        before_step = native.before_step if native else None
        streaming = native and native.streaming
        on_frames = None
        if adapter:
            from .adapters import ControllerFactory, load_factory
            factory: ControllerFactory = load_factory(adapter)
            options = json.loads(args.adapter_config.read_text()) if args.adapter_config else {}
            if not isinstance(options, dict):
                raise ValueError("Adapter configuration must be a JSON object")
            ports = factory(joints, rig, options)
            resources.callback(ports.close)
            before_step = ports.before_step
            on_frames = getattr(ports, "on_frames", None)
        archive = None
        if args.archive:
            from scene_pipeline.sensor_archive import RigArchive
            classes = {int(i):v for i,v in config.get('palette',{}).items()}
            archive = resources.enter_context(RigArchive(args.archive, rig, args.fps, classes=classes or None,
                                                         profile=config.get('profile','custom'), source=config['stage']))
            archive.meta.update(engine=config["engine"], manifest_sha256=scene.sha256,
                                stage_sha256=scene.stage_sha256())
        timing = Timing(args.socket_dir.parent / 'timing.jsonl' if args.bridge else None)
        resources.callback(timing.close)
        if hasattr(runtime, 'timing'):
            runtime.timing = timing
        if config.get('fabric_on_capture') and hasattr(getattr(runtime, 'world', None), 'fabric_each_step'):
            runtime.world.fabric_each_step = False
        start = time.monotonic()
        catch_up_s = float(config.get('realtime_catch_up_s', math.inf))
        capture = bool(archive or on_frames or (native and native.publish))
        clock = CaptureClock()
        next_capture = 0
        ticks = math.ceil(args.seconds/dt)
        for tick in range(ticks+1):
            timing.lap('loop')
            if capture and tick == round(next_capture/(dt*args.fps)):
                # Live native nodes timestamp transforms and detections on the host clock.
                # Share one acquisition time across synchronized hardware streams.
                capture_ns = time.time_ns() if streaming else None
                # One rendered subframe per live acquisition. Extra convergence
                # samples are useful for archives, but hold the hardware loop.
                if streaming and not archive and config["engine"] == "isaac" and hasattr(runtime.world, "manager"):
                    frames = runtime.capture(rt_subframes=1)
                else:
                    frames = runtime.capture()
                clock.align(frames, tick * dt)
                if archive:
                    archive.write_frames(frames)
                if on_frames:
                    on_frames(frames)
                timing.lap('camera_frames')
                if native and native.publish:
                    native.publish(frames, capture_ns, tick, next_capture)
                next_capture += 1
                timing.lap('camera_shm_push')
            if tick == ticks:
                break
            if before_step is not None:
                before_step()
            timing.lap('setpoints')
            runtime.step()
            timing.lap('physics_step')
            if native:
                native.after_step(tick, timing)
            if args.realtime:
                # Never faster than real time: a stall longer than the allowance (a slow
                # render, start-up) is dropped, not made up by running the physics fast.
                late = time.monotonic() - (start + (tick+1)*dt)
                if late > catch_up_s:
                    start += late - catch_up_s
                if late < 0:
                    time.sleep(-late)
                timing.lap('idle')
            timing.report((tick+1)*dt, next_capture)
        return dict(engine=config['engine'], steps=ticks, simulated_seconds=ticks*dt,
                    camera_time_origin_s=clock.origin, max_camera_drift_s=clock.max_drift,
                    captures=next_capture, cameras=[c.name for c in rig.cameras])


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('manifest',type=Path)
    parser.add_argument('--seconds', type=float, help='Run duration in seconds (default 1)')
    parser.add_argument('--fps',type=int,default=15)
    parser.add_argument('--archive', type=Path)
    parser.add_argument('--report', type=Path, help='Write the JSON result to a new file, separate from engine logs')
    control = parser.add_mutually_exclusive_group()
    control.add_argument('--compare', type=Path, metavar='TRACE', help='Replay a joint trace and check its position error')
    control.add_argument('--adapter', metavar='MODULE:FACTORY', help='Bind a controller to JointIO and the camera rig')
    parser.add_argument('--adapter-config', type=Path, help='JSON options passed to the controller factory')
    control.add_argument('--bridge',type=Path,help='Rhizome motor bindings and named SHM camera endpoints')
    parser.add_argument('--socket-dir',type=Path,default=Path('/tmp'))
    parser.add_argument('--realtime',action='store_true')
    args = parser.parse_args(argv)
    if args.report and args.report.exists():
        parser.error(f'Report already exists: {args.report}')
    if args.compare and (args.archive or args.realtime or args.seconds is not None):
        parser.error('--compare runs offline for the trace duration without capture')
    if args.seconds is None:
        args.seconds = 1.0
    if args.adapter_config and not args.adapter:
        parser.error('--adapter-config requires --adapter')
    try:
        scene = RuntimeManifest.load(args.manifest)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    manifest = scene.config
    # A manifest may set its own capture rate (frames per simulated second).
    args.fps = int(manifest.get('capture_fps', args.fps))
    if not math.isfinite(args.seconds) or args.seconds <= 0 or args.fps < 1:
        parser.error('Duration and capture rate must be positive')
    app = None
    if manifest['engine'] == 'isaac':
        from isaacsim import SimulationApp
        # The manifest's `render` block: `app` overrides SimulationApp's launch config
        # (renderer, multi_gpu, active_gpu, ...), `settings` are carb settings set once the
        # app is up, before the stage opens.
        render = manifest.get('render') or {}
        app = SimulationApp({'headless':True,'multi_gpu':False,'fast_shutdown':False,'renderer':'RaytracedLighting',
                             'disable_viewport_updates':True, **(render.get('app') or {})})
        if render.get('settings'):
            import carb
            for key, value in render['settings'].items():
                carb.settings.get_settings().set(key, value)
    try:
        if args.compare:
            from .response import compare_file
            result = compare_file(scene, args.compare)
        else:
            result = run(args, scene)
        payload = json.dumps(result, allow_nan=False)
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            with args.report.open("x") as stream:
                stream.write(payload + "\n")
        print(payload, flush=True)
        if result.get("passed") is False:
            raise SystemExit(1)
    except (Exception, SystemExit) as error:
        if app:
            # Fast shutdown can exit from app.close before Python propagates the failure.
            import omni.kit.app
            import traceback
            if not isinstance(error, SystemExit):
                traceback.print_exc()
            omni.kit.app.get_app().post_quit(1)
        raise
    finally:
        if app:
            app.close()


if __name__ == '__main__':
    main()
