#!/usr/bin/env bash
# The forest carrier on the Rhizome stack in Isaac Sim: the simulator, then the native
# nodes in their sandbox, until the episode's `stop` file appears in the run directory.
# Arguments: run directory (short path: Unix sockets), the stage's Isaac manifest
# (scripts/forest_isaac_stage.py), the carrier's robot_profile.json.
# The forest counterpart of scripts/run_isaac_weeding.sh; same environment variables.
set -euo pipefail
out=$(realpath -m "$1")
scene=$(realpath "$2")
profile=$(realpath "$3")
: "${RHIZOME_ROOT:?}" "${RHIZOME_HOST_BUILD:?}" "${NAV_MODEL:?}" "${ISAAC_PYTHON:?}"
repo=$(cd "$(dirname "$0")/.." && pwd)
host_py=${RHIZOME_PYTHON:-python3}
export ALAMIN_FOREST_RUN="$out"
export PYTHONPATH="$repo/src:$RHIZOME_ROOT/src:$RHIZOME_HOST_BUILD/py:${PYTHONPATH:-}"
mkdir -p "$out"
"$host_py" - "$out" "$scene" "$profile" <<'PY'
import json, os, sys
from pathlib import Path
import yaml
from scene_pipeline import forest_machine as fm
from scene_pipeline.isaac_profile import apply as apply_profile
from scene_pipeline.rhizome_task import Task
from scene_pipeline.wheel_drive import from_rhizome
out, manifest, profile_path = map(Path, sys.argv[1:])
profile = json.loads(profile_path.read_text())
root = Path(os.environ['RHIZOME_ROOT']).resolve(strict=True)
scene = json.loads(manifest.read_text())
scene['stage'] = str((manifest.parent / scene['stage']).resolve(strict=True))
scene['physics_backend'] = 'physx'
field = (manifest.parent / scene['forest']['scene']).resolve(strict=True)
isaac = json.loads(os.environ.get('ALAMIN_ISAAC_PROFILE') or '{}')

def carrier_wheel_drive():
    # drive_control's loop on this machine's drive (scene_pipeline.forest_machine): the
    # references and gains are the ones it sends its motors (scene_pipeline.isaac_drive_bus).
    from robot_description.resolve import resolve
    cad = fm.cad(yaml.safe_load((root / 'src/robot_description/robot_cad.yml').read_text()), profile)
    chassis = json.loads(resolve(cad, yaml.safe_load((root / 'src/base_control/tools.yml').read_text()),
                                 fm.CHASSIS, fm.PAYLOAD).message()['description'])['chassis']
    node = list(yaml.safe_load_all((root / 'src/base_control/drive_control.node.yml').read_text()))[1]
    drive = from_rhizome(chassis['drive']['motor']['config'], nominal_integrator_limit=node['nominal_integrator_limit'],
                         angular_ff_slope=node['angular_ff_slope'])
    for key in ('kp', 'ki', 'max_integrator', 'max_torque', 'angular_ff_torque'):
        drive[key] *= fm.TORQUE_SCALE  # the carrier's drive adapter (forest_machine.TORQUE_SCALE)
    drive.update(commands='motor', effective_radius_m=chassis['wheel']['effective_radius'],
                 trackwidth_m=chassis['drive']['trackwidth'])
    return drive

apply_profile(scene, isaac, carrier_wheel_drive)
drive = scene.get('physics', {}).get('wheel_drive')
if not (isinstance(drive, dict) and drive.get('commands') == 'motor'):
    raise ValueError('The forest stack runs drive_control: isaac.physics.wheel_drive must be rhizome')
(out / 'scene.json').write_text(json.dumps(scene, indent=2))

# The four nav cameras go to nav_model as the robot's do, as RGB-D combo streams, on one
# pinhole model (nav_model's grid takes a single set of intrinsics).
task = Task(root, 'sim-camera-weeding')
combo = task.node('nav_model')['config']['camera']['nav']['combo']
size = combo['resolution']['output']
cameras = {c['name']: c for c in scene['rig']['cameras']}
# ALAMIN_FOREST_NAV_CAMERAS: the positions that feed the grid (default: all four).
positions = [p for p in (os.environ.get('ALAMIN_FOREST_NAV_CAMERAS') or ','.join(fm.NAV_POSITIONS)).split(',') if p]
if set(positions) - set(fm.NAV_POSITIONS):
    raise ValueError(f'Unknown nav camera positions {positions}')
nav = [cameras['nav_' + p] for p in positions]
if any((c['width'], c['height']) != (size['width'], size['height']) for c in nav):
    raise ValueError(f'The nav cameras must render at the stack\'s {size}')
common = fm.common_intrinsics(nav)
model = lambda c: {k: c[k] for k in ('width', 'height', 'fx', 'fy', 'cx', 'cy')}
bridge = dict(
    cameras={c['name']: f"rover/combo/nav/{c['name'].split('_', 1)[1]}/shm" for c in nav},
    camera_resample={c['name']: dict(source=model(c), target=common) for c in nav if model(c) != common},
    # The IMU sits at the robot origin (scene_pipeline.forest_machine: the centre stations' axle).
    setpoint_profile=str(profile_path),
    imu=dict(parent='chassis', endpoint='imu.sock', translation=[fm.origin_x(profile), 0.0, 0.0]),
    forest=dict(field=str(field)), snapshots=True)
(out / 'bridge.json').write_text(json.dumps(bridge, indent=2))
public = json.loads((field / 'mission.json').read_text())
# The machine's positioning (a task's `positioning`, scene_pipeline.positioning): the stack's
# own odometry, or a simulated position fix in plot coordinates.
from scene_pipeline.positioning import settings as positioning_settings
positioning = positioning_settings(**json.loads(os.environ.get('ALAMIN_POSITIONING') or '{"mode": "odometry"}'))
parked = dict(xy=public['spawn']['position_m'], yaw_rad=public['spawn']['yaw_rad'])
if positioning['mode'] == 'simulated':
    # /odom is the robot origin in plot coordinates: the site frame is the odom frame.
    parked = dict(xy=[-fm.origin_x(profile), 0.0], yaw_rad=0.0)
launch = dict(
    rhizome=str(root), host=str(Path(os.environ['RHIZOME_HOST_BUILD']).resolve(strict=True)),
    nav_model=str(Path(os.environ['NAV_MODEL']).resolve(strict=True)), profile=str(profile_path),
    nav_intrinsics=common, nav_cameras={p: cameras['nav_' + p]['position'][2] for p in positions},
    nav_model_config=json.loads(os.environ.get('ALAMIN_FOREST_NAV_CONFIG') or '{}'),
    plot=public['bounds_m'], drum_offset_m=scene['forest']['drum_offset_m'],
    # Where the odom frame's origin lies in plot coordinates (the tool controller's site
    # frame). On odometry alone: where the machine is parked when the work order is given
    # (the work order's own datum, mission.json).
    parked=parked, positioning=positioning,
    clearance_height_m=fm.CLEARANCE_HEIGHT_M, autonomy_drive_topic=fm.AUTONOMY_DRIVE_TOPIC,
    skid_factor=float(os.environ.get('ALAMIN_SKID_FACTOR') or 1.1),
    nav_frame_stale_sec=float(os.environ.get('ALAMIN_NAV_FRAME_STALE_S') or 0.25))
(out / 'launch.json').write_text(json.dumps(launch, indent=2))
PY
nodes="$repo/scripts/forest_isaac_nodes.py"
"$host_py" "$nodes" setup
rt="$out/runtime"
PYTHONPATH="$repo/src" setsid "$ISAAC_PYTHON" -m sim_harness.runtime "$out/scene.json" --bridge "$out/bridge.json" --socket-dir "$out/ipc" --seconds "${ALAMIN_SIM_SECONDS:-900}" --realtime > "$out/isaac-stack.log" 2>&1 &
sim=$!
trap 'kill -- -"$sim" 2>/dev/null || true' EXIT
for ((i=0; i<${ISAAC_STARTUP_TIMEOUT_S:-240}; i++)); do
  kill -0 "$sim" || exit 1
  [[ -S "$out/ipc/setpoints.sock" && -s "$out/articulation.jsonl" ]] && break
  sleep 1
done
[[ -S "$out/ipc/setpoints.sock" && -s "$out/articulation.jsonl" ]]
export AIGEN_HOST_ROVER_ADDRESS=127.0.0.1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
# The sandbox of scripts/run_isaac_weeding.sh: the robot's filesystem layout, a private /data.
mounts=()
for path in /*; do
  case "$path" in /dev|/proc|/etc|/tmp|/data) continue ;; esac
  mounts+=(--ro-bind "$path" "$path")
done
for path in /etc/*; do
  [[ "$path" == /etc/aigen ]] || mounts+=(--ro-bind "$path" "$path")
done
sandbox=(bwrap --die-with-parent --unshare-pid "${mounts[@]}" --dev-bind /dev /dev --proc /proc --bind "$rt/etc" /etc/aigen --bind "$rt" /tmp --bind "$rt/data" /data --bind "$rt/opt" /opt/aigen --bind "$out" "$out")
status=0
"${sandbox[@]}" --unshare-net "$host_py" -u "$nodes" supervise > "$out/native-stack.log" 2>&1 || status=$?
exit "$status"
