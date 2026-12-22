#!/usr/bin/env bash
# The dump truck on the Rhizome stack in Isaac Sim: the truck simulator run continuously
# (evals/isaac/haul_stack_boot.py), then the native nodes in their sandbox
# (scripts/haul_isaac_nodes.py), until the episode's `stop` file appears in the run directory.
# Arguments: run directory (short path: Unix sockets), the site directory (holding scene/).
# The truck counterpart of scripts/run_isaac_forest.sh; same environment variables, plus
# HAUL_MISSION_DIR, HAUL_STATION, HAUL_SITE_PACKAGES, HAUL_PHYSICS and ALAMIN_VEHICLE.
set -euo pipefail
out=$(realpath -m "$1")
site=$(realpath "$2")
: "${RHIZOME_ROOT:?}" "${RHIZOME_HOST_BUILD:?}" "${NAV_MODEL:?}" "${ISAAC_PYTHON:?}" "${HAUL_MISSION_DIR:?}"
repo=$(cd "$(dirname "$0")/.." && pwd)
host_py=${RHIZOME_PYTHON:-python3}
export ALAMIN_FOREST_RUN="$out"   # the run directory, under the name the shared node roles read
node_path="$repo/src:$RHIZOME_ROOT/src:$RHIZOME_HOST_BUILD/py:${PYTHONPATH:-}"
mkdir -p "$out"
PYTHONPATH="$node_path" "$host_py" - "$out" "$repo" <<'PY'
import json, os, sys
from pathlib import Path
from scene_pipeline import truck_machine as tm
from scene_pipeline.positioning import settings as positioning_settings
out, repo = map(Path, sys.argv[1:])
vehicle = json.loads((repo / 'src/sim_harness/vehicle_configs' / (os.environ.get('ALAMIN_VEHICLE', 'rivera_adt') + '.json')).read_text())
profile = tm.profile(vehicle)
(out / 'truck_profile.json').write_text(json.dumps(profile, indent=2))
isaac = json.loads(os.environ.get('ALAMIN_ISAAC_PROFILE') or '{}')
# What the simulator's renderer is given (the transit profile's `render` block).
(out / 'render.json').write_text(json.dumps(isaac.get('render') or {}))
cameras = {name.split('_', 1)[1]: c for name, c in profile['cameras'].items()}
positions = [p for p in tm.NAV_POSITIONS if p in cameras]
models = {json.dumps({k: cameras[p][k] for k in ('width', 'height', 'fx', 'fy', 'cx', 'cy')}) for p in positions}
if len(models) != 1:
    raise ValueError('The truck\'s nav cameras must share one pinhole model')
positioning = positioning_settings(**json.loads(os.environ.get('ALAMIN_POSITIONING') or '{"mode": "simulated"}'))
if positioning['mode'] != 'simulated':
    raise ValueError('The truck has no wheel odometry model: positioning must be simulated')
launch = dict(
    rhizome=str(Path(os.environ['RHIZOME_ROOT']).resolve(strict=True)),
    host=str(Path(os.environ['RHIZOME_HOST_BUILD']).resolve(strict=True)),
    nav_model=str(Path(os.environ['NAV_MODEL']).resolve(strict=True)), profile=str(out / 'truck_profile.json'),
    machine='scene_pipeline.truck_machine', nodes_not_run=['local_control'],
    nodes_script=str(repo / 'scripts/haul_isaac_nodes.py'),
    nav_intrinsics=json.loads(models.pop()), nav_cameras={p: cameras[p]['position_m'][2] for p in positions},
    nav_model_config=json.loads(os.environ.get('ALAMIN_FOREST_NAV_CONFIG') or '{}'),
    positioning=positioning, autonomy_drive_topic=tm.AUTONOMY_DRIVE_TOPIC, skid_factor=1.0,
    nav_frame_stale_sec=float(os.environ.get('ALAMIN_NAV_FRAME_STALE_S') or 0.25))
(out / 'launch.json').write_text(json.dumps(launch, indent=2))
PY
nodes="$repo/scripts/haul_isaac_nodes.py"
PYTHONPATH="$node_path" "$host_py" "$nodes" setup
rt="$out/runtime"
(cd "$site" && PYTHONPATH="$repo/scripts:$repo/src" ALAMIN_BACKEND=isaac ALAMIN_VEHICLE="${ALAMIN_VEHICLE:-rivera_adt}" \
  ALAMIN_VEHICLE_CAMERAS=nav_cameras HAUL_RENDER="$(cat "$out/render.json")" OPENBLAS_NUM_THREADS=1 \
  setsid "$ISAAC_PYTHON" -u "$repo/evals/isaac/haul_stack_boot.py" "$out" > "$out/isaac-stack.log" 2>&1) &
sim=$!
trap 'pkill -f "haul_stack_boot.py $out" 2>/dev/null || true; kill "$sim" 2>/dev/null || true' EXIT
for ((i=0; i<${ISAAC_STARTUP_TIMEOUT_S:-420}; i++)); do
  kill -0 "$sim" || exit 1
  [[ -S "$out/ipc/setpoints.sock" && -s "$out/articulation.jsonl" ]] && break
  sleep 1
done
[[ -S "$out/ipc/setpoints.sock" && -s "$out/articulation.jsonl" ]]
export PYTHONPATH="$node_path"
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
