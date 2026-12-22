#!/usr/bin/env bash
# Arguments: run directory, Isaac scene manifest, matching field directory.
set -euo pipefail
out=$(realpath -m "$1")
scene=$(realpath "$2")
field=$(realpath "$3")
: "${RHIZOME_ROOT:?}" "${RHIZOME_HOST_BUILD:?}" "${CROP_MODEL:?}" "${NAV_MODEL:?}" "${ISAAC_PYTHON:?}"
repo=$(cd "$(dirname "$0")/.." && pwd)
host_py=${RHIZOME_PYTHON:-python3}
export ALAMIN_WEEDING_RUN="$out"
export PYTHONPATH="$repo/src:$RHIZOME_ROOT/src:$RHIZOME_HOST_BUILD/py:${PYTHONPATH:-}"
"$host_py" -m scene_pipeline.rhizome_camera_rig "$scene" "$field/robot_profile.json" "$RHIZOME_ROOT" "$out" --task sim-camera-weeding
"$host_py" - "$out" "$field" <<'PY'
import json, os, sys
from pathlib import Path
out,field=map(Path,sys.argv[1:])
launch={name:str(Path(os.environ[key]).resolve(strict=True)) for name,key in [('rhizome','RHIZOME_ROOT'),('host','RHIZOME_HOST_BUILD'),('crop_model','CROP_MODEL'),('nav_model','NAV_MODEL')]}
launch['agent_smoke']=os.getenv('ALAMIN_AGENT_SMOKE')=='1'
# A scripted route (agent_evals' oracle arm) drives instead of the agent.
launch['oracle']=bool(os.getenv('ALAMIN_ORACLE_ROUTE'))
# Rhizome's drive_control between /drive and the wheels (a task's `drive_control` param).
launch['drive_control']=os.getenv('ALAMIN_DRIVE_CONTROL')=='1'
# The upper assembly's rest tilt the robot's calibration overlay carries (a task's
# `assembly_tilt_deg` param; isaac_weeding_nodes.calibration_overlay). Unset: CAD.
launch['assembly_tilt_deg']=json.loads(os.getenv('ALAMIN_ASSEMBLY_TILT_DEG') or 'null')
scene=json.loads((out/'scene.json').read_text())
backend=os.environ.get('ALAMIN_ISAAC_PHYSICS',scene.get('physics_backend','physx'))
if backend not in ('physx','newton'):
    raise ValueError(f'Invalid Isaac physics backend {backend!r}')
scene['physics_backend']=backend
offset=[float(v) for v in os.environ.get('ALAMIN_SPAWN_OFFSET','0,0,0').split(',')]
if len(offset)!=3:
    raise ValueError('ALAMIN_SPAWN_OFFSET must be dx,dy,dz in metres')
if any(offset):
    scene['spawn_offset_m']=offset
# The task's simulator profile (a task's `isaac` params; the same for every arm): `physics`
# is sim_harness.isaac_physics.apply_physics' block, `timestep_s` the physics step.
isaac=json.loads(os.environ.get('ALAMIN_ISAAC_PROFILE') or '{}')
def rhizome_wheel_drive():
    # The robot's own drive loop: gains, limits and feed-forward from this Rhizome checkout.
    import yaml
    from scene_pipeline.rhizome_hardware import description as robot_description
    from scene_pipeline.wheel_drive import from_rhizome
    root=Path(launch['rhizome'])
    chassis=json.loads(robot_description(dict(root=str(root),chassis_configuration='gen-3.0',payload_configuration='raptor_4x_30in_gen3')).message()['description'])['chassis']
    motor=chassis['drive']['motor']
    if motor['controller']!='odrive' or motor['config']['bus_voltage']<=28:
        raise ValueError('wheel_drive rhizome: expected the 36 V ODrive drive motor')
    node=list(yaml.safe_load_all((root/'src/base_control/drive_control.node.yml').read_text()))[1]
    drive=from_rhizome(motor['config'],nominal_integrator_limit=node['nominal_integrator_limit'],angular_ff_slope=node['angular_ff_slope'])
    if launch['drive_control']:
        # The wheels take drive_control's own references (scene_pipeline.isaac_drive_bus).
        drive.update(commands='motor',effective_radius_m=chassis['wheel']['effective_radius'],trackwidth_m=chassis['drive']['trackwidth'])
    return drive
# A task's `crop_detections` (model | ground-truth | off). off: crop_ie is replaced by a
# stand-in with no perception (scene_pipeline.crop_standin) and the crop cameras are not
# rendered. ground-truth arrives as ALAMIN_PLANT_OBSERVATIONS=ground-truth (below).
plant=os.environ.get('ALAMIN_PLANT_OBSERVATIONS','rgbd')
crop=os.environ.get('ALAMIN_CROP_DETECTIONS') or ('ground-truth' if plant=='ground-truth' else 'model')
if crop not in ('model','ground-truth','off'):
    raise ValueError('ALAMIN_CROP_DETECTIONS must be model, ground-truth or off')
if (crop=='ground-truth')!=(plant=='ground-truth'):
    raise ValueError('ALAMIN_CROP_DETECTIONS and ALAMIN_PLANT_OBSERVATIONS disagree')
if crop=='off':
    scene['rig']['cameras']=[c for c in scene['rig']['cameras'] if not c['name'].startswith('crop_')]
launch['crop_detections']=crop
# The profile's keys and what each does: scene_pipeline.isaac_profile.
from scene_pipeline.isaac_profile import apply as apply_profile
apply_profile(scene,isaac,rhizome_wheel_drive)
drive=scene.get('physics',{}).get('wheel_drive')
if launch['drive_control'] and not (isinstance(drive,dict) and drive.get('commands')=='motor'):
    raise ValueError('drive_control needs the wheel loop it commands: isaac.physics.wheel_drive rhizome')
(out/'scene.json').write_text(json.dumps(scene,indent=2))
launch['profile']=str(field/'robot_profile.json')
launch['plant_observations']=os.environ.get('ALAMIN_PLANT_OBSERVATIONS','rgbd')
if launch['plant_observations'] not in ('rgbd','ground-truth'):
    raise ValueError('ALAMIN_PLANT_OBSERVATIONS must be rgbd or ground-truth')
(out/'launch.json').write_text(json.dumps(launch,indent=2))
bridge=json.loads((out/'camera-bridge.json').read_text())
bridge['cameras']={name:endpoint for name,endpoint in bridge['cameras'].items() if name in {c['name'] for c in scene['rig']['cameras']}}
from scene_pipeline.rhizome_hardware import description
cad=description(dict(root=launch['rhizome'],chassis_configuration='gen-3.0',payload_configuration='raptor_4x_30in_gen3'))
imu=json.loads(cad.message()['description'])['chassis']['imu']
bridge.update(setpoint_profile=launch['profile'],cut_evaluation_bundle=str(field/'bundle/bundle.json'),
              imu=dict(parent='chassis',endpoint='imu.sock',translation=[imu[k] for k in 'xyz']))
if isaac.get('cut_evaluation') is False:
    # A task that cuts nothing: no blade-contact judge in the simulator's loop
    # (blade-contacts.json is then not written).
    if launch['plant_observations']=='ground-truth':
        raise ValueError('Ground-truth plant observations need the cut evaluation')
    del bridge['cut_evaluation_bundle']
if launch['plant_observations']=='ground-truth':
    from scene_pipeline.rhizome_task import Task
    depth=Task(launch['rhizome'],'sim-camera-weeding').node('crop_ie_0')['config']['camera']['crop']['depth']
    bridge['oracle_depth_m']=[depth[k]/1000 for k in ('min_depth_mm','max_depth_mm')]
(out/'bridge.json').write_text(json.dumps(bridge,indent=2))
PY
nodes="$repo/scripts/isaac_weeding_nodes.py"
"$host_py" "$nodes" setup
rt="$out/runtime"
PYTHONPATH="$repo/src" setsid "$ISAAC_PYTHON" -m sim_harness.runtime "$out/scene.json" --bridge "$out/bridge.json" --socket-dir "$out/ipc" --seconds "${ALAMIN_SIM_SECONDS:-100}" --realtime > "$out/isaac-stack.log" 2>&1 &
sim=$!
trap 'kill -- -"$sim" 2>/dev/null || true' EXIT
for ((i=0; i<${ISAAC_STARTUP_TIMEOUT_S:-180}; i++)); do
  kill -0 "$sim" || exit 1
  [[ -S "$out/ipc/setpoints.sock" && -s "$out/articulation.jsonl" ]] && break
  sleep 1
done
[[ -S "$out/ipc/setpoints.sock" && -s "$out/articulation.jsonl" ]]
export CROP_IE_RUNTIME=torch AIGEN_HOST_ROVER_ADDRESS=127.0.0.1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
# Rebuild the top-level mount table so /data is private even on workstations
# where it is a symlink to a separate drive.
mounts=()
for path in /*; do
  case "$path" in /dev|/proc|/etc|/tmp|/data) continue ;; esac
  mounts+=(--ro-bind "$path" "$path")
done
for path in /etc/*; do
  [[ "$path" == /etc/aigen ]] || mounts+=(--ro-bind "$path" "$path")
done
sandbox=(bwrap --die-with-parent --unshare-pid "${mounts[@]}" --dev-bind /dev /dev --proc /proc --bind "$rt/etc" /etc/aigen --bind "$rt" /tmp --bind "$rt/data" /data --bind "$rt/opt" /opt/aigen --bind "$out" "$out")
if [[ -n ${ALAMIN_AUTO_RECORD:-} && ${ALAMIN_AUTO_RECORD} != "{}" ]]; then
  # map_creation's recorder names its journal after the host and stays dormant unless
  # the name has a robot's shape (<name>-<3 digits>); a workstation's does not.
  sandbox+=(--unshare-uts --hostname sim-001)
fi
if [[ ${ALAMIN_AGENT_SMOKE:-0} == 1 ]]; then
  "${sandbox[@]}" --unshare-net "$host_py" -u "$nodes" supervise > "$out/native-stack.log" 2>&1 &
  stack=$!
  trap 'kill "$stack" ${agent:+"$agent"} 2>/dev/null || true; kill -- -"$sim" 2>/dev/null || true' EXIT
  for i in {1..80}; do
    [[ -S "$out/devices/0/build/host/aigen-proxy-req" ]] && break
    kill -0 "$stack" || exit 1
    sleep 0.25
  done
  if [[ ${ALAMIN_AGENT_AUTH:-api_key} == local_cli ]]; then
    mkdir -p "$rt/claude"
    chmod 700 "$rt/claude"
    export CLAUDE_CONFIG_DIR=/tmp/claude
    sandbox+=(--ro-bind "$HOME/.claude/.credentials.json" /tmp/claude/.credentials.json)
  fi
  if [[ -n ${ALAMIN_AUTO_RECORD:-} && ${ALAMIN_AUTO_RECORD} != "{}" ]]; then
    # The agent's sandbox is on the host network, the stack's has its own: the agent's
    # half of the bridge listens on 127.0.0.1:8766 here and passes each connection to the
    # stack's half (isaac_weeding_nodes recorder_bridge), which connects to map_creation's
    # recorder, so the agent reaches it at the robot's address. A taken port fails the run.
    PYTHONPATH="$repo/src" "$host_py" -u -m scene_pipeline.socket_bridge outer "$out/ipc/recorder-8766.sock" 8766 > "$out/recorder-bridge.log" 2>&1 &
    bridge=$!
    sleep 1
    kill -0 "$bridge" || { cat "$out/recorder-bridge.log"; exit 1; }
    trap 'kill "$stack" ${agent:+"$agent"} "$bridge" 2>/dev/null || true; kill -- -"$sim" 2>/dev/null || true' EXIT
  fi
  "${sandbox[@]}" --chdir "$out/devices/0" --setenv NODE_NAME ai_agent --setenv AIGEN_DEVICE rover --setenv AIGEN_HOST_DEVICE_INDEX 0 --setenv AIGEN_CONFIG_PATH "$out/config-0:/tmp/conf:$RHIZOME_ROOT/src" "$host_py" -P -u "$RHIZOME_ROOT/src/ai_agent/ai_agent.main.py" > "$out/ai-agent.log" 2>&1 &
  agent=$!
  # Stop the node's own process, not its sandbox, so the SDK session closes and
  # records its usage (the node disconnects it on SIGTERM; the CLI then writes its
  # closing cost record); killing the sandbox takes the node down without warning.
  # The node is the Python process running ai_agent.main.py (the sandbox's own
  # processes carry the same path among their arguments).
  descendants() { local c; for c in $(pgrep -P "$1"); do descendants "$c"; echo "$c"; done; }
  stop_node() {
    local node
    node=$(for c in $(descendants "$agent"); do
             tr '\0' ' ' < "/proc/$c/cmdline" 2>/dev/null | grep -Eq '^[^ ]*python[0-9.]* .*ai_agent/ai_agent\.main\.py' && echo "$c"
           done | head -n 1) || true  # the loop's last test fails, and pipefail would end the script
    [[ -n "$node" ]] && kill -TERM "$node" 2>/dev/null || true
    for i in {1..120}; do kill -0 "$agent" 2>/dev/null || break; sleep 0.25; done
  }
  # The operator says when the mission is over and waits for the node to be stopped
  # before it releases the mux (isaac_weeding_nodes.agent_mission).
  (
    while kill -0 "$stack" 2>/dev/null; do
      if [[ -e "$out/mission-done" ]]; then stop_node; touch "$out/node-closed"; break; fi
      sleep 0.25
    done
  ) &
  status=0
  wait "$stack" || status=$?
  stop_node
  exit "$status"
else
  status=0
  "${sandbox[@]}" --unshare-net "$host_py" -u "$nodes" supervise > "$out/native-stack.log" 2>&1 || status=$?
  if [[ -z ${ALAMIN_ORACLE_ROUTE:-} && -s "$out/node-logs/evidence.jsonl" && -s "$out/articulation.jsonl" ]]; then
    "$host_py" -m scene_pipeline.isaac_weeding_result "$out" || status=1
  fi
  exit "$status"
fi
