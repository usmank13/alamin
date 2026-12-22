#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
station=$(cd "$here/../.." && pwd)
bench=${BENCHMARK_DIR:-$here}
base=$(realpath -m "$1")
shift
mkdir -p "$base/memory"
for seed in "$@"; do
  out="$base/rhizome-node-$seed"
  PYTHONPATH="$bench/.deps" "$station/.venv/bin/python" "$bench/pilot.py" rhizome-node "$seed" "$out" >"$base/sim-$seed.log" 2>&1 &
  sim=$!
  trap 'kill "$sim" 2>/dev/null || true; if [[ -d "$out" ]]; then python3 "$station/alamin/scripts/eval_usage.py" "$out"; fi' EXIT
  for i in {1..100}; do
    [[ -S "$out/bench.sock" ]] && break
    kill -0 "$sim"
    sleep 0.3
  done
  [[ -S "$out/bench.sock" ]]
  PYTHONPATH="$station/alamin/src" "$station/.venv/bin/python" - "$station" "$out" "$here" <<'PY'
import ast,sys
from pathlib import Path
from scene_pipeline.rhizome_agent import stage
station,out,here=map(Path,sys.argv[1:])
stage(station/'rhizome',out,'dual-agent',dict(claude_auth='local_cli',models=dict(claude='sonnet'), enable_default=True))
if (out/"mission.txt").exists(): sys.exit(0)
source=ast.parse((here/'pilot.py').read_text())
task=next(n.value for n in source.body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id',None)=='TASK')
(out/'mission.txt').write_text(ast.literal_eval(task))
PY
  rt="$out/runtime"
  mkdir -p "$rt/claude" "$rt/data/agent/memory"
  memory="$base/memory"
  if [[ "$bench" != "$here" ]]; then memory="$rt/data/agent/memory"; fi
  mounts=()
  for path in /*; do
    case "$path" in /dev|/proc|/etc|/tmp|/data) continue ;; esac
    mounts+=(--ro-bind "$path" "$path")
  done
  for path in /etc/*; do
    [[ "$path" == /etc/aigen ]] || mounts+=(--ro-bind "$path" "$path")
  done
  PYTHONPATH="$station/alamin/scripts:$station/alamin/src:$station/rhizome/src:$station/native-isaac-host312/host/py:$station/agent-sdk312:$station/native-deps/py:$station/agent-native-deps" \
  GST_PLUGIN_PATH="$station/native-deps/gst" AIGEN_CONFIG_PATH="/tmp/conf:$station/rhizome/src" AIGEN_DEVICE=dev_machine AIGEN_HOST_ROVER_ADDRESS=127.0.0.1 CLAUDE_CONFIG_DIR=/tmp/claude OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  bwrap --die-with-parent --unshare-pid --unshare-ipc "${mounts[@]}" --dev-bind /dev /dev --proc /proc --bind "$rt/etc" /etc/aigen --bind "$rt" /tmp --bind "$rt/data" /data --bind "$rt/opt" /opt/aigen --bind "$out" "$out" --bind "$memory" /data/agent/memory --ro-bind "$HOME/.claude/.credentials.json" /tmp/claude/.credentials.json --chdir /tmp /usr/bin/python3.12 -u "$bench/node_eval.py" supervise "$out" >"$out/supervisor.log" 2>&1
  wait "$sim"
  python3 "$station/alamin/scripts/eval_usage.py" "$out"
  trap - EXIT
done
