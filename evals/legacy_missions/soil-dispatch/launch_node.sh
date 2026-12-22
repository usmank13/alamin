#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
station=$(cd "$here/../.." && pwd)
out=$1
export MISSION_REPLY_TIMEOUT=2400
export HAUL_FIELD="$station/runs/excavator-bench-scene/scene"
  rt="$out/runtime"
  mkdir -p "$rt/claude" "$rt/data/agent/memory"
  memory="$rt/data/agent/memory"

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
  bwrap --die-with-parent --unshare-pid --unshare-ipc "${mounts[@]}" --dev-bind /dev /dev --proc /proc --bind "$rt/etc" /etc/aigen --bind "$rt" /tmp --bind "$rt/data" /data --bind "$rt/opt" /opt/aigen --bind "$out" "$out" --bind "$memory" /data/agent/memory --ro-bind "$HOME/.claude/.credentials.json" /tmp/claude/.credentials.json --chdir /tmp /usr/bin/python3.12 -u "$here/node_haul.py" supervise "$out" >"$out/supervisor.log" 2>&1
