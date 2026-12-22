#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
station=$(cd "$here/../.." && pwd)
out=$(realpath -m "$1")
mkdir "$out"
export PYTHONPATH="$station/alamin/scripts:$station/alamin/src:$station/rhizome/src"
export ALAMIN_VEHICLE=rivera_adt ALAMIN_BACKEND=isaac OPENBLAS_NUM_THREADS=1
scene="$station/runs/excavator-bench-scene"
export HAUL_FIELD="$scene/scene"
cd "$scene"
"$station/.venv/bin/python" - "$station" "$out" <<'PY'
from scene_pipeline.rhizome_agent import stage
import json,sys
from pathlib import Path
station,out=map(Path,sys.argv[1:])
stage(station/'rhizome',out,'dual-agent',dict(claude_auth='local_cli',models=dict(claude='sonnet'),enable_default=True))
field=json.loads(Path('scene/field.json').read_text())
x,y=field['pad']; w,h=field['pad_half']
(out/'mission.txt').write_text((station/'missions/soil-dispatch/mixed-mission.txt').read_text().format(pad_x=x,pad_y=y,pad_width=2*w,pad_height=2*h))
PY
LD_PRELOAD="$HOME/isaacsim-6.1/verified/exts/isaacsim.pip.nv/pip_prebundle/nvidia/cuda_runtime/lib/libcudart.so.12" "$station/.venv/bin/python" "$here/truck_socket.py" "$out" &
sim=$!
trap 'kill "$sim" 2>/dev/null || true' EXIT
while [[ ! -S "$out/bench.sock" ]]; do
  kill -0 "$sim"
  sleep 1
done
bash "$here/launch_node.sh" "$out"
wait "$sim"
trap - EXIT
cp -r "$scene/scene" "$out/scene"
cp "$station/runs/rock-haul-hardware/credits.txt" "$out/credits.txt"
cd "$out"
"$station/.venv/bin/python" "$station/alamin/scripts/eval_usage.py" "$out"
"$station/.venv/bin/python" "$here/package_isaac.py"
