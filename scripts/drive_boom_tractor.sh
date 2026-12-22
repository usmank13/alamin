#!/usr/bin/env bash
# Run the Alamin tractor with Thunder's native Rhizome host build.
set -euo pipefail
cd "$(dirname "$0")/.."
sim_root="$(cd .. && pwd)"
python_bin="${ALAMIN_PYTHON:-$HOME/alamin/.venv/bin/python}"
site_dir="$("$python_bin" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
export PYTHONPATH="$PWD/scripts:$PWD/src:$site_dir:/usr/lib/python3/dist-packages:$sim_root/harness-venv/lib/$(basename "$(dirname "$site_dir")")/site-packages${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$sim_root/deps/root/usr/lib/aarch64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl
output="$(mktemp -d "$sim_root/runs/boom-drive-XXXXXXXX")/session"
printf 'Recording to %s\n' "$output"
exec "$python_bin" scripts/boom_weed_run.py --scene "$sim_root/runs/boom-inicio-field" --robot "$sim_root/runs/boom-tractor/robot-steer-rowcrop" --pass-offset-y 0.381 --output "$output" --seconds "${BOOM_DURATION:-600}" --manual-port "${BOOM_PORT:-8879}" "$@"
