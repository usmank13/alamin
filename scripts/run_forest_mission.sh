#!/usr/bin/env bash
# Run the persistent MuJoCo forest mission using the Rhizome conversation on Thunder.
set -euo pipefail
cd "$(dirname "$0")/.."
station="$(cd .. && pwd)"
out="${1:?pass a fresh output directory}"
shift
export MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1
export PATH="$HOME/.local/bin:$PATH"
export PYTHONPATH="$PWD/scripts:$PWD/src:$HOME/alamin/.venv/lib/python3.12/site-packages:/usr/lib/python3/dist-packages:$station/harness-venv/lib/python3.12/site-packages${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$station/deps/root/usr/lib/aarch64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec "$station/model-env/bin/python" -u scripts/forest_agent.py "$out" "$@"
