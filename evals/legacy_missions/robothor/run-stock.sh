set -eu
here=$(cd "$(dirname "$0")" && pwd)
station=$(cd "$here/../.." && pwd)
base=$(realpath -m "$1")
mkdir -p "$base"
shift
for i in "$@"; do
 out="$base/stock-$i"
 PYTHONPATH="$here/.deps" "$station/.venv/bin/python" "$here/pilot.py" stock "$i" "$out" >"$base/sim-stock-$i.log" 2>&1 &
 sim=$!
 trap 'kill "$sim" 2>/dev/null || true; if [[ -d "$out" ]]; then python3 "$station/alamin/scripts/eval_usage.py" "$out"; fi' EXIT
 for t in {1..180}; do [[ -S "$out/bench.sock" ]] && break; kill -0 "$sim"; sleep 1; done
 "$station/.venv/bin/python" "$here/stock.py" "$out" > "$out/sdk.log" 2>&1
 wait "$sim"
 python3 "$station/alamin/scripts/eval_usage.py" "$out"
 trap - EXIT
done
