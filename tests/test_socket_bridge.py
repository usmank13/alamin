"""scene_pipeline.socket_bridge: the agent sandbox's 127.0.0.1:8766 reaching map_creation's
recorder in the stack's network namespace. Here both halves run in one process: the
outer TCP listener, the Unix socket between them, and the inner half connecting to
Rhizome's own recorder HTTP server (from RHIZOME_ROOT, never written to)."""

import json
import os
import sys
import threading
import time
import urllib.request
import uuid
from pathlib import Path

import pytest

from scene_pipeline import socket_bridge


def bridge(tmp_path, port):
    """Both halves in threads; returns the outer (agent-side) port."""
    path = str(tmp_path / "bridge.sock")
    inner = socket_bridge.inner_listener(path)
    threading.Thread(target=socket_bridge.serve_inner, args=(inner, port), daemon=True).start()
    outer = socket_bridge.outer_listener(0)
    threading.Thread(target=socket_bridge.serve_outer, args=(outer, path), daemon=True).start()
    return outer.getsockname()[1]


def post(port, data):
    """One recorder request as the page's proxy (debug.map_creation_web.forward) sends it, unsigned."""
    body = json.dumps({"timestamp": time.time(), "nonce": uuid.uuid4().hex, "data": data}).encode()
    request = urllib.request.Request(f"http://127.0.0.1:{port}/v1/recording", data=body,
                                     headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(request, timeout=10) as response:
        return response.status, json.loads(response.read())


@pytest.fixture
def recorder(tmp_path):
    root = Path(os.environ.get("RHIZOME_ROOT", Path.home() / "construction-sim/worktrees/rhizome-robot"))
    if not (root / "src/map_creation/nexus_recording_http.py").exists():
        pytest.skip("no Rhizome checkout with the recorder")
    sys.dont_write_bytecode = True  # nothing written into the checkout
    sys.path.insert(0, str(root / "src"))
    try:
        from map_creation.nexus_auto_record import AutoRecordRuntime
        from map_creation.nexus_recording import Recorder
        from map_creation.nexus_recording_http import make_server
    finally:
        sys.path.remove(str(root / "src"))
    runtime = AutoRecordRuntime(Recorder(str(tmp_path / "recording.sqlite"), "sim-001"),
                                lambda command_id: {"status": "requested"})
    server = make_server(runtime, None, host="127.0.0.1", port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_address[1]
    server.shutdown()


def test_the_agent_side_reaches_the_recorder_through_the_bridge(tmp_path, recorder):
    port = bridge(tmp_path, recorder)
    status, snap = post(port, {"op": "snapshot"})
    assert status == 200 and snap["status"] == "idle"
    ring = [{"x": -88.0 + dx, "y": 40.0 + dy, "z": 0.0} for dx, dy in ((0, 0), (0, 3e-4), (1e-4, 3e-4), (1e-4, 0))]
    status, started = post(port, {"op": "auto_local", "action": "start", "settings": {
        "boundary": [ring], "keepouts": [], "spacing_m": 0.762, "lines_per_pass": 1, "stop_at_boundary": False}})
    assert status == 200 and started["status"] == "recording"
    for _ in range(5):  # one connection per request, several in a row
        assert post(port, {"op": "snapshot"})[1]["session_id"] == started["session_id"]


def test_a_taken_agent_side_port_is_refused():
    first = socket_bridge.outer_listener(0)
    with pytest.raises(OSError):
        socket_bridge.outer_listener(first.getsockname()[1])
    first.close()


def test_nothing_behind_the_bridge_is_a_closed_connection(tmp_path):
    import socket

    free = socket.socket()
    free.bind(("127.0.0.1", 0))
    port = free.getsockname()[1]
    free.close()
    with pytest.raises(OSError):
        post(bridge(tmp_path, port), {"op": "snapshot"})
