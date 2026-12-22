"""A byte-for-byte TCP bridge between two network namespaces through a Unix socket.

The Isaac rover launcher runs the native stack in a sandbox with its own network
namespace and ai_agent in another on the host's (it needs the model API). On the robot
both are one machine, and the agent reaches map_creation's recorder at 127.0.0.1:8766.
Two halves keep that address: `inner` runs in the stack's namespace and connects each
connection arriving on a Unix socket (in the run directory, which both sandboxes share)
to 127.0.0.1:<port> there; `outer` listens on 127.0.0.1:<port> in the agent's namespace
and passes each connection to that Unix socket. Nothing is parsed or changed.

    python -m scene_pipeline.socket_bridge inner <unix socket> <port>
    python -m scene_pipeline.socket_bridge outer <unix socket> <port>
"""

import os
import socket
import sys
import threading


def _pump(src, dst):
    try:
        while True:
            data = src.recv(65536)
            if not data:
                break
            dst.sendall(data)
    except OSError:
        pass
    finally:
        try:
            dst.shutdown(socket.SHUT_WR)
        except OSError:
            pass


def _join(a, b):
    threads = [threading.Thread(target=_pump, args=(a, b), daemon=True),
               threading.Thread(target=_pump, args=(b, a), daemon=True)]
    for t in threads:
        t.start()

    def close():
        for t in threads:
            t.join()
        a.close()
        b.close()

    threading.Thread(target=close, daemon=True).start()


def _serve(listener, connect):
    while True:
        client, _ = listener.accept()
        try:
            upstream = connect()
        except OSError:
            client.close()  # nothing listening on the far side yet: the caller sees a reset
            continue
        _join(client, upstream)


def inner_listener(path):
    """The stack-side Unix socket (replacing a stale one from an earlier run)."""
    if os.path.exists(path):
        os.unlink(path)
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(path)
    listener.listen(16)
    return listener


def outer_listener(port, host="127.0.0.1"):
    """The agent-side TCP listener. Refuses a port already taken (another episode's
    bridge, or a recorder on this host) rather than sharing it."""
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind((host, port))
    listener.listen(16)
    return listener


def serve_inner(listener, port, host="127.0.0.1"):
    def connect():
        s = socket.create_connection((host, port), timeout=5)
        s.settimeout(None)  # the connect only: a reply may take as long as the server takes
        return s
    _serve(listener, connect)


def serve_outer(listener, path):
    def connect():
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.connect(path)
        return s
    _serve(listener, connect)


def main(argv):
    side, path, port = argv[0], argv[1], int(argv[2])
    if side == "inner":
        serve_inner(inner_listener(path), port)
    elif side == "outer":
        serve_outer(outer_listener(port), path)
    else:
        raise SystemExit("usage: socket_bridge inner|outer <unix socket> <port>")


if __name__ == "__main__":
    main(sys.argv[1:])
