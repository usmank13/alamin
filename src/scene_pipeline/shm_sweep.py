"""Remove GStreamer shmsink segments left in /dev/shm by a simulator that was killed.

A shmsink names its segment `shmpipe.<pid>.<n>` (n space-padded) after the process that
created it and unlinks it on a clean shutdown; a killed simulator leaves it behind,
and thousands of them exhaust memory. A segment is removed only when its owner PID no
longer exists and no live process has it open or mapped (a reader in another PID
namespace, or a PID that was reused, keeps it).

    python -m scene_pipeline.shm_sweep [directory]
"""

import os
import re
import sys
from pathlib import Path

NAME = re.compile(r"^shmpipe\.(\d+)\.\s*\d+$")


def owner(name):
    """The PID in a shmpipe segment's name, or None if it is not one."""
    m = NAME.match(name)
    return int(m.group(1)) if m else None


def stale(names, alive, in_use=frozenset()):
    """The segments to remove: shmpipe names whose owner PID is not in `alive` (a
    callable or a container of PIDs) and that are not in `in_use`."""
    is_alive = alive if callable(alive) else alive.__contains__
    return sorted(n for n in names if owner(n) is not None and not is_alive(owner(n)) and n not in in_use)


def pid_alive(pid):
    return Path(f"/proc/{pid}").exists()


def open_segments(directory="/dev/shm"):
    """Names in `directory` that some process we can inspect has open or mapped."""
    found, prefix = set(), str(directory).rstrip("/") + "/"
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            for fd in (proc / "fd").iterdir():
                target = os.readlink(fd)
                if target.startswith(prefix):
                    found.add(target[len(prefix):].removesuffix(" (deleted)"))
            for line in (proc / "maps").read_text().splitlines():
                path = line.split(None, 5)[5] if len(line.split(None, 5)) == 6 else ""
                if path.startswith(prefix):
                    found.add(path[len(prefix):].removesuffix(" (deleted)"))
        except OSError:
            continue  # gone meanwhile, or not ours to read
    return found


def sweep(directory="/dev/shm"):
    """Remove the stale segments in `directory`; returns their names."""
    directory = Path(directory)
    names = [p.name for p in directory.iterdir() if p.name.startswith("shmpipe.")]
    gone = stale(names, pid_alive, open_segments(directory) if names else set())
    for name in gone:
        try:
            (directory / name).unlink()
        except FileNotFoundError:
            pass
    return gone


if __name__ == "__main__":
    removed = sweep(sys.argv[1] if len(sys.argv) > 1 else "/dev/shm")
    print(f"shm_sweep: removed {len(removed)} stale shmpipe segment(s)")
