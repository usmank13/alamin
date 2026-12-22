"""Simulator process for one episode: `python -m agent_evals.sim TASK SEED RUN_DIR [VARIANT]`."""

import importlib
import json
import sys
from pathlib import Path

from . import protocol, spec


def main(task_id: str, seed: str, out: str, variant: str = "default") -> None:
    task_spec = spec.load(task_id)
    for extra in task_spec.sim.get("pythonpath", []):
        sys.path.insert(0, str((spec.station() / extra).resolve()))
    module, cls = task_spec.sim["entry"].split(":")
    params = dict(task_spec.sim.get("params") or {})
    chosen = Path(out) / "arm-params.json"  # written by the runner for the arm (spec.arm_params)
    if chosen.exists():
        params.update(json.loads(chosen.read_text()))
    task = getattr(importlib.import_module(module), cls)(Path(out), int(seed), variant, **params)
    protocol.serve(task, task_spec.limits)


if __name__ == "__main__":
    main(*sys.argv[1:])
