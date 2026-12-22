"""Task specifications: `evals/tasks/<id>/task.yaml`.

    id: haul-t1
    family: haul                 # the unit results are grouped and bootstrapped by
    tier: 1                      # 1 regression, 2 discriminating, 3 stretch
    backend: isaac               # isaac | mujoco | python | ai2thor
    embodiment: rivera_adt
    status: v1                   # v1 | scaffold (framework testing only, not reported)
    sim:
      entry: agent_evals.tasks.haul:Haul    # a protocol.SimTask
      params: {...}                         # passed to the task
      pythonpath: [...]                     # extra import roots, relative to the station
      ready_s: 600                          # how long the socket may take to appear
    seeds: {dev: [0, 1, 2], heldout: [100, 101, 102], practice: [200, 201, 202]}
    limits: {sim_time_s: 1200, tool_calls: 120, wall_s: 3600, max_turns: 200}
    node:
      harness_tools: [remember, memory_read, memory_write, run_skill]
      prompt: "..."              # appended to the node's system prompt only
      skill_defaults: {haul-spot: {...}}    # arguments run_skill always passes
      skill_keep: {haul-spot: [edges_m]}    # result vars carried into the next walk
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
# Editable installs use the checkout. Wheels carry the task definitions alongside the package.
DATA = Path(__file__).with_name("data")
if not DATA.is_dir():
    DATA = REPO / "evals"
TASKS = DATA / "tasks"
SUITES = DATA / "suites.yaml"
HARNESS_TOOLS = ["remember", "memory_read", "memory_write", "run_skill"]
# dev: choosing harness changes. heldout: the only seeds reported as results.
# practice: where an agent's memory is written between runs; never a headline number.
SPLITS = ("dev", "heldout", "practice")


def station() -> Path:
    """The workstation directory holding the simulators, native builds and runs."""
    return Path(os.environ.get("AGENT_EVALS_STATION", Path.home() / "construction-sim"))


ARMS = DATA / "arms.yaml"


def keys() -> dict:
    """Keys for the node's optional services, from `<station>/keys/<name>.key`
    (outside every repository): `jev` for the decision model, `gemini` for the
    pointing and description tools. Absent files leave those tools off."""
    found = {name: station() / "keys" / f"{name}.key" for name in ("jev", "gemini")}
    return {name: str(path) for name, path in found.items() if path.is_file()}


def harness_arms() -> dict:
    """Arm name -> the node's `harness:` value, for the arms of evals/arms.yaml."""
    return yaml.safe_load(ARMS.read_text()) or {}


def earlier_visit(run: Path) -> Path | None:
    """The run directory of the trial before this one, same task, arm and seed."""
    head, _, trial = run.name.rpartition("-t")
    return run.with_name(f"{head}-t{int(trial) - 1}") if trial.isdigit() and int(trial) > 0 else None


def visits(arm: str) -> bool:
    """Whether the arm's trials are successive visits to one site, run in order."""
    value = harness_arms().get(arm)
    return isinstance(value, dict) and value.get("memory") == "site"


def harness(value) -> dict:
    """The node's harness switches for a `harness:` value, resolved by the
    Rhizome checkout the episode will run."""
    import importlib.util

    path = rhizome_root() / "src/ai_agent/harness.py"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Set RHIZOME_ROOT to a checkout with ai_agent harness support.")
    module = importlib.util.spec_from_file_location("rhizome_harness", path)
    loaded = importlib.util.module_from_spec(module)
    module.loader.exec_module(loaded)
    resolved = loaded.resolve(value)
    return {**resolved, "name": loaded.name(resolved), "tools": sorted(loaded.tools(resolved))}


# Task parameters the arm sets rather than the task. A task opts in by listing them
# under `sim.arm_params`; `runner.episode` hands the values to its simulator.
#
# obstacle_reflex: the forest carrier's nav-grid guards (forward, reverse and pivot
# stops) and the blocked flags in its tool results. On for every arm; an arm named
# here runs with them off (e.g. {"stock", "stock-sdk"} to give stock Claude only the
# cameras and state).
REFLEX_OFF_ARMS: set[str] = set()


def arm_params(arm: str) -> dict:
    return {"obstacle_reflex": arm not in REFLEX_OFF_ARMS}


def rhizome_root() -> Path:
    if os.environ.get("RHIZOME_ROOT"):
        return Path(os.environ["RHIZOME_ROOT"])
    evals = station() / "worktrees" / "rhizome-evals"
    return evals if evals.is_dir() else station() / "rhizome"


def host_build(default: str = "native-isaac-host312/host") -> Path:
    """The Rhizome host build an episode runs (binaries and pyzome): RHIZOME_HOST_BUILD,
    else `default` under the station. It must be built from `rhizome_root()`'s sources."""
    return Path(os.environ.get("RHIZOME_HOST_BUILD") or station() / default)


@dataclass
class TaskSpec:
    id: str
    family: str
    tier: int
    backend: str
    embodiment: str
    sim: dict
    seeds: dict
    limits: dict = field(default_factory=dict)
    node: dict = field(default_factory=dict)
    status: str = "v1"
    description: str = ""
    measures: dict = field(default_factory=dict)  # label -> dotted key into the task's own score
    path: Path | None = None

    def seed_list(self, which: str) -> list[int]:
        """`dev`, `heldout`, `practice`, or a comma-separated list of seeds."""
        if which in self.seeds:
            return list(self.seeds[which])
        return [int(s) for s in which.split(",")]

    def split(self, seed: int) -> str:
        for name, seeds in self.seeds.items():
            if seed in seeds:
                return name
        return "adhoc"

    def harness_tools(self) -> list[str]:
        return list(self.node.get("harness_tools", HARNESS_TOOLS))


def load(task_id: str) -> TaskSpec:
    path = TASKS / task_id / "task.yaml"
    data = yaml.safe_load(path.read_text())
    if data["id"] != task_id:
        raise ValueError(f"{path}: id {data['id']!r} does not match its directory")
    if data["tier"] not in (1, 2, 3):
        raise ValueError(f"{path}: tier must be 1, 2 or 3")
    seeds = data.get("seeds") or {}
    missing = [name for name in SPLITS if not seeds.get(name)]
    if missing:
        raise ValueError(f"{path}: seeds need the splits {missing}")
    flat = [s for name in SPLITS for s in seeds[name]]
    if len(flat) != len(set(flat)):
        raise ValueError(f"{path}: a seed appears in more than one split")
    params = (data.get("sim") or {}).get("params") or {}
    if params.get("stack"):  # shared stack settings (evals/<stack>), under the task's own params
        data["sim"]["params"] = {**yaml.safe_load((DATA / params["stack"]).read_text()), **params}
    return TaskSpec(path=path.parent, **data)


def all_tasks() -> list[TaskSpec]:
    return [load(p.parent.name) for p in sorted(TASKS.glob("*/task.yaml"))]


def suite(name: str) -> list[TaskSpec]:
    """A named suite from evals/suites.yaml, `all`, or comma-separated task ids."""
    suites = yaml.safe_load(SUITES.read_text()) if SUITES.exists() else {}
    if name in suites:
        return [load(t) for t in suites[name]]
    if name == "all":
        return [t for t in all_tasks() if t.status == "v1"]
    return [load(t) for t in name.split(",")]
