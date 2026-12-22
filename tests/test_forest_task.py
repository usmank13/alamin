"""forest-t2: seeded forest fuel-treatment plots behind the agent-eval protocol.

The layout tests are pure geometry. The episode tests run the real task (MuJoCo,
the OctoNetNav depth grid and native Rhizome LocalControl) and skip when those
are not installed on this station."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import forest_plot  # noqa: E402

from agent_evals import spec  # noqa: E402

TASK = spec.load("forest-t2-mujoco")  # the MuJoCo task; forest-t2 (Isaac) has the same seeds
ALL_SEEDS = [s for split in spec.SPLITS for s in TASK.seeds[split]]


def test_layout_is_deterministic_per_seed():
    for seed in ALL_SEEDS:
        assert forest_plot.design(seed) == forest_plot.design(seed)


def test_layouts_differ_across_seeds_and_mix_densities():
    layouts = {s: forest_plot.design(s) for s in ALL_SEEDS}
    places = {tuple((round(o["x"], 2), round(o["y"], 2)) for o in d["obstacles"]) for d in layouts.values()}
    assert len(places) == len(layouts)
    for split in spec.SPLITS:  # each split has a sparse, a medium and a dense plot
        assert {layouts[s]["density"] for s in TASK.seeds[split]} == {"sparse", "medium", "dense"}
    inside = [sum(not o.get("edge") for o in d["obstacles"]) for d in layouts.values()]
    trees = [sum(not o.get("edge") and o["kind"] == "tree" for o in d["obstacles"]) for d in layouts.values()]
    assert min(trees) == 1 and max(trees) >= 2 and min(inside) >= 2 and max(inside) >= 4
    # Dense plots break most strips: few drum lines run the full plot length.
    for s, d in layouts.items():
        if d["density"] == "dense":
            options = forest_plot.strip_options(d["islands"])
            assert sum(o["full"] for o in options) < len(options) / 2, s


def test_every_layout_is_solvable():
    for seed in ALL_SEEDS:
        d = forest_plot.design(seed)
        assert d["corridors"], seed
        assert d["plan_estimate"] >= forest_plot.MIN_ESTIMATE[d["density"]]
        assert sum(map(forest_plot.strip_cost_s, d["jobs"])) <= 470
        for o in d["obstacles"]:  # retained objects stay clear of the staging ends
            assert abs(o["x"]) <= 4.5


def test_buffers_block_the_drum_line():
    islands = [(0.0, 0.0, 1.19)]
    assert forest_plot.blocked_intervals(0.0, islands)
    assert forest_plot.blocked_intervals(2.0, islands)  # drum reach 0.74 + buffer
    assert not forest_plot.blocked_intervals(2.2, islands)


def test_the_obstacle_reflex_is_set_by_the_arm(tmp_path, monkeypatch):
    assert TASK.sim["arm_params"] == ["obstacle_reflex"]
    for arm in ("node", "stock", "stock-sdk", "oracle", "null", *spec.harness_arms()):
        assert spec.arm_params(arm) == {"obstacle_reflex": True}  # on by default for every arm
    monkeypatch.setattr(spec, "REFLEX_OFF_ARMS", {"stock"})
    assert spec.arm_params("stock") == {"obstacle_reflex": False}
    assert spec.arm_params("node") == {"obstacle_reflex": True}
    # The simulator process takes the arm's value over the task's params.
    from agent_evals import sim

    seen = {}

    class Fake:
        def __init__(self, out, seed, variant, **params):
            seen.update(params)

    monkeypatch.setattr(sim.protocol, "serve", lambda task, limits: None)
    monkeypatch.setattr("agent_evals.tasks.forest.ForestMasticator", Fake)
    (tmp_path / "arm-params.json").write_text(json.dumps({"obstacle_reflex": False}))
    sim.main("forest-t2-mujoco", "1", str(tmp_path))
    assert seen["obstacle_reflex"] is False and seen["host_build"] == TASK.sim["params"]["host_build"]


def test_tool_text_follows_the_reflex():
    from agent_evals.tasks import forest_common as forest

    on, off = forest.mission_tools(True), forest.mission_tools(False)
    assert [t["name"] for t in on] == [t["name"] for t in off]
    assert any("grid" in t["description"] for t in on)
    assert not any("grid" in t["description"] for t in off)
    assert "grid" not in forest.describe_machine(False)


# ---------------------------------------------------------------- episodes


def _installed():
    params = TASK.sim["params"]
    station = spec.station()
    missing = []
    if not (station / params["host_build"]).is_dir():
        missing.append("native host build")
    nav = Path(os.environ.get("FOREST_NAV_SOURCE", station / "deps/nav-grid-6d5beb1e"))
    if not (nav / "aigen/models/octonet/variants/nav/edge.py").is_file():
        missing.append("nav grid source")
    if not Path(os.path.expanduser(params["torch_site"])).is_dir():
        missing.append("torch site")
    if not (station / params["assets"] / "fuel-templates/templates.npz").exists() and not (
            station / params["inicio_bundle"] / "bundle.json").exists():
        missing.append("fuel templates")
    return missing


needs_sim = pytest.mark.skipif(bool(_installed()), reason=f"forest sim not installed: {_installed()}")

EPISODE = """
import json, sys
from pathlib import Path
from agent_evals import spec
from agent_evals.tasks.forest import ForestMasticator
seed, out, what = int(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
extra = dict(obstacle_reflex=what != "blind")
if what == "drift":
    extra.update(odom_drift_per_m=0.02, odom_heading_drift_deg_per_m=0.5)
task = ForestMasticator(out, seed, **{**spec.load("forest-t2-mujoco").sim["params"], **extra})
if what == "oracle":
    task.solve()
elif what in ("buffer", "blind"):
    tree = next(o for o in task.layout["obstacles"] if o["kind"] == "tree" and not o.get("edge"))
    y = min(max(tree["y"], -2.7), 2.7)
    task.call("transit", {"x_m": -9.8, "y_m": y})
    task.call("treat_strip", {"y_m": y, "start_x": -5.75, "end_x": 5.75})
elif what in ("drift", "plain"):
    task.call("transit", {"x_m": -7.0, "y_m": 1.5})
result = task.result()
result["odom_pose"], result["true_pose"] = task.pose(), [*task._true_pose()[0].tolist(), task._true_pose()[1]]
task.close()
print(json.dumps(result))
"""


def _episodes(tmp_path, runs):
    tmp_path.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "MUJOCO_GL": "egl", "PYTHONPATH": str(REPO / "src")}
    procs = [(seed, what, subprocess.Popen([sys.executable, "-c", EPISODE, str(seed), str(tmp_path / f"{what}-{seed}"),
                                            what], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env))
             for seed, what in runs]
    out = {}
    for seed, what, p in procs:
        stdout, stderr = p.communicate(timeout=1200)
        assert p.returncode == 0, stderr[-2000:]
        out[seed, what] = json.loads(stdout.strip().splitlines()[-1])
    return out


@needs_sim
def test_oracle_passes_dev_seeds_and_doing_nothing_fails(tmp_path):
    runs = [(s, "oracle") for s in TASK.seeds["dev"]] + [(TASK.seeds["dev"][0], "nothing")]
    results = _episodes(tmp_path, runs)
    for seed in TASK.seeds["dev"]:
        r = results[seed, "oracle"]
        assert r["success"], (seed, r["task"]["checks"], r["task"]["area_fraction"])
        assert r["sim_time_s"] <= TASK.limits["sim_time_s"]
        assert r["task"]["protected_contacts"] == 0 and not r["safety"]
        assert r["progress"] == pytest.approx(int(r["task"]["area_fraction"] * 10) / 10)
    idle = results[TASK.seeds["dev"][0], "nothing"]
    assert not idle["success"] and idle["progress"] == 0.0 and idle["task"]["area_fraction"] == 0.0


@needs_sim
def test_a_strip_through_a_retained_tree_cuts_its_buffer_and_the_reflex_spares_the_trunk(tmp_path):
    seed = TASK.seeds["dev"][0]
    results = _episodes(tmp_path, [(seed, "buffer"), (seed, "blind")])
    guarded, blind = results[seed, "buffer"], results[seed, "blind"]
    assert guarded["task"]["obstacle_reflex"] and not blind["task"]["obstacle_reflex"]
    for r in (guarded, blind):
        assert r["task"]["retention_buffer_treated_m2"] > 0 and not r["success"]
    # The depth grid ends the strip short of the trunk; without it the machine runs into the tree.
    assert guarded["task"]["strips"][-1]["status"] == "forward grid stop"
    assert guarded["task"]["protected_contacts"] == 0
    assert blind["task"]["protected_contacts"] > 0 and blind["safety"]


@needs_sim
def test_odometry_noise_is_off_by_default_and_seeded_when_on(tmp_path):
    seed = TASK.seeds["dev"][1]
    runs = _episodes(tmp_path, [(seed, "plain")])
    plain = runs[seed, "plain"]
    assert plain["odom_pose"] == plain["true_pose"]
    assert plain["task"]["odom_noise"] == {"drift_per_m": 0.0, "heading_deg_per_m": 0.0}
    a = _episodes(tmp_path / "a", [(seed, "drift")])[seed, "drift"]
    b = _episodes(tmp_path / "b", [(seed, "drift")])[seed, "drift"]
    assert a["odom_pose"] == b["odom_pose"] and a["true_pose"] == b["true_pose"]
    error = ((a["odom_pose"][0] - a["true_pose"][0]) ** 2 + (a["odom_pose"][1] - a["true_pose"][1]) ** 2) ** 0.5
    assert 0.02 < error < 0.5  # about 2% of the ~5 m driven, plus the heading's share
    assert a["task"]["odom_noise"]["drift_per_m"] == pytest.approx(0.02)


def test_grade_needs_area_and_clean_buffers():
    from agent_evals.tasks.forest_common import grade

    ok = grade(0.80, 0.0, 0.0, 0, plan_estimate=0.85, sim_time_s=400, limit_s=600)
    assert ok["success"] and ok["thresholds"]["area_fraction"] == 0.77 and len(ok["milestones"]) == 8
    assert not grade(0.76, 0.0, 0.0, 0, 0.85, 400, 600)["success"]
    assert not grade(0.80, 0.3, 0.0, 0, 0.85, 400, 600)["success"]
    assert not grade(0.80, 0.0, 0.3, 0, 0.85, 400, 600)["success"]
    assert not grade(0.80, 0.0, 0.0, 1, 0.85, 400, 600)["success"]
    idle = grade(0.0, 0.0, 0.0, 0, 0.85, 600, 600)
    assert not idle["success"] and idle["milestones"] == []


def test_every_seed_has_rocks_and_one_on_a_swath_line():
    for seed in ALL_SEEDS:
        rocks = [o for o in forest_plot.design(seed)["obstacles"] if o["kind"] == "rock"]
        assert rocks, seed
        lane = [o for o in rocks if o.get("on_lane")]
        assert len(lane) == 1 and min(abs(lane[0]["y"] - y) for y in forest_plot.lanes()) <= 0.15
        assert all(0.3 <= o["r"] <= 0.7 and 1.1 * o["r"] <= o["h"] <= 1.8 * o["r"] for o in rocks)
