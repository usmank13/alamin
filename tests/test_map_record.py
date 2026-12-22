"""map-field-t2's scorer on synthetic recordings (agent_evals.tasks.map_record)."""

import json
import math
from pathlib import Path

import pytest

from agent_evals.tasks.map_record import MapRecord, cleanliness, lane_crossings, lanes, score_map

PITCH = 0.762
# Four crop rows from x = 0 to 10, so three lanes at y = -0.762, 0 and 0.762.
CROP = [{"endpoints_m": [[0.0, y], [10.0, y]]} for y in (-1.5 * PITCH, -0.5 * PITCH, 0.5 * PITCH, 1.5 * PITCH)]
TRUTH = lanes(CROP)
# A saved map's boundary for rows from x = 0 to 10: Rhizome's hull of the rows, 0.1 m out.
FIELD = [[-0.1, -0.862], [10.1, -0.862], [10.1, 0.862], [-0.1, 0.862]]


def row(y, x0=0.0, x1=10.0, step=0.5):
    """A cleanly driven row along y, from x0 to x1 (either way round)."""
    n = max(1, round(abs(x1 - x0) / step))
    return [(x0 + (x1 - x0) * k / n, y) for k in range(n + 1)]


def serpentine(x0=0.0, x1=10.0):
    return [row(y, *((x0, x1) if k % 2 == 0 else (x1, x0))) for k, (y, _, _) in enumerate(TRUTH)]


def test_lanes_lie_between_the_crop_rows():
    assert [round(y, 3) for y, _, _ in TRUTH] == [-0.762, 0.0, 0.762]
    assert all((a, b) == (0.0, 10.0) for _, a, b in TRUTH)


def test_a_clean_correct_map_passes_every_check():
    checks, details = score_map(serpentine(), FIELD, TRUTH)
    assert all(checks.values()), checks
    assert details["lanes_matched"] == 3 and details["rows_extra"] == 0
    assert details["worst_row_end_err_m"] == 0.0 and details["worst_edge_err_m"] == 0.0


def test_rows_cut_short_by_a_short_boundary_fail_ends_and_edges_but_stay_clean():
    short = [[1.9, -0.862], [8.1, -0.862], [8.1, 0.862], [1.9, 0.862]]  # the saved hull of the short rows
    checks, details = score_map(serpentine(2.0, 8.0), short, TRUTH)
    assert not checks["b_row_ends_within_tolerance"] and not checks["c_boundary_edges_within_tolerance"]
    assert checks["a_every_lane_matched_once"] and checks["d_rows_clean"] and checks["e_coverage_all_rows_none_extra"]
    assert details["worst_row_end_err_m"] == 2.0 and details["worst_edge_err_m"] == 2.0


def test_a_row_past_the_crop_end_fails_its_end():
    rows = serpentine()
    rows[0] = row(TRUTH[0][0], 0.0, 11.5)
    checks, details = score_map(rows, FIELD, TRUTH)
    assert not checks["b_row_ends_within_tolerance"] and checks["d_rows_clean"]
    assert details["matches"][0]["end_err_m"] == 1.5


def test_a_doubled_back_row_fails_cleanliness():
    rows = serpentine()
    y = TRUTH[1][0]
    rows[1] = row(y, 10.0, 3.0) + row(y, 3.0, 4.5)[1:] + row(y, 4.5, 0.0)[1:]  # back 1.5 m and on again
    checks, details = score_map(rows, FIELD, TRUTH)
    assert not checks["d_rows_clean"]
    assert details["cleanliness"][1]["backtrack_m"] == 1.5
    assert checks["a_every_lane_matched_once"] and checks["b_row_ends_within_tolerance"]


def test_a_turn_recorded_into_a_row_fails_cleanliness():
    y = TRUTH[0][0]
    hook = row(y) + [(10.0 + 1.5 * math.sin(a / 8 * math.pi), y + 1.5 * (1 - math.cos(a / 8 * math.pi)))
                     for a in range(1, 9)]
    c = cleanliness(hook, 0.1, 0.15)
    assert not c["clean"] and c["excursion_m"] > 1.0


def test_an_extra_row_fails_coverage_and_matching():
    rows = serpentine() + [row(TRUTH[2][0], 3.0, 6.0)]  # the last lane recorded twice
    checks, details = score_map(rows, FIELD, TRUTH)
    assert not checks["e_coverage_all_rows_none_extra"] and not checks["a_every_lane_matched_once"]
    assert details["rows_extra"] == 1 and details["matches"][2]["rows"] == 2
    off = serpentine() + [row(TRUTH[2][0] + PITCH, 0.0, 10.0)]  # a pass outside the crop
    checks, details = score_map(off, FIELD, TRUTH)
    assert not checks["e_coverage_all_rows_none_extra"] and details["rows_extra"] == 1


def test_a_missed_lane_fails_coverage():
    checks, details = score_map(serpentine()[:2], FIELD, TRUTH)
    assert not checks["e_coverage_all_rows_none_extra"] and not checks["a_every_lane_matched_once"]
    assert details["lanes_matched"] == 2


def test_no_rows_fail_every_row_check():
    checks, _ = score_map([], FIELD, TRUTH)
    assert [k for k, v in checks.items() if v] == ["c_boundary_edges_within_tolerance"]


def test_the_boundary_check_allows_for_rhizomes_buffer_and_nothing_more():
    _, details = score_map(serpentine(), FIELD, TRUTH)
    assert details["edges"][0] == {"lane_y": -0.762, "near_err_m": 0.0, "far_err_m": 0.0}
    tight = [[0.0, -0.862], [10.0, -0.862], [10.0, 0.862], [0.0, 0.862]]
    _, details = score_map(serpentine(), tight, TRUTH, {"buffer_m": 0.0})
    assert details["worst_edge_err_m"] == 0.0
    checks, _ = score_map(serpentine(), None, TRUTH)  # no saved boundary
    assert not checks["c_boundary_edges_within_tolerance"]


def test_lane_crossings_of_a_skewed_boundary():
    ring = [[0.0, -2.0], [10.0, -2.0], [12.0, 2.0], [2.0, 2.0]]
    assert lane_crossings(ring, 0.0) == (1.0, 11.0)
    assert lane_crossings(ring, 3.0) is None


class Plot(MapRecord):
    def bundle(self):
        return {"rows": CROP}


def test_the_opened_boundary_is_off_both_ways_by_seed(tmp_path):
    for seed in range(20):
        c = Plot(tmp_path, seed, start={"lane": -1, "ahead_m": -1.0, "xy": [1.0, 0.0]},
                 auto_record={"spacing_m": PITCH, "lines_per_pass": 1}).coarse()
        assert 1.0 <= abs(c["near_m"]) <= 4.0 and 1.0 <= abs(c["far_m"]) <= 4.0
        assert c["near_m"] * c["far_m"] < 0  # one edge short of the crop, the other past it


def test_the_stack_gets_the_opened_boundary_only(tmp_path):
    task = Plot(tmp_path, 0, start={"lane": 0, "ahead_m": -1.0, "xy": [1.0, 0.0]},
                auto_record={"spacing_m": PITCH, "lines_per_pass": 1})
    native = task.describe()["native"]
    c = task.coarse()
    near, far = native["auto_record"]["boundary_map"][0][0], native["auto_record"]["boundary_map"][1][0]
    assert native["field_boundary_m"] == native["auto_record"]["boundary_map"]
    assert (near, far) == (round(0.0 - c["near_m"], 3), round(10.0 + c["far_m"], 3))  # odom: start at x = 0
    assert json.loads(task.solve()) == {"record": True}  # the oracle is the no-agent baseline


def test_a_wide_side_edge_is_on_the_side_the_field_ends(tmp_path):
    for lane, moves in ((-1, max), (1, min)):  # started below the middle, the field ends at the top
        kw = dict(start={"lane": lane, "ahead_m": -1.0, "xy": [1.0, 0.0]},
                  auto_record={"spacing_m": PITCH, "lines_per_pass": 1})
        plain, wide = Plot(tmp_path, 0, **kw), Plot(tmp_path, 0, side_error_passes=1.5, **kw)
        assert "side_m" not in plain.coarse() and wide.coarse()["side_m"] == round(1.5 * PITCH, 3)
        a, b = plain.describe()["native"]["field_boundary_m"], wide.describe()["native"]["field_boundary_m"]
        ys_a, ys_b = sorted({p[1] for p in a}), sorted({p[1] for p in b})
        far = moves(ys_a)
        out = round(far + (1 if moves is max else -1) * 1.5 * PITCH, 3)
        assert [(ya, yb) for ya, yb in zip(ys_a, ys_b) if ya != yb] == [(far, out)]
        assert [p[0] for p in a] == [p[0] for p in b]  # the row-end edges are untouched


def recorded_run(tmp_path, rows_world, boundary_world, start=(0.0, 0.0), ended=True):
    """A run directory as the stack leaves one: the chassis track, the operator's record of
    the recorder's output (odom = world less the start), its events and the transcript."""
    stack = tmp_path / "stack"
    (stack / "recording").mkdir(parents=True)
    (stack / "node-logs").mkdir()
    x0, y0 = start
    track = [dict(time=100.0 + t, wall=1000.0 + t, simulation_s=float(t), xyz=[x0 + 0.3 * t, y0, 0.98],
                  quat_wxyz=[1.0, 0.0, 0.0, 0.0]) for t in range(30)]
    (stack / "articulation.jsonl").write_text("".join(json.dumps(r) + "\n" for r in track))
    odom = lambda pts: [[x - x0, y - y0] for x, y in pts]
    (stack / "recording/recording.json").write_text(json.dumps(dict(
        rows=dict(rows_map=[odom(r) for r in rows_world]), status="ended" if ended else "paused",
        backup_map="map_field_t2_backup.graph.json.tar.gz",
        **(dict(saved_map="map_field_t2.graph.json.tar.gz", saved_boundary_map=[odom(boundary_world)])
           if boundary_world else {}))))
    (stack / "recording/events.jsonl").write_text(
        json.dumps(dict(event="state", wall=1001.0, status="recording", recording_phase="outside")) + "\n")
    # Two takeovers: 1010-1015 (nav_model's turn at 1016) and 1020-1022 (turn at 1022.5).
    evidence = [dict(topic="/nav/source", wall=w, message=dict(requested=s)) for w, s in (
        (1000.5, "NAV_MODEL"), (1010.0, "AGENT"), (1015.0, "NAV_MODEL"), (1020.0, "AGENT"), (1022.0, "NAV_MODEL"))]
    evidence += [dict(topic="/nav/goal", wall=w, message=dict(type=t)) for w, t in (
        (1005.0, "NORMAL"), (1016.0, "TURN"), (1016.5, "TURN"), (1022.5, "TURN"))]
    (stack / "node-logs/evidence.jsonl").write_text("".join(json.dumps(e) + "\n" for e in sorted(evidence, key=lambda e: e["wall"])))
    (stack / "agent-result.json").write_text(json.dumps(dict(entries=[
        dict(role="operator", ts=1000.0, text="map it"), dict(role="agent", ts=1029.0, text="RESULT: completed")])))
    return tmp_path


def test_the_task_scores_the_recorders_output(tmp_path):
    run = recorded_run(tmp_path, serpentine(), FIELD)
    result = Plot(run, 0, start={"lane": 0, "ahead_m": 0.0, "xy": [0.0, 0.0]},
                  auto_record={"spacing_m": PITCH, "lines_per_pass": 1}).score()
    assert result["success"] is True, result["task"]["checks"]
    task = result["task"]
    assert task["stack"]["session_ended"] and task["stack"]["map_written"]
    eff = task["efficiency"]
    assert eff["agent_takeovers"] == 2 and eff["metres_agent"] == pytest.approx(2.1, abs=0.31)
    assert eff["metres_nav_model"] > eff["metres_agent"]
    assert [t["to_turn_s"] for t in eff["per_takeover"]] == [6.0, 2.5]
    assert [t["metres_agent"] for t in eff["per_takeover"]] == pytest.approx([1.5, 0.6], abs=0.01)
    assert task["stack"]["map_saved"] and task["boundary_reason"] is None


def test_the_task_fails_an_unrefined_map_on_ends_and_edges(tmp_path):
    short = [[1.9, -0.862], [8.1, -0.862], [8.1, 0.862], [1.9, 0.862]]
    run = recorded_run(tmp_path, serpentine(2.0, 8.0), short)
    checks = Plot(run, 0, start={"lane": 0, "ahead_m": 0.0, "xy": [0.0, 0.0]},
                  auto_record={"spacing_m": PITCH, "lines_per_pass": 1}).score()["task"]["checks"]
    assert not checks["b_row_ends_within_tolerance"] and not checks["c_boundary_edges_within_tolerance"]
    assert checks["d_rows_clean"] and checks["e_coverage_all_rows_none_extra"]


def test_without_the_saved_map_the_boundary_check_fails_with_its_reason(tmp_path):
    run = recorded_run(tmp_path, serpentine(), None)
    task = Plot(run, 0, start={"lane": 0, "ahead_m": 0.0, "xy": [0.0, 0.0]},
                auto_record={"spacing_m": PITCH, "lines_per_pass": 1}).score()["task"]
    assert not task["checks"]["c_boundary_edges_within_tolerance"]
    assert task["boundary_reason"].startswith("no saved map boundary")
    assert task["checks"]["b_row_ends_within_tolerance"]  # the rows themselves are still scored


def test_a_stub_row_at_the_edge_is_an_extra_row_and_says_so():
    # As seed 0 of the first baseline: the rover rolled back 2 mm over the edge at the turn's
    # start and drove forward out again, and the recorder kept that as a 2-point row.
    y = TRUTH[2][0]
    rows = serpentine() + [[(9.9984, y), (10.0, y)]]
    checks, details = score_map(rows, FIELD, TRUTH)
    assert not checks["e_coverage_all_rows_none_extra"] and details["rows_extra"] == 1
    assert details["extra_rows"] == [{"row": 3, "from": [9.998, 0.762], "to": [10.0, 0.762], "length_m": 0.0016}]


def node_script_function(name):
    """A function out of scripts/isaac_weeding_nodes.py (which starts a stack when imported)."""
    import ast

    source = (Path(__file__).resolve().parents[1] / "scripts/isaac_weeding_nodes.py").read_text()
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == name)
    space = {}
    exec(compile(ast.Module([node], []), "isaac_weeding_nodes.py", "exec"), space)
    return space[name]


def test_the_first_exited_node_is_named_with_its_log_tail(tmp_path):
    import subprocess
    import sys

    first_exit = node_script_function("first_exit")
    alive = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    gone = subprocess.Popen([sys.executable, "-c", "raise SystemExit(3)"])
    gone.wait()
    (tmp_path / "nav_model@0.log").write_text("".join(f"line {k}\n" for k in range(20)))
    try:
        assert first_exit([("odometry", 0, alive)], tmp_path) is None
        found = first_exit([("odometry", 0, alive), ("nav_model", 0, gone)], tmp_path, lines=3)
        assert found == {"name": "nav_model", "device": 0, "exit": 3, "log_tail": ["line 17", "line 18", "line 19"]}
    finally:
        alive.kill()


def test_the_agent_mission_keeps_its_thread_event():
    """`done` is the dispatch thread's Event in agent_mission: no other assignment may shadow it."""
    import ast

    source = (Path(__file__).resolve().parents[1] / "scripts/isaac_weeding_nodes.py").read_text()
    fn = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "agent_mission")
    assigned = [n.lineno for n in ast.walk(fn) if isinstance(n, ast.Name) and n.id == "done" and isinstance(n.ctx, ast.Store)]
    assert len(assigned) == 1


def test_the_wider_field_adds_rows_a_pitch_apart():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "build_map_field", Path(__file__).resolve().parents[1] / "scripts/build_map_field.py")
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    bundle = {"rows": CROP, "instances": [
        {"id": "p0", "position_m": [1.0, -0.5 * PITCH, 0.0], "row_id": "r1"},
        {"id": "p1", "position_m": [2.0, 1.5 * PITCH, 0.0], "row_id": "r3"},
        {"id": "w0", "position_m": [3.0, 1.4 * PITCH, 0.0], "meshes": [{"bounds_m": [[2.9, 1.0, 0.0], [3.1, 1.1, 0.1]]}]}]}
    shift, source, rows, instances = builder.plan(bundle, 2)
    assert shift == pytest.approx(2 * PITCH)
    ys = sorted([r["endpoints_m"][0][1] for r in CROP + rows])
    assert ys == pytest.approx([(k - 1.5) * PITCH for k in range(6)])
    assert [i["copy_of"] for i in instances] == ["p1", "w0"]  # the last two rows' plants and weeds
    assert instances[1]["meshes"][0]["bounds_m"][0][1] == pytest.approx(1.0 + 2 * PITCH)
    assert len(lanes(CROP + rows)) == 5


def test_map_field_t2_runs_on_the_twelve_lane_field():
    from agent_evals import spec

    params = spec.load("map-field-t2").sim["params"]
    assert params["field"] == "runs/gen3-map-field-12" and params["nav_odom_stale_sec"] == 3.0
    bundle = spec.station() / params["field"] / "bundle/bundle.json"
    if not bundle.exists():
        pytest.skip("the built field is not on this machine")
    assert len(lanes(json.loads(bundle.read_text())["rows"])) == 12


def test_each_row_reports_its_farthest_point_from_the_lane_and_where():
    rows = serpentine()
    y = TRUTH[0][0]
    rows[0] = row(y, 0.0, 9.0) + [(9.5, y + 0.12), (10.0, y + 0.25)]  # bent at its end
    _, details = score_map(rows, FIELD, TRUTH)
    m = details["matches"][0]
    assert (m["max_lateral_m"], m["max_lateral_at_m"]) == (0.25, 10.0)
    assert m["excursion_m"] == details["cleanliness"][0]["excursion_m"] and "lateral_m" in m
    assert details["matches"][1]["max_lateral_m"] == 0.0


def test_the_field_counts_as_completed_by_the_recorders_own_next_row_test(tmp_path):
    run = recorded_run(tmp_path, serpentine(), FIELD)
    path = run / "stack/recording/recording.json"
    kept = json.loads(path.read_text())
    params = dict(start={"lane": 0, "ahead_m": 0.0, "xy": [0.0, 0.0]}, auto_record={"spacing_m": PITCH, "lines_per_pass": 1})
    assert Plot(run, 0, **params).score()["task"]["stack"]["field_completed"] is False  # nothing said
    path.write_text(json.dumps({**kept, "field_done": {"next_row_exists": False, "rows": 3}}))
    assert Plot(run, 0, **params).score()["task"]["stack"]["field_completed"] is True
    path.write_text(json.dumps({**kept, "field_done": {"next_row_exists": True, "rows": 3}}))
    assert Plot(run, 0, **params).score()["task"]["stack"]["field_completed"] is False


def test_the_operators_end_of_field_test_is_the_recorders(tmp_path):
    """scripts/isaac_weeding_nodes.py Recording.field_done on Rhizome's own geometry (read only)."""
    import ast
    import os
    import sys

    root = Path(os.environ.get("RHIZOME_ROOT", Path.home() / "construction-sim/worktrees/rhizome-robot")) / "src"
    if not (root / "map_creation/nexus_auto_record_geometry.py").exists():
        pytest.skip("no Rhizome checkout")
    pytest.importorskip("shapely")
    source = (Path(__file__).resolve().parents[1] / "scripts/isaac_weeding_nodes.py").read_text()
    cls = next(n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == "Recording")
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "field_done")
    fn.decorator_list = []
    space = {}
    exec(compile(ast.Module([fn], []), "isaac_weeding_nodes.py", "exec"), space)
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(root))
    try:
        # Rows 0.762 m apart (lat step) running east 10 m (lon), at latitude 40.
        dlat, dlon = 0.762 / 111034.0, 10.0 / 85390.0
        rows = [[[40.0 + k * dlat, -88.0 + (dlon if k % 2 else 0.0)], [40.0 + k * dlat, -88.0 + (0.0 if k % 2 else dlon)]]
                for k in range(3)]
        pad = 0.3 / 111034.0
        ring = [dict(x=40.0 - pad, y=-88.0 - 1e-5), dict(x=40.0 - pad, y=-88.0 + dlon + 1e-5),
                dict(x=40.0 + 2 * dlat + pad, y=-88.0 + dlon + 1e-5), dict(x=40.0 + 2 * dlat + pad, y=-88.0 - 1e-5)]
        settings = {"boundary": [ring], "spacing_m": 0.762, "lines_per_pass": 1}
        assert space["field_done"](rows, settings)["next_row_exists"] is False
        assert space["field_done"](rows[:2], settings)["next_row_exists"] is True
    finally:
        sys.path.remove(str(root))


def test_nav_model_overrides_come_from_the_task_params_only_when_set():
    import ast
    import os

    source = (Path(__file__).resolve().parents[1] / "scripts/isaac_weeding_nodes.py").read_text()
    body = ast.parse(source).body
    keep = [n for n in body if (isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "NAV_MODEL_OVERRIDES" for t in n.targets))
            or (isinstance(n, ast.FunctionDef) and n.name == "nav_model_overrides")]
    space = {}
    exec(compile(ast.Module(keep, []), "isaac_weeding_nodes.py", "exec"), space)
    overrides = space["nav_model_overrides"]
    assert overrides({"ALAMIN_NAV_TURN_BOUNDARY_M": "", "ALAMIN_NAV_ODOM_STALE_S": ""}) == {}  # the robot's values
    assert overrides({"ALAMIN_NAV_TURN_BOUNDARY_M": "1.5", "ALAMIN_NAV_ODOM_STALE_S": "3.0"}) == {
        "turn_boundary_distance_m": 1.5, "odom_stale_sec": 3.0}

    class Field(Plot):
        pass

    params = dict(start={"lane": 0, "ahead_m": 0.0, "xy": [0.0, 0.0]}, auto_record={"spacing_m": PITCH, "lines_per_pass": 1})
    assert Field(Path(os.devnull), 0, **params).describe()["native"]["nav_turn_boundary_distance_m"] is None
    native = Field(Path(os.devnull), 0, nav_turn_boundary_distance_m=1.5, **params).describe()["native"]
    assert native["nav_turn_boundary_distance_m"] == 1.5


def test_the_sim_hitch_tolerance_floors_drive_mux_timeouts_and_is_unset_elsewhere():
    import ast
    import os

    from agent_evals import spec

    source = (Path(__file__).resolve().parents[1] / "scripts/isaac_weeding_nodes.py").read_text()
    fn = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "hitch_tolerant")
    space = {}
    exec(compile(ast.Module([fn], []), "isaac_weeding_nodes.py", "exec"), space)
    invariants = {"physics_0/health@*": 0.5, "local_control/health": 1.0, "iot/health": None, "slow/health": 5}
    assert space["hitch_tolerant"](dict(invariants), 3.0) == {
        "physics_0/health@*": 3.0, "local_control/health": 3.0, "iot/health": None, "slow/health": 5}
    assert space["hitch_tolerant"](dict(invariants), 0.0) == invariants  # unset: unchanged
    assert spec.load("map-field-t2").sim["params"]["sim_hitch_tolerance_s"] == 3.0
    others = [s for s in spec.all_tasks() if s.id != "map-field-t2"]
    assert others and all("sim_hitch_tolerance_s" not in (s.sim.get("params") or {}) for s in others)
    params = dict(start={"lane": 0, "ahead_m": 0.0, "xy": [0.0, 0.0]}, auto_record={"spacing_m": PITCH, "lines_per_pass": 1})
    assert Plot(Path(os.devnull), 0, sim_hitch_tolerance_s=3.0, **params).describe()["native"]["sim_hitch_tolerance_s"] == 3.0


def operator_stop_class():
    import ast
    import time

    source = (Path(__file__).resolve().parents[1] / "scripts/isaac_weeding_nodes.py").read_text()
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == "OperatorStop")
    space = dict(time=time)
    exec(compile(ast.Module([node], []), "isaac_weeding_nodes.py", "exec"), space)
    return space["OperatorStop"]


def test_the_operator_stop_fires_once_in_the_intended_row_and_resumes_after_the_wait():
    now = [100.0]
    stop = operator_stop_class()({"after_rows": 4, "into_row_m": 4.0, "resume_after_s": 20, "message": "Carry on"},
                                 clock=lambda: now[0])
    open4 = {"row_ids": ["a", "b", "c", "d"], "status": "recording", "pause_reason": None}
    assert stop.due(open4, "NAV_MODEL", 3.9) is None                    # not far enough into the row
    assert stop.due({**open4, "row_ids": ["a", "b", "c"]}, "NAV_MODEL", 6.0) is None  # a row too early
    assert stop.due({**open4, "row_ids": list("abcde")}, "NAV_MODEL", 6.0) is None    # past it: never later
    assert stop.due(open4, "AGENT", 4.5) is None                        # the agent drives, not nav_model
    assert stop.due({**open4, "status": "paused", "pause_reason": "agent"}, "NAV_MODEL", 4.5) is None
    assert stop.due(open4, "NAV_MODEL", 4.2) == "stop"
    stop.done("stop")
    assert stop.holding and stop.due(open4, "NAV_MODEL", 4.2) is None
    now[0] += 19.0
    assert stop.due(open4, "NONE", 4.2) is None
    now[0] += 1.0
    assert stop.due(open4, "NONE", 4.2) == "resume"
    stop.done("resume")
    assert not stop.holding and stop.due(open4, "NAV_MODEL", 9.0) is None  # once only


def test_no_operator_stop_unless_the_task_asks():
    stop = operator_stop_class()({})
    assert stop.state == "off" and stop.due({"row_ids": [], "status": "recording"}, "NAV_MODEL", 99.0) is None
