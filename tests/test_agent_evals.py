import base64
import json

import pytest

from agent_evals import record, report, runner, spec, trace

JPEG = base64.b64encode(b"\xff\xd8\xff\xd9").decode()


def journal_rows(email="someone@example.com"):
    use = {"input_tokens": 2, "cache_creation_input_tokens": 10, "cache_read_input_tokens": 20, "output_tokens": 5}
    assistant = lambda blocks, mid, req, t: {
        "type": "assistant", "requestId": req, "timestamp": t,
        "message": {"id": mid, "model": "claude-test", "stop_reason": "tool_use", "usage": use, "content": blocks}}
    return [
        {"type": "api-request-shape", "shape": {"system": [{"type": "text", "text": f"prompt for {email}"}],
                                                 "tools": [{"name": "mcp__rover__look"}]}},
        {"type": "user", "message": {"role": "user", "content": "Do the job."}},
        assistant([{"type": "thinking", "thinking": "look first"}], "m1", "r1", "2026-01-01T00:00:01Z"),
        assistant([{"type": "tool_use", "id": "tu1", "name": "mcp__rover__look", "input": {}}], "m1", "r1",
                  "2026-01-01T00:00:01Z"),
        {"type": "user", "timestamp": "2026-01-01T00:00:02Z", "message": {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "tu1", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": JPEG}},
                {"type": "text", "text": f"seen by {email}"}]}]}},
        assistant([{"type": "text", "text": "Done."}], "m2", "r2", "2026-01-01T00:00:03Z"),
        {"type": "cost-state", "totalCostUSD": 0.25, "totalAPIDurationWithoutRetries": 4000,
         "totalToolDuration": 9000, "hasUnknownModelCost": False,
         "modelUsage": {"claude-test": {"inputTokens": 4, "outputTokens": 10, "cacheReadInputTokens": 40,
                                        "cacheCreationInputTokens": 20}}},
    ]


def write_journal(run):
    path = run / "runtime/claude/projects/p/session.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in journal_rows()))
    return path


def test_usage_counts_requests_tokens_and_model_time(tmp_path):
    write_journal(tmp_path)
    use = record.usage(tmp_path)
    assert use["status"] == "complete"
    assert use["main_agent_model_calls"] == 2
    assert use["tokens"] == {"input_uncached": 4, "cache_write": 20, "cache_read": 40, "output": 10}
    assert use["total_tokens"] == 74 and use["estimated_usd"] == 0.25
    assert use["reasoning_s"] == 4.0 and use["tool_s"] == 9.0


def test_usage_without_a_journal_is_unavailable_not_zero(tmp_path):
    use = record.usage(tmp_path)
    assert use["status"] == "unavailable" and use["estimated_usd"] is None and use["total_tokens"] is None


def test_trace_groups_a_model_call_keys_images_and_scrubs_addresses(tmp_path):
    journal = write_journal(tmp_path)
    (tmp_path / "calls.jsonl").write_text(json.dumps({
        "wall_end": 1767225601.5, "sim_time_s": 12.0, "pose": [1, 2, 0], "progress": 0.5, "milestones": ["a"]}) + "\n")
    summary = trace.normalize(journal, tmp_path, {"success": True})
    steps = [json.loads(line) for line in (tmp_path / "trace/steps.jsonl").open()]
    assert summary["steps"] == 2 and summary["images"] == 1
    first = steps[0]
    assert first["input"] == ["Do the job."] and first["thinking"] == ["look first"]
    assert first["tool_calls"][0]["id"] == "tu1"
    assert first["results"][0]["content"][0] == {"type": "image", "file": "images/tu1-0.jpg"}
    assert (tmp_path / "trace/images/tu1-0.jpg").read_bytes() == base64.b64decode(JPEG)
    assert first["state_after"]["progress"] == 0.5
    everything = (tmp_path / "trace/steps.jsonl").read_text() + (tmp_path / "trace/prompt.json").read_text()
    assert "example.com" not in everything and "<email>" in everything
    assert json.loads((tmp_path / "trace/meta.json").read_text())["success"] is True


def test_failure_classes():
    assert record.failure_class(True, None, True) is None
    assert record.failure_class(False, None, True) == "policy"
    assert record.failure_class(False, "RuntimeError: socket", True) == "infrastructure"
    assert record.failure_class(False, "claude sdk error: API Error 529 overloaded", True) == "provider"
    assert record.failure_class(False, None, False) == "infrastructure"


def test_wilson_interval_and_bootstrap():
    assert report.wilson(0, 0) is None
    low, high = report.wilson(3, 3)
    assert 0.4 < low < 0.5 and high == 1.0
    assert report.bootstrap([0.5]) is None
    low, high = report.bootstrap([0.0, 1.0, 0.5, 0.5])
    assert 0.0 <= low < 0.5 < high <= 1.0


@pytest.fixture(scope="module")
def courier_runs(tmp_path_factory):
    out = tmp_path_factory.mktemp("evals")
    runner.matrix([spec.load("courier-t1")], ["oracle", "null"], out, seeds="0,1", echo=lambda line: None)
    return out


def test_oracle_passes_and_null_agent_fails(courier_runs):
    rows = report.load(courier_runs)
    oracle = [r for r in rows if r["arm"] == "oracle"]
    null = [r for r in rows if r["arm"] == "null"]
    assert len(oracle) == len(null) == 2
    assert all(r["success"] and r["progress"] == 1.0 and r["failure_class"] is None for r in oracle)
    assert all(not r["success"] and r["progress"] == 0.0 and r["failure_class"] == "policy" for r in null)
    # The null agent says it finished: that is the miscalibration the record must expose.
    assert all(r["claimed_success"] is True and r["claim_correct"] is False for r in null)
    assert all(r["task"] == "courier-t1" and r["split"] == "dev" for r in rows)


def test_report_counts_and_resume(courier_runs):
    built = report.write(courier_runs, include_scaffold=True)
    assert built["tasks"]["courier-t1/oracle"]["successes"] == 2
    assert built["tasks"]["courier-t1/null"]["claimed_done_but_failed"] == 2
    assert report.build(courier_runs)["episodes"] == 0  # scaffold tasks stay out of the reported suite
    again = runner.matrix([spec.load("courier-t1")], ["oracle", "null"], courier_runs, seeds="0,1",
                          echo=lambda line: None)
    assert again == []  # finished episodes are not run twice


def test_every_task_spec_loads():
    tasks = spec.all_tasks()
    assert tasks and all(t.tier in (1, 2, 3) and t.seeds.get("dev") for t in tasks)
    assert all(not set(t.seeds.get("dev", [])) & set(t.seeds.get("heldout", [])) for t in tasks)
    for t in tasks:  # three disjoint splits, selectable by name
        assert t.seed_list("practice") and t.split(t.seed_list("practice")[0]) == "practice"
        assert len({s for name in spec.SPLITS for s in t.seeds[name]}) == sum(len(t.seeds[n]) for n in spec.SPLITS)


def test_a_task_whose_splits_share_a_seed_does_not_load(tmp_path, monkeypatch):
    task = tmp_path / "bad-t1"
    task.mkdir()
    text = (spec.TASKS / "courier-t1/task.yaml").read_text().replace("id: courier-t1", "id: bad-t1")
    (task / "task.yaml").write_text(text.replace("practice: [200, 201, 202]", "practice: [0, 201, 202]"))
    monkeypatch.setattr(spec, "TASKS", tmp_path)
    with pytest.raises(ValueError, match="more than one split"):
        spec.load("bad-t1")


def test_practice_episodes_stay_out_of_the_headline(tmp_path):
    runner.matrix([spec.load("courier-t1")], ["oracle"], tmp_path, seeds="0,200", echo=lambda line: None)
    built = report.build(tmp_path, include_scaffold=True)
    assert built["splits"] == {"dev": 1, "practice": 1} and built["episodes"] == 1
    assert built["tasks"]["courier-t1/oracle"]["episodes"] == 1
    assert built["tasks"]["courier-t1/oracle"]["splits"] == ["dev"]
    assert built["groups"]["overall/oracle"]["tasks"] == 1
    assert built["practice"]["courier-t1/oracle"]["episodes"] == 1
    text = report.markdown(built)
    assert "Practice seeds (not results)" in text and "1 practice episodes" in text


def native_run(tmp_path, monkeypatch, track, reply, contacts=()):
    """A finished native rover run: a field of two rows, the chassis track and the transcript."""
    monkeypatch.setenv("AGENT_EVALS_STATION", str(tmp_path))
    field = tmp_path / "field/bundle"
    field.mkdir(parents=True, exist_ok=True)
    (field / "bundle.json").write_text(json.dumps({
        "rows": [{"id": "a", "endpoints_m": [[-5.0, -0.4], [5.0, -0.4]]},
                 {"id": "b", "endpoints_m": [[-5.0, 0.4], [5.0, 0.4]]}],
        "instances": [{"category": "weed", "position_m": [-3.0, 0.1, 0.0]}]}))
    run = tmp_path / "run"
    (run / "stack").mkdir(parents=True, exist_ok=True)
    (run / "stack/articulation.jsonl").write_text(
        "".join(json.dumps({"time": t, "xyz": [x, y, 0.9]}) + "\n" for t, x, y in track))
    (run / "stack/blade-contacts.json").write_text(json.dumps([{"category": c} for c in contacts]))
    (run / "stack/agent-result.json").write_text(json.dumps({"entries": [
        {"role": "operator", "ts": 100.0, "text": "go"}, {"role": "agent", "ts": 160.0, "text": reply}]}))
    return run


AT = {"xy": [-4.0, 0.0]}  # where the fixture tracks start


def drive(end, drift=0.0):
    """Start at (-4, 0), reach `end` metres ahead by t=30 and stand until t=40."""
    moving = [(float(t), -4.0 + end * t / 30, drift * t / 30) for t in range(31)]
    return moving + [(30.0 + t, -4.0 + end, drift) for t in range(1, 11)]


@pytest.mark.parametrize("end, drift, reply, passes", [
    (3.0, 0.03, "Covered 3 m.", True),
    (1.2, 0.0, "Covered 3 m.", False),     # stopped short
    (3.0, 0.4, "Covered 3 m.", False),     # left the lane
    (4.5, 0.0, "Covered 3 m.", False),     # overran the stretch
])
def test_weed_pass_scores_the_chassis_track(tmp_path, monkeypatch, end, drift, reply, passes):
    from agent_evals.tasks.rover_native import WeedPass

    run = native_run(tmp_path, monkeypatch, drive(end, drift), reply, contacts=["weed", "crop"])
    result = WeedPass(run, 0, field="field", distance_m=3.0, start=AT).score()
    assert result["success"] is passes
    assert result["task"]["weeds_cut"] == 1 and result["task"]["crops_cut"] == 1


def test_weed_pass_to_the_row_end_takes_its_target_from_the_field(tmp_path, monkeypatch):
    from agent_evals.tasks.rover_native import WeedPass

    run = native_run(tmp_path, monkeypatch, drive(8.5), "At the row end.")
    assert WeedPass(run, 0, field="field", to_row_end=True, start=AT).score()["success"] is True
    run = native_run(tmp_path, monkeypatch, drive(10.5), "At the row end.")  # 1.5 m out of the field
    assert WeedPass(run, 0, field="field", to_row_end=True, start=AT).score()["success"] is False


@pytest.mark.parametrize("rows, passes", [
    ([[[-1, -0.45], [9, -0.35]], [[9.2, 0.4], [-0.8, 0.4]]], True),   # either end first
    ([[[-1, -0.4], [9, -0.4]]], False),                                # a row missed
    ([[[-1, -0.4], [9, -0.4]], [[-1, 0.4], [9, 0.4]], [[-1, 1.2], [9, 1.2]]], False),  # a row invented
    ([[[-1, -0.4], [4, -0.4]], [[-1, 0.4], [9, 0.4]]], False),         # a row cut short
])
def test_map_plot_matches_reported_rows_to_the_field(tmp_path, monkeypatch, rows, passes):
    from agent_evals.tasks.rover_native import MapPlot

    reply = "Mapped the field {braces in prose}.\n" + json.dumps({"rows": rows})
    run = native_run(tmp_path, monkeypatch, drive(5.0), reply)
    assert MapPlot(run, 0, field="field", start=AT).score()["success"] is passes


def test_map_plot_without_rows_in_the_report_fails(tmp_path, monkeypatch):
    from agent_evals.tasks.rover_native import MapPlot

    run = native_run(tmp_path, monkeypatch, drive(5.0), "I mapped two rows.")
    result = MapPlot(run, 0, field="field", start=AT).score()
    assert result["success"] is False and result["task"]["rows_reported"] is None


def test_a_native_mission_may_not_carry_the_nodes_stop_words(tmp_path, monkeypatch):
    native_run(tmp_path, monkeypatch, [], "")
    from agent_evals.tasks.rover_native import DriveAhead

    class Halting(DriveAhead):
        def mission(self):
            return "Drive 2 m and stop."

    with pytest.raises(ValueError, match="stop reflex"):
        Halting(tmp_path, 0).describe()
    import importlib

    for task in spec.all_tasks():
        module, cls = task.sim["entry"].split(":")
        if module == "agent_evals.tasks.rover_native":
            for variant in ("default", "vague", "specific"):
                getattr(importlib.import_module(module), cls)(
                    tmp_path, 0, variant, **dict(task.sim["params"], field="field")).describe()


def test_a_seed_sets_where_a_native_task_starts_and_what_it_asks(tmp_path, monkeypatch, harness_presets):
    from agent_evals.arms import native_rover
    from agent_evals.tasks.rover_native import DriveAhead, WeedPass

    native_run(tmp_path, monkeypatch, drive(3.0), "")
    params = dict(field="field", scene="scene.json", crop_model="model", nav_model="nav", distance_m=3.0,
                  distance_choices_m=[2.5, 3.5])
    first = WeedPass(tmp_path / "run", 0, **params)
    assert first.start["xy"] == [-4.8, 0.0] and first.start["distance_m"] == 3.0  # the scene as built
    assert first.start["spawn_offset_m"] == [0.0, 0.0, 0.0]
    starts = [WeedPass(tmp_path / "run", seed, **params).start for seed in range(1, 12)]
    assert len({(s["lane"], s["ahead_m"]) for s in starts}) > 5
    assert {s["distance_m"] for s in starts} == {2.5, 3.5}
    assert all(abs(s["spawn_offset_m"][1] - 0.8 * s["lane"]) < 1e-6 for s in starts)  # the fixture's row pitch
    assert starts == [WeedPass(tmp_path / "run", seed, **params).start for seed in range(1, 12)]
    task = next(WeedPass(tmp_path / "run", seed, **params) for seed in range(1, 12)
                if WeedPass(tmp_path / "run", seed, **params).start["lane"])
    described = task.describe()
    assert f"{task.start['distance_m']:g} metres" in described["mission"]
    assert described["native"]["spawn_offset_m"] == task.start["spawn_offset_m"]
    env = native_rover.environment("opus", spec.load("weed-pass-t1"), described, "stock", tmp_path / "py.sh")
    assert env["ALAMIN_SPAWN_OFFSET"] == ",".join(str(v) for v in task.start["spawn_offset_m"])
    assert env["ALAMIN_AGENT_MODEL"] == "opus" and env["ALAMIN_AGENT_HARNESS"] == "stock"
    assert DriveAhead(tmp_path / "run", 0).start["distance_m"] == 1.5


def test_a_native_run_is_scored_from_its_seeds_start(tmp_path, monkeypatch):
    from agent_evals.tasks.rover_native import WeedPass

    params = dict(field="field", distance_m=3.0, distance_choices_m=[2.0])
    native_run(tmp_path, monkeypatch, [], "")
    seed = next(s for s in range(1, 30) if WeedPass(tmp_path / "run", s, **params).start["lane"])
    x0, y0 = WeedPass(tmp_path / "run", seed, **params).start["xy"]
    track = [(float(t), x0 + 2.0 * min(t, 30) / 30, y0) for t in range(41)]
    run = native_run(tmp_path, monkeypatch, track, "Covered 2 m.")
    scored = WeedPass(run, seed, **params).score()
    assert scored["success"] is True and scored["task"]["target_m"] == [1.6, 2.4]
    run = native_run(tmp_path, monkeypatch, drive(2.0), "Covered 2 m.")  # the simulator ignored the seed
    with pytest.raises(RuntimeError, match="places it at"):
        WeedPass(run, seed, **params).score()


@pytest.mark.parametrize("reply, outcome", [
    ("Covered 3 m.\nRESULT: completed", "completed"),
    ("Drift was high.\n**RESULT: not completed**", "not_completed"),
    ("RESULT: completed\nOn reflection the arms never moved.\nResult: Not Completed.", "not_completed"),
    ("The result: unclear. I completed most of it.", None),
    ("", None),
])
def test_a_native_reply_carries_the_agents_own_verdict(tmp_path, monkeypatch, reply, outcome):
    from agent_evals.tasks.rover_native import WeedPass

    run = native_run(tmp_path, monkeypatch, drive(1.2), reply)  # stopped short: the mission failed
    task = WeedPass(run, 0, field="field", distance_m=3.0, start=AT)
    assert "RESULT: not completed" in task.describe()["mission"]
    sim = task.result()
    assert (sim["claim"] or {}).get("outcome") == outcome and sim["task"]["start"]["xy"] == [-4.0, 0.0]
    result = record.result(run, sim, {"reply": reply, "error": None, "stop_reason": None}, 1.0, None)
    assert result["claimed_success"] is (None if outcome is None else outcome == "completed")
    assert result["claim_correct"] is (None if outcome is None else outcome == "not_completed")


def test_cache_hit_rate_and_tokens_per_call(tmp_path):
    write_journal(tmp_path)
    use = record.usage(tmp_path)
    assert use["tokens_per_call"] == {"n": 2, "mean": 37.0, "p90": 37, "max": 37}
    assert use["context_tokens_per_call"] == {"n": 2, "mean": 32.0, "p90": 32, "max": 32}
    assert record.cache_hit_rate(use["tokens"]) == 0.625  # 40 read of 4 + 20 + 40 prompt tokens
    assert record.cache_hit_rate({"input_uncached": None, "cache_write": 1, "cache_read": 1}) is None
    assert record.spread(list(range(1, 11))) == {"n": 10, "mean": 5.5, "p90": 9, "max": 10}
    assert record.spread([]) is None
    result = record.result(tmp_path, {"success": True}, {"reply": "", "error": None}, 1.0, 0)
    assert result["metrics"]["cache_hit_rate"] == 0.625 and result["metrics"]["tokens_per_leg"] is None
    row = {**result, "run": "."}
    cell = report.usage_cell([row, row])
    assert cell["cache_hit_rate"] == 0.625 and cell["tokens_per_call_mean"] == 37.0
    assert cell["tokens_per_call_p90"] == 37 and cell["context_tokens_per_call_mean"] == 32.0
    old = {**row, "metrics": {k: v for k, v in result["metrics"].items() if "per_call" not in k}}
    assert report.usage_cell([old])["tokens_per_call_mean"] is None  # nothing recorded, no run to read
    assert report.usage_cell([old], tmp_path)["tokens_per_call_mean"] == 37.0  # read again from the journal


def test_the_served_model_is_checked_against_the_request():
    assert record.model_matches("opus", ["claude-opus-5-5"]) is True
    assert record.model_matches("opus", ["claude-sonnet-5-5"]) is False
    assert record.model_matches("claude-opus-5-5", ["claude-opus-5-5"]) is True
    assert record.model_matches("opus", []) is None


def test_the_spawn_shift_moves_the_robots_bodies_together():
    pxr = pytest.importorskip("pxr")
    from pxr import Gf, Usd, UsdGeom

    from sim_harness.runtime import shift_bodies

    stage = Usd.Stage.CreateInMemory()
    for path, at in (("/World/Robot/chassis", (-4.8, 0, 1)), ("/World/Robot/wheel", (-4.2, 0.7, 0.3)),
                     ("/World/Robot/chassis/bracket", (0.1, 0, 0))):
        UsdGeom.Xform.Define(stage, path).AddTranslateOp().Set(Gf.Vec3d(*at))
    parents = {"chassis": "/World/Robot/chassis", "element/chassis": "/World/Robot/chassis",
               "wheel": "/World/Robot/wheel", "bracket": "/World/Robot/chassis/bracket"}
    shift_bodies(stage, parents.values(), [1.5, -0.76, 0.0])
    at = lambda path: tuple(round(v, 3) for v in UsdGeom.Xformable(stage.GetPrimAtPath(path)).GetOrderedXformOps()[0].Get())
    assert at("/World/Robot/chassis") == (-3.3, -0.76, 1.0) and at("/World/Robot/wheel") == (-2.7, -0.06, 0.3)
    assert at("/World/Robot/chassis/bracket") == (0.1, 0.0, 0.0)  # carried by the chassis, not moved twice


def test_switched_arms_resolve_against_the_rhizome_checkout():
    """Every arm of evals/arms.yaml is a valid harness value, and is in the runner."""
    from agent_evals import runner, spec

    if not (spec.rhizome_root() / "src/ai_agent/harness.py").exists():
        pytest.skip("this Rhizome checkout has no harness switches")
    for name, value in spec.harness_arms().items():
        switches = spec.harness(value)
        assert switches["prompt"] == "stock" and switches["name"] != "stock", name
        assert name in runner.arms()
    assert spec.harness("stock")["tools"] == []
    assert "run_skill" in spec.harness(spec.harness_arms()["authored"])["tools"]


def test_charged_time_runs_the_gap_between_tool_calls(tmp_path):
    import threading
    import time

    from agent_evals import protocol

    class Clock(protocol.SimTask):
        tools = [protocol.tool("look", "Look.")]
        time_convention = "charged"

        def __init__(self, out):
            super().__init__(out, 0)
            self.t = 0.0

        def mission(self):
            return "Look twice."

        def call(self, name, args):
            self.t += 1.0  # each tool takes one simulated second
            return "ok"

        def charge(self, seconds):
            self.t += seconds
            return seconds

        def sim_time(self):
            return self.t

        def score(self):
            return {"success": True, "task": {}}

    task = Clock(tmp_path)
    server = threading.Thread(target=protocol.serve, args=(task, {"sim_time_s": 60}), daemon=True)
    server.start()
    deadline = time.monotonic() + 5
    while not (tmp_path / protocol.SOCKET).exists():
        assert server.is_alive() and time.monotonic() < deadline, "simulator failed to bind its socket"
        time.sleep(0.01)
    protocol.call_tool(tmp_path, "look", {})
    time.sleep(0.4)  # the model deliberating
    protocol.call_tool(tmp_path, "look", {})
    result = protocol.request(tmp_path, "finish", reply="done")
    server.join()
    assert result["time_convention"] == "charged"
    assert 0.35 < result["charged_s"] < 1.0 and result["sim_time_s"] == pytest.approx(2 + result["charged_s"])
    row = {"time_convention": "charged", "charged_s": result["charged_s"],
           "metrics": {"sim_time_s": result["sim_time_s"], "reasoning_s": None}}
    assert report.acting_share([row]) == round(2 / result["sim_time_s"], 3)


def test_a_reply_before_the_mission_is_never_the_answer(tmp_path):
    """A turn the node took before the mission (an enable, say) is not the mission's answer
    or its end; with no reply after the mission there is none."""
    from agent_evals.tasks.rover_native import RoverNative

    (tmp_path / "stack").mkdir()
    task = RoverNative.__new__(RoverNative)
    task.out = tmp_path
    write = lambda entries: (tmp_path / "stack/agent-result.json").write_text(json.dumps({"entries": entries}))
    enabled = dict(role="agent", ts=1.0, text="I'm enabled. What would you like me to do?")
    mission = dict(role="operator", ts=2.0, text="Drive 2 m.")
    write([enabled, mission])
    assert task.reply() == "" and task.mission_window() == (2.0, None)
    write([enabled, mission, dict(role="agent", ts=9.0, text="Done.\nRESULT: completed")])
    assert task.reply() == "Done.\nRESULT: completed" and task.mission_window() == (2.0, 9.0)

def test_mixed_seed_reports_keep_development_and_heldout_separate(courier_runs, monkeypatch):
    rows = report.load(courier_runs)
    rows[0]["split"] = "heldout"
    monkeypatch.setattr(report, "load", lambda out: rows)
    built = report.build(courier_runs, include_scaffold=True)
    assert built["primary_split"] == "heldout"
    assert built["episodes"] == 1
    assert sum(t["episodes"] for t in built["diagnostics"]["dev"].values()) == 3
    assert "Diagnostics (dev)" in report.markdown(built)
