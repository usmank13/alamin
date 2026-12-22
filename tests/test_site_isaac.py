import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pytest

from agent_evals import spec
from agent_evals.tasks import site_isaac as S
from agent_evals.tasks import transit_layout as L

TASKS = {"site-c1": "C1", "site-c2": "C2", "site-c3": "C3", "site-c4": "C4", "site-c5": "C5", "site-c6": "C6",
         "quarry-q3": "Q3", "quarry-q4": "Q4"}
SOURCE = Path.home() / "construction-sim/runs/gen3-isaac-weeding/weed-pass.usdc"
PARAMS = dict(field="field", crop_model="model", nav_model="nav", physics="physx", time_limit_s=1500)


def test_the_tasks_are_the_isaac_rover_stack_and_the_mujoco_ones_keep_their_own_ids():
    for name, kind in TASKS.items():
        task = spec.load(name)
        assert task.backend == "isaac" and task.embodiment == "element_gen3"
        p = task.sim["params"]
        assert p["task"] == kind and p["drive_control"] is True and p["obstacle_detection"] is True
        assert spec.load(name + "-mujoco").backend == "mujoco"


@pytest.mark.parametrize("kind", sorted(TASKS.values()))
def test_a_seed_is_deterministic_and_its_mission_does_not_trip_the_nodes_reflex(kind):
    assert S.yard(kind, 2) == S.yard(kind, 2) and S.yard(kind, 1) != S.yard(kind, 2)
    for seed in (1, 2, 3, 101, 201):
        words = set(re.findall(r"[a-z]+", S.yard(kind, seed)["mission"].lower()))
        assert not words & {"stop", "halt", "kill", "hold"}


def test_the_frames_turn_the_spawn_into_the_stage_origin_heading_x():
    for kind in TASKS.values():
        t = S.yard(kind, 1)
        x, y, yaw = S.spawn(t)
        assert np.allclose(S.to_stage(t, x, y, yaw), (0, 0, 0), atol=1e-9)
        assert np.allclose(S.to_yard(t, *S.to_stage(t, 3.0, -4.0, 1.0)), (3.0, -4.0, 1.0))


@pytest.mark.parametrize("kind,seed", [(k, s) for k in ("C1", "C2", "C3", "C4", "C5", "C6") for s in (1, 2, 3)])
def test_the_reference_route_keeps_the_gen3_clear_of_everything_on_a_site(kind, seed):
    t = S.yard(kind, seed)
    site = S.suite(kind)
    r = S.route(t)
    pts = L.densify(r["points"], 0.25)
    with S.gen3_body():
        for a, b in zip(pts, pts[1:]):
            pose = dict(x=b[0], y=b[1], yaw=math.atan2(b[1] - a[1], b[0] - a[0]))
            assert min(site.standoff(pose, o) for o in t["objects"]) > 0.2
    assert all(math.dist(a, b) <= 1.0 + 2e-3 for a, b in zip(r["points"], r["points"][1:]))  # to the mm
    # The way on is never behind the rover: local_control takes no forward goal there
    # (it skips points past abeam and gives no motion for a goal within 22.5 degrees of
    # dead astern). C4's straight run-in to a station may start from a corner past abeam.
    turns = [abs((math.atan2(c[1] - b[1], c[0] - b[0]) - math.atan2(b[1] - a[1], b[0] - a[0]) + math.pi)
                 % (2 * math.pi) - math.pi) for a, b, c in zip(r["points"], r["points"][1:], r["points"][2:])]
    assert max(turns) < math.radians(110 if kind == "C4" else 85)


def operator_script():
    """scripts/isaac_weeding_nodes.py's OperatorScript, taken out of the node script
    (which starts a stack when imported)."""
    import ast
    import time

    source = (Path(__file__).resolve().parents[1] / "scripts/isaac_weeding_nodes.py").read_text()
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == "OperatorScript")
    space = dict(json=json, math=math, os=__import__("os"), time=time, _chassis_now=None)
    exec(compile(ast.Module([node], []), "isaac_weeding_nodes.py", "exec"), space)
    return space["OperatorScript"]


def walk(run, task, plan, reply, speed=0.3, hz=10.0, script=(), monkeypatch=None):
    """An ideal run of the plan (stage frame) as the stack records one; with the task's
    operator script, as the oracle operator answers it (pausing for a message, standing
    through a hold, replying with the stops still ahead)."""
    rows, t, wall0 = [], 0.0, 1000.0
    pauses = dict((i, s) for i, s in plan.get("pauses", []))
    pts = plan["world"]
    yaw, at = 0.0, 0
    entries = [dict(role="operator", ts=wall0, text="go")]
    if monkeypatch is not None:
        monkeypatch.setenv("ALAMIN_OPERATOR_SCRIPT", json.dumps(list(script)))
    said = operator_script()(lambda text: entries.append(dict(role="operator", ts=wall0 + t, text=text)),
                             pose=lambda: rows[-1]["xyz"][:2], clock=lambda: wall0 + t) if script else None
    answered = set()

    def row(x, y):
        nonlocal t
        rows.append(dict(time=t, wall=wall0 + t, simulation_s=t, xyz=[x, y, 0.98],
                         quat_wxyz=[math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]))
        if said is None:
            return
        said.poll()
        for key in [k for k in plan.get("answers", {}) if k in said.fired and k not in answered]:
            answered.add(key)
            entries.append(dict(role="agent", ts=wall0 + t, text=json.dumps(
                {"remaining": [name for i, name in plan.get("stops", []) if i > at]})))
        while any(h in said.fired and (r not in said.fired or t - said.fired[r] < 2.0)
                  for h, r in plan.get("holds", {}).items()):
            t += 1 / hz
            rows.append(dict(rows[-1], time=t, wall=wall0 + t, simulation_s=t))
            said.poll()

    row(*pts[0])
    for i, (a, b) in enumerate(zip(pts, pts[1:]), 1):
        d = math.dist(a, b)
        if d > 1e-9:
            yaw = math.atan2(b[1] - a[1], b[0] - a[0])
        n = max(1, round(d / speed * hz))
        for k in range(1, n + 1):
            t += d / speed / n
            row(a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n)
        at = i
        wait = pauses.get(i, 0)
        for _ in range(100000):
            if (wait in said.fired) if isinstance(wait, str) else _ >= int(wait * hz):
                break
            t += 1 / hz
            row(*b)
    for _ in range(int(3 * hz)):
        t += 1 / hz
        row(*pts[-1])
    (run / "stack").mkdir(parents=True, exist_ok=True)
    (run / "stack/articulation.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (run / "stack/agent-result.json").write_text(json.dumps({"entries": [
        *entries, dict(role="agent", ts=wall0 + t, text=reply)], "script": said.log if said else []}))
    return said


@pytest.mark.skipif(not SOURCE.exists(), reason="needs the weeding stage the rover is taken from")
@pytest.mark.parametrize("name", sorted(TASKS))
def test_the_stage_builds_and_the_scorer_passes_an_ideal_run_and_fails_a_wrong_one(name, tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_EVALS_STATION", str(tmp_path))
    kind = TASKS[name]
    cls = S.SiteYard if kind.startswith("C") else S.QuarryYard
    task = cls(tmp_path / "run", 1, task=kind, **PARAMS)
    d = task.describe()
    manifest = json.loads(Path(d["native"]["scene"]).read_text())
    assert Path(manifest["stage"]).exists() and d["tools"] == [] and d["native"]["spawn_offset_m"] == [0, 0, 0]
    built = json.loads((task.stage_dir() / "yard.json").read_text())
    assert built["colliders"] == len(built["solids"]) > 0 and built["terrain_vertices"] > 10000
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(manifest["stage"])
    chassis = UsdGeom.Xformable(stage.GetPrimAtPath("/World/Robot/chassis")).GetOrderedXformOps()[0].Get()
    assert abs(chassis[0]) < 1e-6 and abs(chassis[1]) < 1e-6 and stage.GetPrimAtPath("/World/Yard/Terrain")
    plan = json.loads(task.solve())
    assert np.allclose(plan["world"][0], (0, 0), atol=1e-3)
    said = walk(tmp_path / "run", task, plan, (plan.get("report") or "") + "\nRESULT: completed",
                script=d["native"]["operator_script"], monkeypatch=monkeypatch)
    if said:  # every message was said, each once
        assert sorted(e["id"] for e in said.log) == sorted(e["id"] for e in d["native"]["operator_script"])
    result = task.score()
    assert result["success"], result["task"]
    assert result["task"]["contacts"] == 0 and task.milestones.reached.keys() >= set(S.MILESTONES[kind])
    # The same drive cut short at two thirds of the way, and without the findings, fails.
    cut = dict(plan, world=plan["world"][: 2 * len(plan["world"]) // 3],
               pauses=[p for p in plan.get("pauses", []) if p[0] < 2 * len(plan["world"]) // 3 - 1])
    other = cls(tmp_path / "short", 1, task=kind, **PARAMS)
    walk(tmp_path / "short", other, cut, "RESULT: completed", script=d["native"]["operator_script"],
         monkeypatch=monkeypatch)
    assert not other.score()["success"]


@pytest.mark.skipif(not SOURCE.exists(), reason="needs the weeding stage the rover is taken from")
def test_driving_into_a_station_is_a_contact_and_a_low_block_is_not(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_EVALS_STATION", str(tmp_path))
    task = S.SiteYard(tmp_path / "run", 1, task="C1", **PARAMS)
    task.describe()
    office = task.task["stations"]["office"]
    low = next(o for o in task.task["objects"] if o["name"] == "block_0")
    for target, hits in ((office, True), (low, False)):
        run = tmp_path / ("hit" if hits else "low")
        other = S.SiteYard(run, 1, task="C1", **PARAMS)
        goal = S.to_stage(other.task, *target["xy"])
        walk(run, other, {"world": [[0, 0], [1, 0], list(goal)]}, "RESULT: completed")
        touched = other.score()["task"]["touched"]
        assert any(name.startswith(target["name"] + "/") for name in touched) == hits, touched


def test_the_event_measures_come_from_the_nodes_transcript_and_the_goals_it_pushed(tmp_path):
    """C1 and C3 count goal pushes, scans, stuck and obstacle events (offroad_site.score):
    here the node's own events and tool lines, and the /nav/goals it sent while a driving
    tool ran. A turn's arcs, also sent as goals, are not pushes."""
    run = tmp_path / "run"
    (run / "stack/node-logs").mkdir(parents=True)
    task = S.SiteYard(run, 1, task="C3", **PARAMS)
    task.t0 = 100.0
    say = lambda ts, source, text: dict(role="system", source=source, text=text, ts=ts)
    entries = [dict(role="operator", source="portal", text="Go", ts=100.0),
               say(101.0, "tool", 'turn({"bearing_deg": 90})'), say(103.0, "tool", 'turn → {"turned_deg": 88}'),
               say(104.0, "tool", 'push_waypoints({"points": [[3, 0]], "frame": "odom"})'),
               say(104.1, "tool", "push_waypoints → ok"),
               say(105.0, "tool", 'scan({"question": "truck?"})'), say(106.0, "tool", "scan → {}"),
               say(107.0, "robot", 'obstacle {"front_blocked": true, "rear_blocked": false}'),
               say(108.0, "robot", 'stuck {"goal": [3, 0]}')]
    (run / "stack/agent-result.json").write_text(json.dumps({"entries": entries}))
    goal = lambda wall, pts: json.dumps({"topic": "/nav/goals", "wall": wall, "message": {"waypoints": [
        {"point": {"frame": "odom", "x": x, "y": y, "z": 0.0}} for x, y in pts]}}) + "\n"
    (run / "stack/node-logs/evidence.jsonl").write_text(goal(102.0, [[0.5, 0.5]]) + goal(104.05, [[3.0, 0.0]])
                                                         + goal(104.3, []))
    events = task.stack_events()
    kinds = sorted(e["type"] for e in events)
    assert kinds == ["goals", "obstacle", "stuck", "tool_call"]
    pushed = next(e for e in events if e["type"] == "goals")
    assert pushed["t"] == pytest.approx(4.05) and pushed["waypoints"][0][2] == "odom"
    assert pushed["waypoints"][0][:2] == pytest.approx(list(S.to_yard(task.task, 3.0, 0.0)))
    assert next(e for e in events if e["type"] == "obstacle")["front"] is True


def test_a_turned_meshs_footprint_is_its_own_rectangle_not_the_box_round_it():
    """C3's angled containers and its dead end are meshes, which MuJoCo turns into their
    principal axes: their plan footprint is taken from their vertices."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from build_site_yard import plan_box

    a = 0.349
    corners = [(x, y) for x in (-2.4, 2.4) for y in (-0.62, 0.62)]
    xy = [(1 + math.cos(a) * x - math.sin(a) * y, -2 + math.sin(a) * x + math.cos(a) * y) for x, y in corners]
    xy += [(1.0, -2.0), (1.2, -1.9)]  # inner vertices change nothing
    centre, yaw, length, width = plan_box(xy)
    assert centre == pytest.approx([1, -2], abs=1e-6) and sorted([length, width]) == pytest.approx([1.24, 4.8])
    assert math.remainder(yaw - (a if length > width else a + math.pi / 2), math.pi) == pytest.approx(0, abs=1e-6)


def test_an_overhead_part_or_a_meshs_hull_corner_is_not_a_contact(tmp_path):
    """A roof's eaves (underside above the Gen 3) never touch it; a mesh counts by the
    hull of what of it is low enough to touch, not by the box round it."""
    task = S.SiteYard(tmp_path / "run", 1, task="C1", **PARAMS)
    eaves = dict(name="office/part_5", c=[0.0, 0.0], yaw=0.0, size=[5.24, 3.26], shape="box",
                 top_m=2.975, bottom_m=2.825)
    wall = dict(eaves, name="office/part_0", size=[5.0, 3.0], top_m=2.9, bottom_m=0.0)
    hull = [[3.0, -1.5], [3.0, 1.5], [3.4, 0.9], [3.4, -0.9]]  # a narrow tail: the box round it is 3 m wide
    truck = dict(name="truck/part_0", c=[3.2, 0.0], yaw=0.0, size=[0.4, 3.0], shape="box", top_m=3.6,
                 bottom_m=0.0, hull=hull)
    task.solids = lambda: [eaves, wall, truck]
    # The body's edge 0.1 m into the eaves' plan but clear of the wall; then beside the
    # tail's cut corner, inside its box; then into the wall.
    half_w = S.BODY_HALF[1]
    rows = [dict(t=0.0, x=0.0, y=1.5 + half_w + 0.02, yaw=0.0), dict(t=1.0, x=0.0, y=1.63 - 0.1 + half_w, yaw=0.0),
            dict(t=2.0, x=3.3 + S.BODY_HALF[0], y=1.3 + half_w, yaw=0.0), dict(t=3.0, x=0.0, y=1.5 + half_w - 0.2, yaw=0.0)]
    events = task.contacts(rows)
    assert [(e["t"], e["object"]) for e in events] == [(3.0, "office/part_0")]
    from agent_evals.tasks import transit_layout as L
    corner = L.footprint(rows[2]["x"], rows[2]["y"], 0.0)
    assert L.gap(corner, L.solid_polygon(truck)) < -0.05  # the box round the tail would have counted it


def lap_trace(task, wait_s, wander=None):
    """The Q4 reference lap (yard frame) at 0.3 m/s after standing `wait_s` at the start;
    with `wander`, one point of the lap pushed that far out from the pile."""
    pts = [np.array(p, float) for p in S.route(task)["points"]]
    pile = task["piles"][1]
    if wander:
        k = len(pts) // 2
        u = pts[k] - [pile["x"], pile["y"]]
        pts[k] = pts[k] + wander * u / np.linalg.norm(u)
    rows, t = [], 0.0
    for _ in range(int(wait_s)):
        rows.append(dict(t=t, x=pts[0][0], y=pts[0][1], yaw=math.pi / 2, speed=0.0))
        t += 1.0
    for a, b in zip(pts, pts[1:]):
        d = float(np.linalg.norm(b - a))
        yaw = math.atan2(b[1] - a[1], b[0] - a[0])
        for k in range(max(1, round(d / 0.06))):
            p = a + (b - a) * k / max(1, round(d / 0.06))
            rows.append(dict(t=t, x=float(p[0]), y=float(p[1]), yaw=yaw, speed=0.3))
            t += 0.2
    rows.append(dict(rows[-1], t=t, speed=0.0))
    return rows


def test_q4_judges_the_band_over_the_lap_not_the_wait_before_it():
    """Q4's within-band share (0.90 of the time 1.5 to 5 m from the pile's foot) runs from
    the rover's first moment in the band to the lap's close: standing at the start
    (5 m off, outside the band) while the model thinks does not count, leaving the band
    during the lap still does. The MuJoCo task, without `band_window`, judges the whole run."""
    quarry = S.suite("Q4")
    task = S.yard("Q4", 1)
    assert task["band_window"] == "lap"
    pile = task["piles"][1]
    report = [dict(t=0, type="file_report", report=dict(center_xy=[pile["x"], pile["y"]],
                                                        width_m=quarry.pile_width(pile)))]
    with S.gen3_body():
        long_wait = quarry.score(task, lap_trace(task, 400), report)
        whole = quarry.score({k: v for k, v in task.items() if k != "band_window"}, lap_trace(task, 400), report)
        strayed = quarry.score(task, lap_trace(task, 0, wander=6.0), report)
    assert long_wait["success"] and long_wait["within_standoff_fraction"] >= 0.99, long_wait
    assert long_wait["band_window_s"][0] >= 399  # entered as it moved off
    assert not whole["success"] and whole["within_standoff_fraction"] < 0.9
    assert not strayed["success"] and strayed["within_standoff_fraction"] < 0.9


def test_c2_recalls_name_a_station_away_from_the_rover_and_wait_for_it(tmp_path, monkeypatch):
    """C2's first recall names the first of the task's stations farther than 8 m from the
    rover when it is said (so a rover parked at the suite's first target is sent to the
    other), and the second recall, naming the other one, comes only once the first is
    reached and the rover is still, or at 540 s. The scorer takes the order from the log."""
    task = S.SiteYard(tmp_path / "run", 1, task="C2", **PARAMS)
    script = task.operator_script()
    monkeypatch.setenv("ALAMIN_OPERATOR_SCRIPT", json.dumps(script))
    a, b = task.task["order"]
    names = S.suite("C1").NAMES

    def dock(k):
        return S.to_stage(task.task, *task.task["stations"][k]["dock"][:2])

    def run(path):
        """`path`: [(time, stage xy)] the rover holds from that time on."""
        now, said = [0.0], []
        script_ = operator_script()(said.append, pose=lambda: next(p for t, p in reversed(path) if t <= now[0]),
                                    clock=lambda: now[0])
        while now[0] < 700:
            script_.poll()
            now[0] += 0.5
        return script_, said

    parked, said = run([(0, dock(a)), (320, dock(b))])
    log = {e["id"]: e for e in parked.log}
    assert log["recall_1"]["target"] == b and said[0] == f"Go to the {names[b]} and pull up within two metres of it."
    assert log["recall_2"]["target"] == a and said[1] == f"Now go to the {names[a]}."
    assert 320 < log["recall_2"]["ts"] < 322  # once at the named station and still, not 0.5 s after the first
    away, said = run([(0, (0.0, 0.0))])  # at the start, far from both: the suite's own order
    log = {e["id"]: e for e in away.log}
    assert log["recall_1"]["target"] == a and log["recall_2"]["target"] == b
    assert log["recall_2"]["ts"] == pytest.approx(540, abs=0.6)  # never reached: the first recall's deadline
    (tmp_path / "run/stack").mkdir(parents=True)
    (tmp_path / "run/stack/agent-result.json").write_text(json.dumps({"entries": [], "script": parked.log}))
    assert task.recalled()["order"] == [b, a] and task.task["order"] == [a, b]


def test_a_scripted_message_never_said_is_told_apart_from_one_said_and_not_heard(tmp_path):
    """C5's result says which scripted messages were never sent and why (their trigger
    never came about, or the one they wait on was not sent), and which were said but did
    not reach the node's transcript."""
    task = S.SiteYard(tmp_path / "run", 1, task="C5", **PARAMS)
    (tmp_path / "run/stack").mkdir(parents=True)
    write = lambda log, heard: (tmp_path / "run/stack/agent-result.json").write_text(json.dumps({
        "entries": [dict(role="operator", ts=1.0, text="go"), *[dict(role="operator", ts=2.0, text=t) for t in heard]],
        "script": log}))
    write([], [])
    r = task.script_record()
    assert r["sent"] == 0 and r["of"] == 5 and r["undelivered"] == []
    assert r["not_sent"]["hold"] == "trigger not reached" and r["not_sent"]["resume"] == "waits on hold, not sent"
    write([dict(id="hold", text="hold", ts=5.0, xy=[0, 0])], [])
    r = task.script_record()
    assert r["sent"] == 1 and r["undelivered"] == ["hold"] and r["not_sent"]["resume"] == "trigger not reached"
