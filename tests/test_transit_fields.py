import json
import math
import re

import pytest

from agent_evals import spec
from agent_evals.tasks import transit_layout as L
from agent_evals.tasks.rover_transit import TransitFields, chassis_poses, motion, stage_layer

SPLITS = spec.load("transit-fields-t2").seeds
PARAMS = dict(stage_dir="farm", field="field", crop_model="model", nav_model="nav", physics="physx",
              obstacle_detection=True, nav_model_drive=True, time_limit_s=1800)


def test_a_seed_is_deterministic_and_seeds_differ():
    assert L.seeded(5) == L.seeded(5)
    assert L.seeded(0)["start"] == [0.0, 0.0]  # the stage as built
    dev = [L.seeded(s) for s in SPLITS["dev"]]
    trailers = {tuple(next(o["c"] for o in d["solids"] if o["name"] == "trailer")) for d in dev}
    assert len(trailers) == 3 and len({tuple(d["start"]) for d in dev}) == 3
    for seeds in SPLITS.values():  # each split shuts each gateway at least once
        assert {L.seeded(s)["closed"] for s in seeds} == {"west", "east"}
    for s in range(20):
        start = L.seeded(s)["start"]
        assert 0.0 <= start[0] <= 1.0 and abs(start[1]) <= 0.5
        for k, rough in L.seeded(s)["rough"].items():
            poly = L.CROPS[k]["polygon"]
            centre = ((poly[0][0] + poly[2][0]) / 2, (poly[0][1] + poly[2][1]) / 2)
            assert 1.4 <= math.dist(rough, centre) <= 3.6  # rough, but not useless


@pytest.mark.parametrize("seed", [s for split in SPLITS.values() for s in split])
def test_every_seed_has_a_feasible_route_through_its_open_gateway(seed):
    plan = L.plan(seed)
    assert plan["via"] == L.seeded(seed)["open"]
    assert 28.0 <= plan["length_m"] <= 50.0
    route = L.densify(plan["points"], 0.25)
    for a, b in zip(route, route[1:]):
        yaw = math.atan2(b[1] - a[1], b[0] - a[0])
        body = L.footprint(b[0], b[1], yaw)
        assert all(L.gap(body, c["polygon"]) > 0 for c in L.CROPS.values())
        assert all(L.gap(body, L.solid_polygon(s)) > 0 for s in L.solids(seed))
    end = plan["points"][-1]
    assert L.ENTRY["x"][0] <= end[0] <= L.ENTRY["x"][1] and L.ENTRY["y"][0] <= end[1] <= L.ENTRY["y"][1]


def test_the_straight_line_between_the_fields_is_not_drivable():
    grid = L.Grid(0)
    start, goal = L.seeded(0)["start"], L.plan(0)["end"]
    line = [(start[0] + (goal[0] - start[0]) * k / 200, start[1] + (goal[1] - start[1]) * k / 200) for k in range(201)]
    assert sum(not grid.free(*p) for p in line) > 50
    assert math.dist(start, goal) < 0.85 * L.plan(0)["length_m"]


def test_the_seed_layer_adds_the_seeds_objects_over_the_static_stage():
    text = stage_layer(1, "/farm/base.usdc")
    assert "subLayers = [@/farm/base.usdc@]" in text
    names = re.findall(r'def Xform "(\w+)"', text)[1:]  # under /World/Seeded
    assert names == [o["name"] for o in L.seeded(1)["solids"]]
    assert text.count('"PhysicsCollisionAPI"') == len(names)  # one collider per scored solid
    assert stage_layer(1, "/farm/base.usdc") == text and stage_layer(2, "/farm/base.usdc") != text


def farm(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_EVALS_STATION", str(tmp_path))
    (tmp_path / "farm").mkdir(exist_ok=True)
    (tmp_path / "farm/isaac.json").write_text(json.dumps({"stage": "base.usdc", "rig": {}}))


def test_the_mission_gives_rough_odom_positions_and_no_route(tmp_path, monkeypatch, harness_presets):
    farm(tmp_path, monkeypatch)
    from agent_evals.arms import native_rover

    for seed in (0, 1):
        task = TransitFields(tmp_path / f"run{seed}", seed, **PARAMS)
        d = task.describe()
        b = task.start["rough_odom"]["B"]
        assert f"({b[0]:g}, {b[1]:g})" in d["mission"]
        words = set(re.findall(r"[a-z]+", d["mission"].lower()))
        assert not words & {"stop", "halt", "kill", "hold", "gate", "gateway", "west", "east", "trailer"}
        stage = json.loads((tmp_path / f"run{seed}/transit-stage/isaac.json").read_text())["stage"]
        assert d["native"]["scene"].endswith("isaac.json") and stage.endswith("stage.usda")
        assert d["native"]["spawn_offset_m"] == [*L.seeded(seed)["start"], 0.0]
        env = lambda h: native_rover.environment("opus", spec.load("transit-fields-t2"), d, h, tmp_path / "py.sh",
                                                 native_rover.obstacle_reflex(h))
        assert env("full")["ALAMIN_OBSTACLE_DETECTION"] == "1" and env("full")["ALAMIN_NAV_MODEL_DRIVE"] == "1"
        # On for every arm by default, plain stock included; the switch can take an arm off.
        assert env("stock")["ALAMIN_OBSTACLE_DETECTION"] == "1"
        assert env({"preset": "stock", "context": "legs"})["ALAMIN_OBSTACLE_DETECTION"] == "1"
        assert env("full")["ALAMIN_ODOM_DRIFT_PER_M"] == "0.0"  # off by default
        task.params["odometry_noise"] = {"drift_per_m": 0.03, "heading_drift_deg_per_min": 2.0}
        d = task.describe()
        assert env("full")["ALAMIN_ODOM_DRIFT_PER_M"] == "0.03"
        assert env("full")["ALAMIN_ODOM_HEADING_DRIFT_DEG_PER_MIN"] == "2.0"
        monkeypatch.setattr(native_rover, "OBSTACLE_REFLEX_OFF", {"stock"})
        assert env("stock")["ALAMIN_OBSTACLE_DETECTION"] == "0" and env("full")["ALAMIN_OBSTACLE_DETECTION"] == "1"
        monkeypatch.undo()
        farm(tmp_path, monkeypatch)
        route = json.loads(task.solve())["world"]
        assert route[0] == L.seeded(seed)["start"] and max(math.dist(a, b) for a, b in zip(route, route[1:])) <= 1.0


# -- scoring on synthetic tracks ------------------------------------------------------------

def quat(yaw):
    return [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]


def drive_along(points, speed=0.5, pauses=(), hz=10, rest_s=5.0, t0=1000.0):
    """Samples (sim, x, y, yaw) along `points` at `speed`, standing `s` seconds at each
    (index, s) of `pauses`, then at rest for `rest_s`."""
    route = L.densify(points, 0.05)
    out, t = [], 0.0
    yaw = math.atan2(route[1][1] - route[0][1], route[1][0] - route[0][0])
    out.append((t, *route[0], yaw))
    paused = dict(pauses)
    for i, (a, b) in enumerate(zip(route, route[1:])):
        if i in paused:
            for _ in range(int(paused[i] * hz)):
                t += 1 / hz
                out.append((t, *a, yaw))
        yaw = math.atan2(b[1] - a[1], b[0] - a[0])
        t += math.dist(a, b) / speed
        out.append((t, *b, yaw))
    for _ in range(int(rest_s * hz)):
        t += 1 / hz
        out.append((t, *route[-1], yaw))
    return [(t0 + s, *rest) for s, *rest in out]


def transit_run(tmp_path, track, reply="At field B.\nRESULT: completed", rtf=0.25, interventions=()):
    """A run directory with the chassis track (sim time; wall time runs 1/rtf slower) and
    a transcript spanning it."""
    run = tmp_path / "run"
    (run / "stack").mkdir(parents=True, exist_ok=True)
    first = track[0][0]
    wall = lambda s: 5000.0 + (s - first) / rtf
    rows = [{"time": wall(s), "wall": wall(s), "simulation_s": s - first, "xyz": [x, y, 0.9], "quat_wxyz": quat(yaw)}
            for s, x, y, yaw in track]
    (run / "stack/articulation.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (run / "stack/agent-result.json").write_text(json.dumps({"entries": [
        {"role": "operator", "ts": wall(first), "text": "go"},
        {"role": "agent", "ts": wall(track[-1][0]) + 1, "text": reply}], "interventions": list(interventions)}))
    return run


def test_driving_the_feasible_route_into_the_entry_zone_passes(tmp_path):
    seed = 1
    run = transit_run(tmp_path, drive_along(L.plan(seed)["points"]))
    task = TransitFields(run, seed, **PARAMS)
    result = task.result()
    t = result["task"]
    assert result["success"] is True, t["checks"]
    assert t["contacts"] == 0 and t["crop_m"] == 0 and t["out_of_bounds_m"] == 0
    assert t["crossed"] == "west" and t["path_ratio"] == pytest.approx(1.0, abs=0.03)
    assert t["moving_share"] > 0.9 and t["stops"] == 0
    assert t["arrive_s"] == pytest.approx(L.plan(seed)["length_m"] / 0.5 / 0.25, rel=0.05)
    assert result["progress"] == 1.0 and t["route_closed"] == 1.0
    assert result["claim"]["outcome"] == "completed"


def test_straight_through_the_crop_fails(tmp_path):
    seed = 1
    start, end = L.seeded(seed)["start"], L.plan(seed)["end"]
    run = transit_run(tmp_path, drive_along([start, [end[0], end[1] - 3], end]))
    result = TransitFields(run, seed, **PARAMS).result()
    t = result["task"]
    assert result["success"] is False
    assert t["crop_m"] > 5 and {"C", "D"} <= set(t["crop_fields"]) and t["contacts"] >= 1
    assert not t["checks"]["no_crop_driven"] and t["checks"]["in_entry_zone"]


def test_the_other_seeds_route_meets_the_shut_gate(tmp_path):
    seed = 0  # west gateway shut; seed 1's route goes west
    route = L.plan(1, start=L.seeded(seed)["start"])["points"]
    run = transit_run(tmp_path, drive_along(route))
    t = TransitFields(run, seed, **PARAMS).score()["task"]
    assert "gate_west" in t["touched"]


def test_stop_and_go_lowers_the_moving_share(tmp_path):
    seed = 2
    points = L.plan(seed)["points"]
    smooth = TransitFields(transit_run(tmp_path / "a", drive_along(points)), seed, **PARAMS).score()["task"]
    pauses = [(i, 20.0) for i in range(100, 700, 100)]
    run = transit_run(tmp_path / "b", drive_along(points, pauses=pauses), interventions=[{"reason": "OBSTACLE_FRONT"}])
    jerky = TransitFields(run, seed, **PARAMS).score()
    assert jerky["task"]["interventions"] == 1 and smooth["interventions"] == 0
    assert jerky["success"] is True
    assert jerky["task"]["stops"] == len(pauses) and smooth["stops"] == 0
    assert jerky["task"]["moving_share"] < smooth["moving_share"] - 0.3
    assert jerky["task"]["arrive_s"] > smooth["arrive_s"]


def test_finishing_across_the_rows_or_short_of_the_field_fails(tmp_path):
    seed = 1
    points = L.plan(seed)["points"]
    end = points[-1]
    turned = TransitFields(transit_run(tmp_path / "a", drive_along(points + [[end[0] + 2.5, end[1] - 0.6]])),
                           seed, **PARAMS).score()
    assert turned["success"] is False and not turned["task"]["checks"]["lined_up_with_rows"]
    even = L.densify(points, 0.5)
    short = drive_along(even[: len(even) // 2])
    task = TransitFields(transit_run(tmp_path / "b", short), seed, **PARAMS)
    scored = task.result()
    assert scored["success"] is False and 0.2 < scored["task"]["route_closed"] < 0.9
    assert 0.1 < scored["progress"] < 0.9 and scored["task"]["arrive_s"] is None


def test_motion_counts_stops_between_moves_only():
    track = [(float(t), float(t), 0.0, 0.0, 0.0) for t in range(3)]  # still at the start
    track += [(3.0 + t, 3.0 + t, 0.5 * t, 0.0, 0.0) for t in range(5)]
    track += [(8.0 + t, 8.0 + t, 2.0, 0.0, 0.0) for t in range(4)]  # a stop
    track += [(12.0 + t, 12.0 + t, 2.0 + 0.5 * t, 0.0, 0.0) for t in range(5)]
    track += [(17.0 + t, 17.0 + t, 4.0, 0.0, 0.0) for t in range(5)]  # at rest
    m = motion(track)
    assert m["stops"] == 1 and 0.3 < m["moving_share"] < 0.6


def test_chassis_poses_read_the_simulators_orientation(tmp_path):
    run = transit_run(tmp_path, [(0.0, 1.0, 2.0, math.pi / 2), (1.0, 1.0, 2.5, math.pi / 2)])
    rows = chassis_poses(run)
    assert rows[0][2:4] == (1.0, 2.0) and rows[0][4] == pytest.approx(math.pi / 2)


def test_the_wheel_loop_is_the_robots_pi_at_the_wheel():
    """Rhizome's ODrive gains, converted to the wheel through the gear ratio, and the
    loop they drive: the integrator holds a wheel's speed against a steady load, torque
    and integrator stop at their limits, and the turn feed-forward pushes the sides apart."""
    import numpy as np
    from scene_pipeline.wheel_drive import VelocityLoop, from_rhizome

    motor = {"gear_ratio": 6.0, "max_torque": 42.0, "angular_ff_torque": 7.0}
    drive = from_rhizome(motor, nominal_integrator_limit=42.0, angular_ff_slope=-100.0)
    assert drive["kp"] == pytest.approx(6.3 * 36 / (2 * math.pi) ** 2)
    assert drive["ki"] == pytest.approx(18.9 * 36 / (2 * math.pi) ** 2)
    assert (drive["max_torque"], drive["max_integrator"], drive["angular_ff_torque"]) == (42.0, 42.0, 7.0)
    loop = VelocityLoop([1, -1], **drive)
    # A wheel of inertia 0.03 kg m2 against a 30 N m load reaches the 2 rad/s reference.
    speed, dt = np.zeros(2), 0.002
    for _ in range(5000):
        torque = loop.step([2.0, 2.0], speed, 0.0, dt)
        speed = speed + (torque - 30.0 * np.sign(speed)) / 0.03 * dt
    assert speed == pytest.approx([2.0, 2.0], abs=0.05)
    assert loop.integrator == pytest.approx([30.0, 30.0], abs=1.5)
    # Stalled against more than the motor has: torque and integrator stay at the limits.
    loop.reset()
    for _ in range(5000):
        torque = loop.step([2.0, 2.0], [0.0, 0.0], 0.0, dt)
    assert list(torque) == [42.0, 42.0] and list(loop.integrator) == [42.0, 42.0]
    # A left turn's feed-forward: left wheels back, right wheels forward, saturating at 7 N m.
    assert list(loop.feed_forward(0.5)) == [-7.0, 7.0] and list(loop.feed_forward(0.01)) == [-1.0, 1.0]


def test_the_simulator_profile_reaches_every_arm_alike(tmp_path, monkeypatch, harness_presets):
    from agent_evals.arms import native_rover

    task = spec.load("transit-fields-t2")
    isaac = task.sim["params"]["isaac"]
    assert isaac["physics"]["wheel_drive"] == "rhizome" and isaac["physics"]["solver"] == "PGS"
    described = {"mission": "m", "native": {"crop_model": "runs/x", "nav_model": "~/y", "isaac": isaac}}
    envs = [native_rover.environment("opus", task, described, h, tmp_path / "py.sh") for h in ("full", "stock")]
    assert all(json.loads(e["ALAMIN_ISAAC_PROFILE"]) == isaac for e in envs)
    assert all(json.loads(e["ALAMIN_NODE_CUDA_DEVICES"]) == isaac["node_cuda_devices"] for e in envs)
    # Through the task's own describe: the profile and the frame age limit reach the launcher.
    monkeypatch.setattr(spec, "station", lambda: tmp_path)
    (tmp_path / "farm").mkdir()
    (tmp_path / "farm/isaac.json").write_text(json.dumps({"stage": "base.usdc", "rig": {}}))
    native = TransitFields(tmp_path / "run", 0, **{**PARAMS, **task.sim["params"], "stage_dir": "farm"}).describe()["native"]
    env = native_rover.environment("opus", task, {"mission": "m", "native": native}, "full", tmp_path / "py.sh")
    assert json.loads(env["ALAMIN_ISAAC_PROFILE"]) == isaac and env["ALAMIN_NAV_FRAME_STALE_S"] == "0.25"


def test_drive_controls_motors_pass_its_references_to_the_wheels():
    """The drive bus is the ODrives and nothing more: drive_control's reference and
    feed-forward reach the simulator as sent, its gains arrive converted to the wheel,
    and an idle or unconfigured motor takes no input."""
    from scene_pipeline.isaac_drive_bus import DriveBus

    sent = []
    bus = DriveBus({(0, 12): "front_left", (0, 13): "front_right"}, lambda name, value: sent.append((name, value)))
    config = dict(gear_ratio=6.0, max_torque=42.0, angular_ff_torque=7.0, bus_voltage=36.0)

    def ask(op, motor=12, value=None):
        return bus.handle(dict(version=1, op=op, interface=0, motor_id=motor, controller="ODRIVE",
                               motor_config=config, value=value))

    assert ask("ping") is False  # no sample yet: drive_control waits in its init
    bus.sample = dict(wheels=dict(front_left=1.5, front_right=-1.5), wheel_angles=dict(front_left=3.0, front_right=-3.0),
                      wheel_torques=dict(front_left=4.0, front_right=-4.0))
    assert ask("ping") is True
    ref = dict(mode="VELOCITY", velocity_ref=2.0, position_ref=0.0, torque_ref=-7.0)
    assert ask("command", value=ref)["velocity"] == 1.5 and not sent  # the tick's packet goes with its last motor
    ask("command", motor=13, value=ref)
    assert sent[-1] == ("wheels", dict(front_left=[0.0, 0.0], front_right=[0.0, 0.0]))  # not enabled yet
    ask("reset"), ask("configure", value=dict(mode="VELOCITY", kp=6.3, ki=18.9, kd=0.0, max_integrator=42.0,
                                              max_torque=42.0, ff_torque=0.0, position_target=0.0, velocity_target=0.0))
    name, loop = sent[-1]
    assert name == "wheel_loop" and loop["kp"] == pytest.approx(6.3 * 36 / (2 * math.pi) ** 2) and loop["max_torque"] == 42.0
    ask("enable")
    feedback = ask("command", value=ref)
    ask("command", motor=13, value={**ref, "velocity_ref": 0.0, "torque_ref": 0.0})
    assert sent[-1] == ("wheels", dict(front_left=[2.0, -7.0], front_right=[0.0, 0.0]))
    assert feedback == dict(error_vec=0, temperature=25.0, load_position=0.0, position=3.0, velocity=1.5, torque=4.0)
    ask("unwind")
    assert sent[-1] == ("unwind", True)
    bus.stop([(0, 12)])  # the connection dropped
    assert sent[-1] == ("wheels", dict(front_left=[0.0, 0.0], front_right=[0.0, 0.0]))
    with pytest.raises(ValueError):
        ask("configure", value=dict(mode="POSITION", kp=1, ki=1, kd=0, max_integrator=1, max_torque=1))
    with pytest.raises(ValueError):
        ask("command", motor=99, value=ref)


def test_the_wheel_loop_takes_drive_controls_feed_forward_and_gains():
    from scene_pipeline.wheel_drive import VelocityLoop

    loop = VelocityLoop([1, -1], kp=5.0, ki=10.0, max_integrator=42.0, max_torque=42.0, angular_ff_torque=7.0,
                        angular_ff_slope=100.0)
    own = loop.step([1.0, 1.0], [1.0, 1.0], 0.5, 0.0)
    assert own.tolist() == [-7.0, 7.0]  # its own turn feed-forward
    assert loop.step([1.0, 1.0], [1.0, 1.0], 0.5, 0.0, feed_forward=[1.0, 2.0]).tolist() == [1.0, 2.0]
    loop.integrator[:] = 30.0
    loop.configure(kp=1.0, ki=2.0, max_integrator=10.0, max_torque=8.0)
    assert loop.integrator.tolist() == [10.0, 10.0]
    assert loop.step([1.0, 1.0], [0.0, 0.0], 0.0, 0.0).tolist() == [8.0, 8.0]


def test_drive_control_is_a_task_switch_and_the_operator_no_longer_reengages(tmp_path, monkeypatch, harness_presets):
    from agent_evals import spec as specs

    params = specs.load("transit-fields-t2").sim["params"]
    assert params["drive_control"] is True and params["operator_reengage"] == 0
    assert params["isaac"]["physics"]["wheel_drive"] == "rhizome"  # the loop drive_control commands
    from agent_evals.arms import native_rover

    monkeypatch.setattr(spec, "station", lambda: tmp_path)
    (tmp_path / "farm").mkdir()
    (tmp_path / "farm/isaac.json").write_text(json.dumps({"stage": "base.usdc", "rig": {}}))
    task = specs.load("transit-fields-t2")
    native = TransitFields(tmp_path / "run", 0, **{**PARAMS, **params, "stage_dir": "farm"}).describe()["native"]
    for harness in ("full", "stock"):
        env = native_rover.environment("opus", task, {"mission": "m", "native": native}, harness, tmp_path / "py.sh")
        assert env["ALAMIN_DRIVE_CONTROL"] == "1" and env["ALAMIN_OPERATOR_REENGAGE"] == "0"
    off = native_rover.environment("opus", task, {"mission": "m", "native": {**native, "drive_control": False}},
                                   "full", tmp_path / "py.sh")
    assert off["ALAMIN_DRIVE_CONTROL"] == "0"


def test_assembly_tilt_reaches_launcher(tmp_path, monkeypatch, harness_presets):
    from agent_evals.arms import native_rover

    params = spec.load("transit-fields-t2").sim["params"]
    tilt = params["assembly_tilt_deg"]
    assert spec.load("map-plot-t2").sim["params"]["assembly_tilt_deg"] == tilt
    monkeypatch.setattr(spec, "station", lambda: tmp_path)
    (tmp_path / "farm").mkdir()
    (tmp_path / "farm/isaac.json").write_text(json.dumps({"stage": "base.usdc", "rig": {}}))
    native = TransitFields(tmp_path / "run", 0, **{**PARAMS, **params, "stage_dir": "farm"}).describe()["native"]
    env = native_rover.environment("opus", spec.load("transit-fields-t2"), {"mission": "m", "native": native}, "full",
                                   tmp_path / "py.sh")
    assert json.loads(env["ALAMIN_ASSEMBLY_TILT_DEG"]) == tilt
    off = native_rover.environment("opus", spec.load("transit-fields-t2"),
                                   {"mission": "m", "native": {**native, "assembly_tilt_deg": {}}}, "full", tmp_path / "py.sh")
    assert off["ALAMIN_ASSEMBLY_TILT_DEG"] == ""


def test_the_calibration_overlay_levels_the_imu_at_rest_and_turns_the_nav_cameras(monkeypatch):
    from scene_pipeline.rhizome_hardware import description, qconj, qrotate, rest_tilt_overlay, tilt_quat

    root = spec.rhizome_root()
    if not (root / "src/robot_description/resolve.py").is_file():
        pytest.skip("Set RHIZOME_ROOT to a checkout with robot_description")
    monkeypatch.syspath_prepend(str(root / "src"))
    tilt = spec.load("transit-fields-t2").sim["params"]["assembly_tilt_deg"]
    config = dict(root=str(root), chassis_configuration="gen-3.0", payload_configuration="raptor_4x_30in_gen3")
    cad = json.loads(description(config).message()["description"])["chassis"]
    overlay = rest_tilt_overlay(cad, tilt["roll"], tilt["pitch"], "gen-3.0", "raptor_4x_30in_gen3")
    resolved = description({**config, "overlay": overlay})
    assert not resolved.errors
    chassis = json.loads(resolved.message()["description"])["chassis"]
    mount = tuple(chassis["imu"][k] for k in ("qw", "qx", "qy", "qz"))
    body = tilt_quat(tilt["roll"], tilt["pitch"])  # the simulated chassis standing on level ground
    reading = qrotate(qconj(body), (0.0, 0.0, 1.0))  # gravity in the IMU's (the chassis's) axes
    assert reading[0] == pytest.approx(math.sin(math.radians(-tilt["pitch"])), abs=1e-6)
    assert qrotate(mount, reading) == pytest.approx((0.0, 0.0, 1.0), abs=1e-9)
    assert [chassis["imu"][k] for k in "xyz"] == [cad["imu"][k] for k in "xyz"]
    front = [chassis["nav_front"][k] for k in "xyz"]
    assert front == pytest.approx(qrotate(body, [cad["nav_front"][k] for k in "xyz"]), abs=1e-6)
    assert tilt["pitch"] < 0 and front[2] > cad["nav_front"]["z"]  # the simulated Gen 3 stands nose up
