"""forest-t2 on Isaac: the parts that can be checked without a simulator.

The score path (the simulator's drum trace through the shared cut model, contact
reports, the grade), the machine's config for the Rhizome stack, the motor bus
adapter and the tool controller's geometry. The episode itself is checked by the
task's oracle and the scripted probes (scripts/forest_stack_probe.py)."""

import importlib.util
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from agent_evals import spec  # noqa: E402
from agent_evals.tasks import forest_common  # noqa: E402
from agent_evals.tasks.forest_isaac import ForestMasticatorIsaac, replay  # noqa: E402
from scene_pipeline import forest_machine as fm  # noqa: E402
from scene_pipeline.forest_cut import CutModel  # noqa: E402

PROFILE = spec.station() / "runs/forest-masticator/robot-bogie/robot_profile.json"
needs_profile = pytest.mark.skipif(not PROFILE.exists(), reason="the carrier's robot_profile.json is not on this station")
FOREST = dict(cutter_radius_m=0.185, cutter_half_width_m=0.74)
STRIP_FRACTION = 1.4 * (11.58 + 2 * 0.18) / 84.0  # one full-length strip of the fixture plot


def field(tmp_path, islands=()):
    """A flat 12 m by 7 m plot with a fuel plant every half metre."""
    d = tmp_path / "scene"
    d.mkdir()
    fuels = [dict(id=f"fuel_{k:03d}", position_m=[x, y, 0.0], height_m=0.4)
             for k, (x, y) in enumerate((x, y) for x in np.arange(-5.75, 6, 0.5) for y in np.arange(-3.25, 3.5, 0.5))]
    (d / "forest.json").write_text(json.dumps(dict(fuels=fuels, islands=[list(i) for i in islands])))
    (d / "mission.json").write_text(json.dumps(dict(bounds_m=[[-6.0, -3.5], [6.0, 3.5]])))
    xs, ys = np.arange(-17, 17.01, 0.2), np.arange(-11, 11.01, 0.2)
    np.savez(d / "terrain.npz", elevation_m=np.zeros((len(ys), len(xs)), np.float32), x_m=xs, y_m=ys)
    return d


def drum_trace(stack, samples):
    stack.mkdir(exist_ok=True)
    with (stack / "drum.jsonl").open("w") as f:
        for t, x, y, on, rate in samples:
            f.write(json.dumps(dict(t=t, pos=[x, y, 0.215], axis=[0.0, 1.0, 0.0], rad_s=rate, on=on)) + "\n")


def strip(y, x0=-5.79, x1=5.79, t0=0.0, speed=0.48, on=True, rate=36.0):
    n = int(abs(x1 - x0) / speed / 0.05)
    return [(t0 + k * 0.05, x0 + (x1 - x0) * k / n, y, on, rate) for k in range(n + 1)]


def test_the_task_is_the_isaac_one_with_the_mujoco_seeds():
    task, mujoco = spec.load("forest-t2"), spec.load("forest-t2-mujoco")
    assert task.backend == "isaac" and task.sim["entry"].endswith("forest_isaac:ForestMasticatorIsaac")
    assert mujoco.backend == "mujoco" and mujoco.sim["entry"].endswith("forest:ForestMasticator")
    assert task.seeds == mujoco.seeds and task.seeds["dev"] == [1, 2, 3]
    assert task.limits == mujoco.limits and task.node == mujoco.node
    assert task.sim["arm_params"] == ["obstacle_reflex"]
    assert ForestMasticatorIsaac.time_convention == "running"
    noise = task.sim["params"]["odometry_noise"]
    assert noise == {"drift_per_m": 0.0, "heading_drift_deg_per_min": 0.0}  # a task setting, off by default
    isaac = task.sim["params"]["isaac"]
    assert isaac["physics"] == {"solver": "PGS", "wheel_drive": "rhizome"}
    # Positioning is a task setting, the same for every arm and the reference; no oracle-only fix.
    assert task.sim["params"]["positioning"] == "simulated"
    assert "oracle_position_fix" not in task.sim["params"]


def test_a_full_strip_scores_what_the_cut_model_says(tmp_path):
    scene, stack = field(tmp_path), tmp_path / "stack"
    drum_trace(stack, strip(0.0))
    cut, reports = replay(stack, scene, FOREST)
    s = cut.score()
    # A 1.48 m drum centred on a cell edge covers 14 of the 0.1 m cells across; along, its
    # travel plus what the shell reaches at stem height at each end. On 84 m2.
    assert s["area_fraction"] == pytest.approx(STRIP_FRACTION, abs=0.004)
    assert s["outside_treated_m2"] == 0 and s["retention_buffer_treated_m2"] == 0
    rows = sum(1 for f in cut.fuels if abs(f["position_m"][1]) <= 0.74)
    assert s["fuel_cleared"] == rows
    assert reports is None  # no events file: contacts were not measured


def test_the_drum_cuts_only_when_on_and_at_speed_and_inside_the_scored_window(tmp_path):
    scene, stack = field(tmp_path), tmp_path / "stack"
    drum_trace(stack, strip(0.0, on=False) + strip(1.5, t0=100.0, rate=5.0) + strip(-1.5, t0=200.0))
    assert replay(stack, scene, FOREST)[0].score()["area_fraction"] == pytest.approx(STRIP_FRACTION, abs=0.004)
    assert replay(stack, scene, FOREST, 0.0, 150.0)[0].score()["area_fraction"] == 0.0
    assert replay(stack, scene, FOREST, 250.0)[0].score()["area_fraction"] == 0.0


def test_buffer_outside_and_contacts_reach_the_grade(tmp_path):
    scene, stack = field(tmp_path, islands=[(0.0, 0.0, 1.19)]), tmp_path / "stack"
    drum_trace(stack, strip(0.0, x0=-5.79, x1=6.5))  # through the buffer and out of the east end
    (stack / "forest-events.jsonl").write_text(
        json.dumps(dict(t=3.0, type="protected_contact", id="retained_tree_00_trunk", with_="/World/Robot/rotor")) + "\n")
    cut, reports = replay(stack, scene, FOREST)
    s = cut.score()
    assert reports is True and s["protected_contacts"] == ["retained_tree_00_trunk"]
    assert s["retention_buffer_treated_m2"] > 2.0 and s["outside_treated_m2"] > 0.5
    verdict = forest_common.grade(s["area_fraction"], s["retention_buffer_treated_m2"], s["outside_treated_m2"],
                                  len(s["protected_contacts"]), 0.2, 100.0, 600.0)
    assert verdict["checks"] == dict(area=True, buffer=False, outside=False, no_contact=False, in_time=True)
    (stack / "forest-events.jsonl").write_text(json.dumps(dict(type="contact_reports_unavailable", error="x")) + "\n")
    assert replay(stack, scene, FOREST)[1] is False  # scored as not measured, never as no contact


def test_the_mujoco_scorer_runs_the_same_cut_model():
    sys.path.insert(0, str(REPO / "scripts"))
    pytest.importorskip("mujoco")
    import forest_treatment

    assert issubclass(forest_treatment.Treatment, CutModel)
    for name in ("_hits", "_sample", "sweep", "score", "_eligible_cells"):
        assert name not in vars(forest_treatment.Treatment)  # not overridden: one geometry, one score


def test_no_tool_path_reads_the_simulators_truth():
    """The tool controller runs on /odom and the stack's outputs; the task's tools read
    the simulator only for the clock, the cameras and the audit log. The one thing of the
    simulator's that reaches the stack is the machine's own pose, with `positioning:
    simulated`, and only as /odom."""
    nodes = (REPO / "scripts/forest_isaac_nodes.py").read_text()
    for privileged in ("articulation.jsonl", "layout.json", "forest.json", "drum.jsonl", "forest-score", "get_world_pose"):
        assert privileged not in nodes, privileged
    # The simulator's chassis sample is read in one place, the role that publishes /odom
    # from it; the tool controller never sees it.
    assert nodes.count('sample["chassis"]') == 1
    actuators = nodes[nodes.index("def actuators("):nodes.index("def drive_bus(")]
    assert 'sample["chassis"]' in actuators and 'self.Publish("/odom"' in actuators
    executive = nodes[nodes.index("class Executive"):nodes.index("def executive(")]
    assert 'sample[' not in executive and "datum.sock" not in nodes and "def survey" not in nodes
    positioning = (REPO / "src/scene_pipeline/positioning.py").read_text()
    for world in ("layout", "forest", "obstacle", "terrain"):
        assert world not in positioning, world
    task = (REPO / "src/agent_evals/tasks/forest_isaac.py").read_text()
    state = task[task.index("    def state("):task.index("    # -- tools")]
    assert "truth" not in state and "layout" not in state
    call = task[task.index("    def call("):task.index("    def _audit(")]
    assert "truth()" not in call and "self.layout" not in call
    # The reference has no pose of its own: it drives the tools, on the task's positioning.
    solve = task[task.index("    def solve("):task.index("    def close(")]
    assert "truth" not in solve and "datum" not in task and "oracle_position_fix" not in task


# ---------------------------------------------------------------- the machine's config


@needs_profile
def test_the_robot_origin_is_the_axle_the_carrier_pivots_about():
    profile = json.loads(PROFILE.read_text())
    g = fm.geometry(profile)
    assert g["origin_x"] == pytest.approx(0.22)
    assert g["front"] == pytest.approx(2.552 - 0.22) and g["rear"] == pytest.approx(1.498 + 0.22)
    assert g["trackwidth"] == pytest.approx(1.38) and g["wheel_radius"] == pytest.approx(0.29)
    assert [w["id"] for w in fm.corner_wheels(profile)] == ["front_right", "rear_right", "front_left", "rear_left"]


@needs_profile
def test_nav_model_gets_the_carriers_footprint():
    profile = json.loads(PROFILE.read_text())
    nav = fm.nav_model_config(profile)
    assert nav["cameras"] == ["front", "rear", "left", "right"] and nav["drive"] is False
    assert nav["obstacle_max_height_m"] == nav["obstacle_max_height_limit_m"] == 0.75
    assert nav["obstacle_lateral_standoff_m"] == 0.40 and nav["row_camera_check"] is False
    assert nav["body_front_m"] == pytest.approx(2.332) and nav["body_rear_m"] == pytest.approx(1.718)
    assert "machine" not in nav  # all of it is node config
    box = nav["obstacle_exclude_boxes"]["left"][0]
    assert box[0] < -1.718 and box[1] > 2.332 and box[2] < -0.888 and box[3] > 0.888  # the whole body


@needs_profile
def test_the_carrier_is_a_chassis_configuration_in_rhizomes_cad():
    yaml = pytest.importorskip("yaml")
    root = spec.rhizome_root()
    if not (root / "src/robot_description/robot_cad.yml").exists():
        pytest.skip("no Rhizome checkout")
    profile = json.loads(PROFILE.read_text())
    base = yaml.safe_load((root / "src/robot_description/robot_cad.yml").read_text())
    cad = fm.cad(base, profile)
    assert base["chassis_configurations"].keys() <= cad["chassis_configurations"].keys()  # nothing removed
    c = cad["chassis_configurations"][fm.CHASSIS]
    assert c["body"] == dict(width=pytest.approx(1.776), length=pytest.approx(4.05))
    assert c["drive"]["trackwidth"] == pytest.approx(1.38)
    assert c["drive"]["motor"] == base["chassis_configurations"]["gen-3.0"]["drive"]["motor"]  # the robot's drive block
    assert c["nav_front"]["x"] == pytest.approx(1.31 - 0.22) and c["nav_left"]["y"] == pytest.approx(0.61)
    assert {"nav_front", "nav_rear", "nav_left", "nav_right", "tool_head"} <= c.keys()
    assert cad["payload_configurations"][fm.PAYLOAD]["payloads"] == {}


@needs_profile
def test_a_track_is_three_stations_behind_two_motors():
    expand = fm.track_references(json.loads(PROFILE.read_text()))
    refs = expand(dict(front_left=[2.0, 10.0], rear_left=[2.0, 30.0], front_right=[-1.0, -5.0], rear_right=[-1.0, -5.0]))
    assert refs["centre_left"] == [pytest.approx(2.0 * 0.29 / 0.225), pytest.approx(20.0)]  # same ground speed
    assert refs["centre_right"] == [pytest.approx(-1.0 * 0.29 / 0.225), pytest.approx(-5.0)]
    assert refs["front_left"] == [2.0, 10.0]


def test_a_narrow_lens_is_resampled_onto_the_common_model_unobserved_outside():
    wide = dict(width=640, height=480, fx=257.4, fy=257.4, cx=319.5, cy=239.5)
    narrow = dict(wide, fx=376.7, fy=376.7)
    assert fm.common_intrinsics([narrow, wide, wide]) == wide
    rows, cols, outside = fm.resample_maps(narrow, wide)
    assert (rows[240, 320], cols[240, 320]) == (240, 320) and not outside[240, 320]
    assert outside[0, 0] and outside[479, 639] and outside[240, 100] and not outside[240, 110]
    assert 0.40 < 1 - outside.mean() < 0.50  # (257.4 / 376.7)^2 of the frame is the narrow lens
    same = fm.resample_maps(wide, wide)
    assert not same[2].any() and (same[0] == np.indices((480, 640))[0]).all()


def test_the_bus_scales_torque_between_drive_control_and_the_carrier():
    from scene_pipeline.isaac_drive_bus import DriveBus

    sent = []
    bus = DriveBus({(0, 12): "front_left"}, lambda name, value: sent.append((name, value)), torque_scale=fm.TORQUE_SCALE)
    bus.sample = dict(wheel_angles=dict(front_left=1.0), wheels=dict(front_left=2.0), wheel_torques=dict(front_left=850.0))
    req = dict(version=1, interface=0, motor_id=12, controller="ODRIVE")
    motor = dict(gear_ratio=6.0, max_torque=42.0, angular_ff_torque=7.0)
    bus.handle(dict(req, op="configure", motor_config=motor,
                    value=dict(mode="VELOCITY", kp=6.3, ki=18.9, max_integrator=42.0, max_torque=42.0)))
    loop = dict(sent)["wheel_loop"]
    assert loop["max_torque"] == pytest.approx(1700.0) and loop["max_integrator"] == pytest.approx(1700.0)
    assert loop["kp"] == pytest.approx(6.3 * 36 / (2 * math.pi) ** 2 * 1700 / 42)
    bus.handle(dict(req, op="enable"))
    feedback = bus.handle(dict(req, op="command", value=dict(mode="VELOCITY", velocity_ref=1.5, torque_ref=7.0)))
    assert dict(sent)["wheels"] == dict(front_left=[1.5, pytest.approx(7.0 * 1700 / 42)])
    assert feedback["torque"] == pytest.approx(21.0) and feedback["velocity"] == 2.0  # speeds are not scaled
    plain = DriveBus({(0, 12): "front_left"}, lambda *a: None)
    assert plain.torque_scale == 1.0  # the rover's bus is unchanged


# ---------------------------------------------------------------- the tool controller's geometry


@pytest.fixture
def executive(tmp_path, monkeypatch):
    """The controller's class with a made-up launch config and no bus."""
    if not PROFILE.exists():
        pytest.skip("the carrier's robot_profile.json is not on this station")
    (tmp_path / "launch.json").write_text(json.dumps(dict(
        rhizome=str(tmp_path), host=str(tmp_path), profile=str(PROFILE), plot=[[-6.0, -3.5], [6.0, 3.5]],
        drum_offset_m=2.35, parked=dict(xy=[-11.0, 0.0], yaw_rad=0.0), clearance_height_m=0.75,
        autonomy_drive_topic="/forest/drive")))
    monkeypatch.setenv("ALAMIN_FOREST_RUN", str(tmp_path))
    spec_ = importlib.util.spec_from_file_location("forest_isaac_nodes_under_test", REPO / "scripts/forest_isaac_nodes.py")
    module = importlib.util.module_from_spec(spec_)
    spec_.loader.exec_module(module)
    import threading

    ex = object.__new__(module.Executive)
    profile = json.loads(PROFILE.read_text())
    ex.np, ex.lock, ex.latest, ex.stamp = np, threading.RLock(), {}, {}
    ex.plot, ex.dx, ex.cutter, ex.ox = module.cfg["plot"], 2.35, profile["cutter"], fm.origin_x(profile)
    (x0, y0), (x1, y1) = profile["footprint_xy_m"]
    ex.footprint, ex.parked, ex.reflex = [[x0 - ex.ox, y0], [x1 - ex.ox, y1]], module.cfg["parked"], True
    ex.tall = None

    def odom(x, y, yaw):
        ex.latest["/odom"] = dict(pose=dict(x=x, y=y, qw=math.cos(yaw / 2), qx=0.0, qy=0.0, qz=math.sin(yaw / 2)))

    ex.set_odom = odom
    return ex


def test_the_site_frame_starts_where_the_machine_is_parked(executive):
    ex = executive
    ex.set_odom(0.0, 0.0, 0.0)
    assert ex.pose() == pytest.approx((-11.0, 0.0, 0.0))
    ex.set_odom(3.0, 0.0, 0.0)
    assert ex.pose() == pytest.approx((-8.0, 0.0, 0.0))
    # A turn on the spot is about the robot origin, 0.22 m ahead of the chassis centre.
    ex.set_odom(3.0, 0.0, math.pi / 2)
    assert ex.pose() == pytest.approx((-8.0 + 0.22, -0.22, math.pi / 2))
    (hx, hy), axis = ex.drum_pose()
    assert (hx, hy) == pytest.approx((-7.78, 2.35 - 0.22)) and axis == pytest.approx((-1.0, 0.0))


def test_leg_waypoints_go_to_local_control_as_robot_origin_points_in_odom(executive):
    ex = executive
    for yaw in (0.0, 1.0, math.pi, -2.0):
        ex.set_odom(1.3, -0.4, yaw)
        x, y, heading = ex.pose()
        assert ex.to_odom((x, y), heading) == pytest.approx((1.3, -0.4))  # where it is, as odometry has it
    assert ex.to_odom((-5.0, 2.0), 0.0) == pytest.approx((6.0, 2.0))
    assert ex.to_odom((-5.0, 2.0), math.pi) == pytest.approx((6.0 - 0.44, 2.0))


def test_with_a_position_fix_the_odom_frame_is_the_plot(executive):
    """`positioning: simulated`: /odom is the robot origin in plot coordinates, and the
    launcher gives the tool controller the identity for its site frame."""
    ex = executive
    ex.parked = dict(xy=[-ex.ox, 0.0], yaw_rad=0.0)  # scripts/run_isaac_forest.sh, simulated
    for x, y, yaw in ((-9.58, 0.0, 0.0), (2.0, -1.5, 2.1)):
        ex.set_odom(x, y, yaw)
        cx, cy, cyaw = ex.pose()
        assert (cx, cy) == pytest.approx((x - ex.ox * math.cos(yaw), y - ex.ox * math.sin(yaw))) and cyaw == pytest.approx(yaw)
        assert ex.to_odom((cx, cy), cyaw) == pytest.approx((x, y))


# ---------------------------------------------------------------- positioning


def test_positioning_is_a_checked_task_setting():
    from scene_pipeline import positioning as P

    params = spec.load("forest-t2").sim["params"]
    got = P.settings(params["positioning"], params["positioning_noise"], seed=3)
    assert got == dict(mode="simulated", seed=3, noise=dict(horizontal_sigma_m=0.02, heading_sigma_deg=0.3,
                                                             correlation_s=30.0))
    assert P.settings("odometry")["noise"] == P.DEFAULT_NOISE  # defaults: RTK-grade
    with pytest.raises(ValueError):
        P.settings("rtk")
    with pytest.raises(ValueError):
        P.settings("simulated", {"sigma": 1.0})
    with pytest.raises(ValueError):
        P.settings("simulated", {"horizontal_sigma_m": -0.01})
    # The rover task does not set it: it stays on the stack's own odometry.
    assert "positioning" not in spec.load("transit-fields-t2").sim["params"]


def chassis(t, x, y, yaw, z=0.48):
    return dict(sim_s=t, xyz=[x, y, z], quat_wxyz=[math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])


def yaw_of(pose):
    return math.atan2(2 * (pose["qw"] * pose["qz"] + pose["qx"] * pose["qy"]), 1 - 2 * (pose["qy"] ** 2 + pose["qz"] ** 2))


def test_a_noiseless_fix_is_the_robot_origins_true_pose_and_speed():
    from scene_pipeline.positioning import Simulated

    fix = Simulated(origin_x=0.22)
    first = fix.odometry(chassis(10.0, -9.8, 1.0, math.pi / 2))
    assert first["pose"]["frame"] == "odom" and first["twist"] == dict(v=0.0, w=0.0)
    assert (first["pose"]["x"], first["pose"]["y"]) == pytest.approx((-9.8, 1.22))  # 0.22 m ahead, facing north
    assert first["pose"]["z"] == 0.0 and yaw_of(first["pose"]) == pytest.approx(math.pi / 2)
    for k in range(1, 21):  # 0.4 m/s north, turning at 0.2 rad/s
        out = fix.odometry(chassis(10.0 + 0.01 * k, -9.8, 1.0 + 0.004 * k, math.pi / 2 + 0.002 * k, z=0.48 + 0.001 * k))
    assert out["twist"]["v"] == pytest.approx(0.4, abs=0.02) and out["twist"]["w"] == pytest.approx(0.2, abs=1e-6)
    assert out["pose"]["z"] == pytest.approx(0.02)  # height above where it started


def test_the_fix_errs_slowly_within_its_sigma_and_by_seed():
    from scene_pipeline.positioning import DEFAULT_NOISE, Simulated

    def run(seed, seconds=3000.0, step=0.5):
        fix = Simulated(origin_x=0.0, seed=seed, **DEFAULT_NOISE)
        errors = []
        for k in range(int(seconds / step)):
            p = fix.odometry(chassis(k * step, 1.0, -2.0, 0.3))["pose"]
            errors.append((p["x"] - 1.0, p["y"] + 2.0, yaw_of(p) - 0.3))
        return np.array(errors)

    e = run(1)
    assert np.std(e[:, 0]) == pytest.approx(0.02, rel=0.25) and np.std(e[:, 1]) == pytest.approx(0.02, rel=0.25)
    assert np.degrees(np.std(e[:, 2])) == pytest.approx(0.3, rel=0.25)
    assert abs(e[:, :2]).max() < 0.10  # five sigma: never decimetres
    # Slow: half a second on, the error has moved by a small part of a sigma; 30 s on it is
    # correlated at about 1/e; minutes on, not at all.
    assert np.std(np.diff(e[:, 0])) < 0.004
    lag = lambda n: float(np.corrcoef(e[:-n, 0], e[n:, 0])[0, 1])
    assert lag(60) == pytest.approx(math.exp(-1), abs=0.15) and abs(lag(1200)) < 0.15
    assert np.array_equal(run(1, 60.0), run(1, 60.0)) and not np.array_equal(run(1, 60.0), run(2, 60.0))
    # At the simulator's 100 Hz the same process: no jitter between samples.
    fine = run(4, 20.0, 0.01)
    assert abs(np.diff(fine[:, 0])).max() < 0.002


def test_the_task_gives_every_arm_the_same_positioning(monkeypatch, tmp_path):
    """The setting is the task's, read from its params into the stack's environment: no arm
    and no reference path sets or bypasses it."""
    from agent_evals.tasks import forest_isaac

    task = (REPO / "src/agent_evals/tasks/forest_isaac.py").read_text()
    assert task.count("ALAMIN_POSITIONING") == 1 and "positioning" not in spec.arm_params("oracle")
    launcher = (REPO / "scripts/run_isaac_forest.sh").read_text()
    assert "ALAMIN_POSITIONING" in launcher and "positioning=positioning" in launcher
    assert set(forest_isaac.BUS_PROMPT) == {"simulated", "odometry"}


def test_the_node_joins_the_tasks_bus_when_it_names_one(tmp_path, monkeypatch):
    """An arm that runs ai_agent on forest-t2 is a node of the stack's rover device; a task
    without a stack keeps the node's own relay."""
    from agent_evals.arms import node

    monkeypatch.setattr(node.specs, "station", lambda: tmp_path)
    run, rhizome, stack = tmp_path / "run", tmp_path / "rhizome", tmp_path / "s"
    bus = dict(stack=str(stack), device="devices/0", config=str(stack / "config-0"))
    cmd, env = node.command(run, rhizome, bus)
    assert cmd[cmd.index("--chdir") + 1] == str(stack / "devices/0")
    at = cmd.index(str(stack))
    assert cmd[at - 1] == "--bind" and cmd[at + 1] == str(stack)
    assert env["AIGEN_DEVICE"] == "rover" and env["AIGEN_HOST_DEVICE_INDEX"] == "0"
    assert env["AIGEN_CONFIG_PATH"].split(":")[0] == str(stack / "config-0")
    cmd, env = node.command(tmp_path / "run2", rhizome)
    assert cmd[cmd.index("--chdir") + 1] == "/tmp" and env["AIGEN_DEVICE"] == "dev_machine"
    # The task names its bus and the node's own tools that stay beside the machine's.
    task = (REPO / "src/agent_evals/tasks/forest_isaac.py").read_text()
    assert 'd["bus"] = dict(stack=str(self.stack.dir)' in task
    from agent_evals.tasks.forest_isaac import BUS_ROBOT_TOOLS

    # ... which are the rover's: its state and events, its driving and its camera tools.
    assert set(BUS_ROBOT_TOOLS) == {"robot_state", "wait_for_event", "gemini_describe", "push_waypoints",
                                    "drive_toward", "turn", "scan", "stop", "grab_frame", "pixel_to_ground",
                                    "elevation_view", "gemini_points"}
    # What the node reads under its own /tmp that is the stack's is linked there.
    run3 = tmp_path / "run3"
    bus["tmp"] = {"combo": str(stack / "ipc/rover/combo"),
                  "nav_model_elevation.jpg": str(stack / "runtime/nav_model_elevation.jpg")}
    node.command(run3, rhizome, bus)
    assert os.readlink(run3 / "runtime/combo") == str(stack / "ipc/rover/combo")
    assert os.readlink(run3 / "runtime/nav_model_elevation.jpg") == str(stack / "runtime/nav_model_elevation.jpg")
    assert '"combo": str(self.stack.dir / "ipc/rover/combo")' in task
    # Every arm of evals/arms.yaml reaches the task through that one launcher.
    from agent_evals import runner

    arms = runner.arms()
    for name in ("node", "stock", *spec.harness_arms()):
        launcher = runner.launch(name, {"bus": bus})
        assert launcher is arms[name] or (launcher.func is node.run and launcher.keywords == arms[name].keywords)


def test_the_drum_gate_keeps_the_whole_drum_inside_the_plot(executive):
    ex = executive

    def at(x, y, yaw=0.0):  # chassis centre in plot coordinates
        ex.set_odom(*ex.to_odom((x, y), yaw), yaw)
        return ex._gate()

    assert at(-6.0, 0.0) and at(3.4, 2.7)  # drum centre 2.35 ahead: -3.65 and 5.75
    assert not at(-8.4, 0.0)  # drum centre at -6.05
    assert not at(0.0, 2.8)  # the drum's north end at 3.54
    assert not at(3.5, 0.0)  # drum centre at 5.85: its shell crosses the east end


def test_the_pivot_guard_and_nearest_cells_come_from_nav_models_tall_cell_map(executive):
    ex = executive
    ex.set_odom(0.0, 0.0, 0.0)
    now = __import__("time").monotonic()
    ex.stamp.update({"nav_model/obstacle_health": now, "/nav_model/prediction": now, "/nav_model/seen": now})
    ex.latest.update({"/vision/obstacle": dict(is_obstacle_detected_front=True, is_obstacle_detected_rear=False),
                      "nav_model/health": dict(invariant_failures=[]), "/nav_model/prediction": {}})
    size, cell = 256, 0.05
    mask = np.zeros((size, size), bool)

    def mark(x, y):  # robot at the map's centre; row is x, column is y
        mask[int(round(x / cell + size / 2)), int(round(y / cell + size / 2))] = True

    mark(2.0, 1.4)  # ahead on the left, beside the head: the nose swings into it turning left
    mark(0.0, 0.0)  # inside the body: its own returns, ignored
    ex.tall = dict(mask=mask, origin=(0.0, 0.0), cell=cell, size=size)
    g = ex.grid()
    assert g["blocked"] and not g["reverse_blocked"] and g["warm"]
    assert g["pivot_left_blocked"] and not g["pivot_right_blocked"] and g["pivot_blocked"]
    assert g["nearest_tall_cell_horizontal_range_m"]["left"] == pytest.approx(math.hypot(2.0, 1.4), abs=0.06)
    assert g["nearest_tall_cell_horizontal_range_m"]["forward"] is None and g["tall_cells"] == 1
    ex.grid_stops = {}
    assert ex.guard(0.0, 0.3) == "pivot grid stop" and ex.guard(0.0, -0.3) is None
    assert ex.guard(0.3, 0.0) == "forward grid stop" and ex.guard(-0.3, 0.0) is None
    ex.reflex = False
    assert ex.guard(0.3, 0.0) is None and ex.guard(0.0, 0.3) is None  # reflex off: nothing guards


def test_a_grid_stop_reads_the_same_whichever_guard_made_it(executive):
    """Forward and rear stops are drive_control's on /vision/obstacle; a turn is refused by the
    tool controller from the tall-cell map. The tool result names all three in one shape."""
    ex = executive
    ex.set_odom(0.0, 0.0, 0.0)
    now = __import__("time").monotonic()
    ex.stamp.update({"nav_model/obstacle_health": now, "/nav_model/prediction": now, "/nav_model/seen": now})
    ex.latest.update({
        "/vision/obstacle": dict(is_obstacle_detected_front=True, is_obstacle_detected_rear=True),
        "nav_model/health": dict(invariant_failures=[]),
        "/nav_model/prediction": dict(obstacle_fwd=dict(nearest=dict(x=3.1, y=-0.6, z=1.4)),
                                      obstacle_rev=dict(nearest=dict(x=-0.0, y=-0.0, z=0.0)))})
    size, cell = 256, 0.05
    mask = np.zeros((size, size), bool)
    mask[int(round(2.0 / cell + size / 2)), int(round(1.4 / cell + size / 2))] = True  # ahead on the left
    ex.tall = dict(mask=mask, origin=(0.0, 0.0), cell=cell, size=size)
    ex.grid_stops = {}
    stops = {}
    for why, (v, w) in (("forward grid stop", (0.3, 0.0)), ("rear grid stop", (-0.3, 0.0)),
                        ("pivot grid stop", (0.0, 0.3))):
        assert ex.guard(v, w) == why
        stops[why] = ex.stopped
    flags = {"front_blocked", "rear_blocked", "pivot_left_blocked", "pivot_right_blocked"}
    for stop in stops.values():
        assert {"motion", "obstacle_event"} | flags <= set(stop)
        assert stop["front_blocked"] and stop["rear_blocked"] and stop["pivot_left_blocked"]
    assert [s["motion"] for s in stops.values()] == ["forward", "reverse", "pivot left"]
    # The node reports the first two as `obstacle` events; nothing reports a refused turn.
    assert [s["obstacle_event"] for s in stops.values()] == [True, True, False]
    # The nearest thing in the way, in the event's own fields (ai_agent.progress.obstacle_event).
    assert stops["forward grid stop"]["nearest"] == dict(x_m=3.1, y_m=-0.6, height_m=1.4, side="right")
    assert "nearest" not in stops["rear grid stop"]  # the stack named no point
    near = stops["pivot grid stop"]["nearest"]
    assert near["side"] == "left" and (near["x_m"], near["y_m"]) == pytest.approx((2.0, 1.4), abs=0.06)
    assert ex.grid()["pivot_left_nearest"] == near


class _Moves:
    """The controller's legs and turns, carried out exactly but for a leg stopping 0.18 m
    short of its target the way it came (as the real ones do), on a pose of its own."""

    def __init__(self, ex, x, y, yaw):
        self.ex, self.at, self.log = ex, [x, y, yaw], []
        ex.pose = lambda: tuple(self.at)
        ex.halt = lambda: None
        ex.face = self.face
        ex.drive = self.drive
        ex.out_of_time = lambda: False

    def face(self, angle, tolerance=0.045, limit_s=40.0):
        self.log.append(("face", round(math.degrees(angle)), tolerance))
        self.at[2] = angle

    def drive(self, target, reverse=False, cut=False, along=None):
        x, y, _ = self.at
        if along is None:
            d = math.dist((x, y), target)
            ux, uy = (target[0] - x) / d, (target[1] - y) / d
        else:  # onto the line through the target, and along it
            ux, uy = math.cos(along), math.sin(along)
        self.log.append(("drive", tuple(round(c, 2) for c in target), "line" if along is not None else "direct"))
        self.at[:2] = target[0] - 0.18 * ux, target[1] - 0.18 * uy
        return "arrived"


def test_a_strip_is_staged_onto_its_line_not_to_a_point_near_it(executive):
    ex = executive
    start = (-8.35, 1.38)  # the chassis centre for a strip at y 1.38 from x -6, heading east
    # From the south-west, as the episode came: a leg straight to the staging point stopped
    # 0.18 m short of the line. Now: to the line a run-in behind, a turn, and along the line.
    moves = _Moves(ex, -8.44, 0.60, math.pi)
    why, staging = ex.stage(start, 0.0)
    assert why == "arrived" and staging["tries"] == 1
    assert [m[:2] for m in moves.log] == [("face", 151), ("drive", (-9.85, 1.38)), ("face", 0),
                                          ("drive", start), ("face", 0)]
    assert moves.log[1][2] == "direct" and moves.log[3][2] == "line"
    assert moves.log[2][2] == moves.log[4][2] == ex.ALIGNED_RAD < 0.045  # tighter than a transit's turn
    ahead, left, turned = ex.off_line(start, 0.0)
    assert left == pytest.approx(0.0, abs=1e-9) and turned == 0.0 and ahead == pytest.approx(-0.18)
    assert staging["left_m"] == 0.0 and staging["heading_error_deg"] == 0.0

    # Already on the line with a run-in ahead of it (where the reference parks): no detour.
    moves = _Moves(ex, -9.8, 1.30, math.pi / 2)
    assert ex.stage(start, 0.0)[0] == "arrived"
    assert [m[:2] for m in moves.log] == [("face", 0), ("drive", start), ("face", 0)]

    # Westward strips mirror it: the run-in is east of the start.
    moves = _Moves(ex, 3.0, 0.0, 0.0)
    assert ex.stage((8.35, -1.0), math.pi)[0] == "arrived"
    assert moves.log[1][:2] == ("drive", (9.85, -1.0)) and moves.log[3] == ("drive", (8.35, -1.0), "line")


def test_staging_goes_round_again_once_if_it_stands_off_the_line_and_passes_a_stop_on(executive):
    ex = executive
    start = (-8.35, 0.0)
    moves = _Moves(ex, -11.0, 0.0, 0.0)
    drive = moves.drive

    def slipping(target, reverse=False, cut=False, along=None):
        why = drive(target, reverse, cut, along)
        if along is not None:
            moves.at[1] += 0.12  # the run-in leaves it 0.12 m off the line, every time
        return why

    ex.drive = slipping
    why, staging = ex.stage(start, 0.0)
    assert why == "arrived" and staging["tries"] == 2 and staging["left_m"] == pytest.approx(0.12)
    assert sum(m[0] == "drive" and m[2] == "line" for m in moves.log) == 2  # and no third

    moves = _Moves(ex, -8.44, 0.60, math.pi)
    ex.face = lambda angle, tolerance=0.045, limit_s=40.0: "pivot grid stop"
    assert ex.stage(start, 0.0)[0] == "pivot grid stop" and not [m for m in moves.log if m[0] == "drive"]


def test_a_leg_along_a_line_gives_local_control_the_line_not_the_way_from_here(executive):
    ex = executive
    ex.parked = dict(xy=[-ex.ox, 0.0], yaw_rad=0.0)  # a position fix: odom is the plot
    ex.set_odom(*ex.to_odom((-8.50, 1.50), 0.0), 0.0)  # 0.12 m left of the line y = 1.38
    sent = []
    ex.core = type("Core", (), {"WaypointsMsg": staticmethod(lambda d: d)})
    ex.outbox, ex.mode, ex.turn, ex.cut = sent, "stop", 0.0, False
    ex.out_of_time = lambda: True  # the leg ends at once: only what it asked for matters here
    ex.halt = lambda: None
    ex.drive((-4.0, 1.38), cut=True, along=0.0)
    (topic, msg), = sent
    a, b = (w["point"] for w in msg["waypoints"])
    # Both points on the strip's line (as robot-origin points, 0.22 m ahead), the first behind the machine.
    assert topic == "/nav/goals" and a["y"] == pytest.approx(1.38) and b["y"] == pytest.approx(1.38)
    assert b["x"] == pytest.approx(-4.0 + ex.ox) and a["x"] == pytest.approx(-9.5 + ex.ox)
    sent.clear()
    ex.drive((-4.0, 1.38))  # a plain leg starts where the machine stands
    assert sent[0][1]["waypoints"][0]["point"]["y"] == pytest.approx(1.50, abs=0.01)


# ---------------------------------------------------------------- the node's own driving on the carrier


def _controller(ex):
    """The fixture's controller with what its operations and its bus thread keep."""
    import threading
    import time

    ex.motion, ex.running, ex.foreign, ex.waypoints = threading.Lock(), None, None, False
    ex.sent, ex.sent_at, ex.outbox, ex.deadline_sim_s, ex.sim_s = None, -math.inf, [], math.inf, 10.0
    ex.mode, ex.turn, ex.raw, ex.cut, ex.grid_stops, ex.stopped = "stop", 0.0, (0.0, 0.0), False, {}, None
    ex.core = type("core", (), {"WaypointsMsg": staticmethod(lambda d: d)})
    ex.halted = []
    ex.halt = lambda: (ex.set("stop", cut=False), ex.goals(), ex.halted.append(time.monotonic()))
    ex.state = lambda **extra: dict(extra)
    return ex


def _goals(points):
    point = lambda x, y: type("W", (), {"point": type("P", (), {"x": x, "y": y})})
    return type("M", (), {"waypoints": [point(*p) for p in points]})


def test_goals_that_are_not_the_controllers_are_the_nodes(executive):
    """/nav/goals carries the controller's own legs and the node's pushes: the controller
    tells them apart, and so knows when waypoints of the node's are out."""
    ex = _controller(executive)
    ex._on_goals(_goals([(1.0, 2.0), (3.0, 2.0)]))
    assert ex.waypoints and ex.foreign is None  # the node's, with no operation running
    ex.goals([dict(point=dict(x=0.5, y=0.0, frame="odom")), dict(point=dict(x=4.0, y=0.0, frame="odom"))])
    ex._on_goals(_goals([(0.5, 0.0), (4.0, 0.0)]))  # its own, heard back
    assert not ex.waypoints
    ex.running = "transit"
    ex._on_goals(_goals([(9.0, 9.0)]))
    assert ex.waypoints and ex.foreign == "waypoints from another source"
    ex.goals()
    ex._on_goals(_goals([]))  # its own clearing
    assert not ex.waypoints and ex.foreign == "waypoints from another source"
    ex.foreign, ex.sent_at = None, -math.inf
    ex._on_goals(_goals([]))  # the node's `stop` during a leg
    assert ex.foreign == "goals cleared"


def test_one_motion_command_at_a_time(executive):
    """An operation that starts over the node's waypoints clears them and says so; a second
    operation while one runs is refused; the drum switch is refused then too."""
    ex = _controller(executive)
    ran = []

    def operate(op, args):
        ran.append((op, ex.running, ex.cut))
        busy = ex.call("transit", dict(x_m=0.0, y_m=0.0))
        assert busy["reason"].startswith("refused: turn is running") and ex.running == "turn"
        assert ex.call("set_drum", dict(on=True))["reason"].startswith("refused")
        return dict(reason="turned")

    ex.operate = operate
    ex.waypoints = True
    assert ex.call("set_drum", dict(on=True))["reason"] == "drum switched on" and ex.cut
    answer = ex.call("turn", dict(bearing_deg=90.0, deadline_sim_s=500.0))
    assert ran == [("turn", "turn", False)]  # the drum is off before any operation moves
    assert answer == dict(reason="turned", waypoints_cancelled=True) and len(ex.halted) == 1
    assert ex.running is None and not ex.motion.locked() and ex.deadline_sim_s == 500.0
    ex.sim_s = 501.0  # the work order's machine time is over
    assert "used up" in ex.call("transit", dict(x_m=0.0, y_m=0.0))["reason"] and len(ran) == 1
    assert ex.call("nonsense", {}) == {"error": "unknown operation nonsense"}


def test_idle_the_controller_relays_local_control_for_the_nodes_goals(executive, monkeypatch):
    """With no operation of its own running, the AUTONOMY command is local_control's, so the
    node's pushes move the machine; during one it is that operation's alone; and after the
    work order's time neither the relay nor the drum runs."""
    import time

    ex = _controller(executive)
    sent = []
    ex.tool = type("S", (), {"recv": lambda self, n: (_ for _ in ()).throw(BlockingIOError())})()
    ex.commands = type("S", (), {"sendto": lambda self, data, addr: sent.append(json.loads(data))})()
    ex.core = type("core", (), {"DriveCtrlMsg": staticmethod(lambda d: d)})
    published = []
    ex.node = type("N", (), {"Publish": lambda self, topic, msg: published.append((topic, msg))})()
    ex.drum_rad_s, ex.tool_wall = 0.0, 0.0
    ex.set_odom(*ex.to_odom((0.0, 0.0), 0.0), 0.0)
    ex.latest["/nav/drive"], ex.stamp["/nav/drive"] = dict(lin=0.4, ang=0.1), time.monotonic()
    ex._tick()
    assert published[-1] == ("/forest/drive", dict(lin=0.4, ang=0.1))
    ex.running = "turn"  # an operation at rest between its steps commands nothing
    ex._tick()
    assert published[-1][1] == dict(lin=0.0, ang=0.0)
    ex.running, ex.cut = None, True
    ex._tick()
    assert sent[-1]["value"] is True and published[-1][1]["lin"] == 0.4
    ex.deadline_sim_s = 5.0
    ex._tick()
    assert sent[-1]["value"] is False and published[-1][1] == dict(lin=0.0, ang=0.0)
    ex.deadline_sim_s = math.inf
    ex.stamp["/nav/drive"] = time.monotonic() - 1.0  # local_control gone quiet: nothing relayed
    ex._tick()
    assert published[-1][1] == dict(lin=0.0, ang=0.0)


def test_the_nodes_turn_is_the_controllers_pivot_with_its_guard(executive):
    ex = _controller(executive)
    at = [0.0, 0.0, 0.5]
    ex.pose = lambda: tuple(at)
    faced = []

    def face(angle, tolerance=0.045, limit_s=40.0):
        faced.append(angle)
        at[2] = angle - 0.01
        return None

    ex.face = face
    answer = ex.call("turn", dict(bearing_deg=-90.0))
    assert faced == [pytest.approx(0.5 - math.pi / 2)]
    assert answer["reason"] == "turned" and answer["turned_deg"] == pytest.approx(-90.6, abs=0.05)

    def refused(angle, tolerance=0.045, limit_s=40.0):
        ex.stopped = dict(motion="pivot left")
        return "pivot grid stop"

    ex.face = refused
    answer = ex.call("turn", dict(bearing_deg=90.0))
    assert answer["reason"] == "pivot grid stop" and answer["grid_stop"] == dict(motion="pivot left")
    assert answer["turned_deg"] == pytest.approx(0.0, abs=0.01)


def test_a_strip_is_not_offered_where_the_gate_would_hold_the_drum_off():
    """The drum's gate has no margin, so a strip whose drum end is on the plot's edge is cut
    only while positioning happens to err inwards. The tool offers what the reference plans:
    the outer lane 0.06 m inside (scripts/forest_plot.py LANE_EDGE)."""
    from agent_evals.tasks import forest_isaac

    plot = (REPO / "scripts/forest_plot.py").read_text()
    assert "LANE_EDGE = PLOT[1, 1] - DRUM_HALF - 0.06" in plot and forest_isaac.EDGE_MARGIN_M == 0.06
    offered = [t for t in forest_common.mission_tools(True) if t["name"] == "treat_strip"][0]["description"]
    assert forest_isaac.EDGE[0] in offered  # what the shared description says, replaced on this task
    assert "2.70" in forest_isaac.EDGE[1] and "2.76" not in forest_isaac.EDGE[1]
    task = (REPO / "src/agent_evals/tasks/forest_isaac.py").read_text()
    assert "limit_y = self.plot[1, 1] - 0.74 - EDGE_MARGIN_M" in task and ".replace(*EDGE)" in task
    assert forest_common.OUTSIDE_LIMIT_M2 == 0.25  # scoring is as it was


def test_services_are_served_and_logged_but_not_offered(tmp_path):
    """A host's call for one of the node's own tools (the carrier's `turn`) goes through the
    task like a tool call, and the model is never shown it."""
    import threading

    from agent_evals import protocol

    class Task(protocol.SimTask):
        tools = [protocol.tool("look", "Look.")]
        services = [protocol.tool("turn", "", {"bearing_deg": {"type": "number"}}, acts=True)]

        def mission(self):
            return "m"

        def call(self, name, args):
            return {"called": name, **args}

        def score(self):
            return {"success": True}

    task = Task(tmp_path, 0)
    import time
    thread = threading.Thread(target=protocol.serve, args=(task,), daemon=True)
    thread.start()
    deadline = time.monotonic() + 5
    while not (tmp_path / protocol.SOCKET).exists():
        assert thread.is_alive() and time.monotonic() < deadline, "simulator failed to bind its socket"
        time.sleep(0.01)
    assert [d["name"] for d in protocol.request(tmp_path, "describe")["tools"]] == ["look", "mission_report"]
    assert json.loads(protocol.call_tool(tmp_path, "turn", {"bearing_deg": 90})[0]["text"])["called"] == "turn"
    assert "unknown tool" in protocol.call_tool(tmp_path, "other", {})[0]["text"]
    protocol.request(tmp_path, "finish", reply="")
    thread.join()
    assert task.actions == 1 and json.loads((tmp_path / "calls.jsonl").read_text())["tool"] == "turn"
