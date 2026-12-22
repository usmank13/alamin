"""The dump truck as a Rhizome machine: its description, its drive train, its grid coverage."""

import json
import math
import os
import sys
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from scene_pipeline import truck_machine as tm  # noqa: E402

VEHICLE = json.loads((REPO / "src/sim_harness/vehicle_configs/rivera_adt.json").read_text())


def test_the_drive_train_inverts_drive_controls_wheel_speeds():
    names = ("front_left", "front_right", "rear_left", "rear_right")
    for v, w in ((1.2, 0.0), (0.8, 0.1), (-0.8, -0.07), (0.0, 0.0)):
        refs = {k: [rate, 0.0] for k, rate in tm.wheel_speeds(v, w, names).items()}
        got = tm.twist(refs)
        assert got == pytest.approx((v, w), abs=1e-9)
    # Forward: left motors turn positive, right motors negative (the Gen 3's motor signs).
    forward = tm.wheel_speeds(1.0, 0.0, names)
    assert forward["front_left"] > 0 > forward["front_right"]


def test_a_yaw_rate_becomes_a_steering_angle_and_never_a_turn_on_the_spot():
    v, angle = tm.steer(1.0, 1.0 * math.tan(0.3) / 5.3, 5.3)
    assert (v, angle) == pytest.approx((1.0, 0.3))
    assert tm.steer(1.0, 2.0, 5.3)[1] == pytest.approx(tm.DRIVER["max_steer_rad"])  # limited
    assert tm.steer(0.0, 0.5, 5.3) == (0.0, 0.0)
    # In reverse the same yaw rate needs the opposite steering angle.
    assert tm.steer(-1.0, 0.05, 5.3)[1] < 0 < tm.steer(1.0, 0.05, 5.3)[1]


def test_the_profile_carries_the_trucks_body_wheels_and_retrofit_cameras():
    p = tm.profile(VEHICLE)
    g = tm.geometry(p)
    assert (g["front"], g["rear"], g["half_width"]) == pytest.approx((6.7, 6.2, 1.83))
    assert g["origin_x"] == 0 and g["wheelbase"] == pytest.approx(VEHICLE["drive"]["wheelbase_m"])
    assert set(p["cameras"]) == {"nav_front", "nav_rear", "nav_left", "nav_right"}
    assert [w["id"] for w in tm.corner_wheels(p)] == ["front_left", "front_right", "rear_left", "rear_right"]
    cfg = tm.nav_model_config(p)
    assert cfg["cameras"] == ["front", "rear", "left", "right"] and cfg["drive"] is False
    assert cfg["body_front_m"] == pytest.approx(6.7) and cfg["body_rear_m"] == pytest.approx(6.2)
    box = cfg["obstacle_exclude_boxes"]["front"][0]
    assert box[0] < -6.2 and box[1] > 6.7 and box[5] >= 5.74  # the body with its bed raised


def test_the_truck_is_added_to_rhizomes_cad_under_its_own_names():
    root = os.environ.get("RHIZOME_ROOT")
    if not root:
        pytest.skip("needs RHIZOME_ROOT")
    base = yaml.safe_load((Path(root) / "src/robot_description/robot_cad.yml").read_text())
    out = tm.cad(base, tm.profile(VEHICLE))
    chassis = out["chassis_configurations"][tm.CHASSIS]
    assert "forest-masticator" not in out["chassis_configurations"]
    assert chassis["body"]["length"] == pytest.approx(12.9) and chassis["drive"]["trackwidth"] == tm.TRACK_WIDTH_M
    assert chassis["wheel"]["effective_radius"] == tm.WHEEL_RADIUS_M
    front = chassis["nav_front"]
    assert (front["x"], front["z"]) == pytest.approx((6.7, 1.9))


def test_the_retrofit_cameras_see_the_ground_past_each_end_inside_the_large_grid():
    from haul_grid_coverage import coverage

    large = dict(half=12.8, reach=6.5)
    for cam in VEHICLE["nav_cameras"]:
        seen = coverage(cam, large["half"], VEHICLE["body_m"], large["reach"])
        assert seen["seen_past_body_m"] > 4.5 and seen["ground_from_m"] - seen["body_end_m"] < 0.8
    # The truck's high cameras on the standard 12.8 m grid: nothing past the front or the rear.
    for cam in VEHICLE["cameras"]:
        if cam["name"] in ("front", "rear"):
            assert coverage(cam, 6.4, VEHICLE["body_m"], 5.0)["seen_past_body_m"] == 0
