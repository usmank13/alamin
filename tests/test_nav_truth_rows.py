"""scene_pipeline.nav_truth_rows: true crop rows in nav_model's prediction format, checked
against nav_model's own GroundProjector (from RHIZOME_ROOT, read only)."""

import ast
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scene_pipeline import nav_truth_rows as T

RHIZOME = Path(os.environ.get("RHIZOME_ROOT", Path.home() / "construction-sim/worktrees/rhizome-robot"))
K = (380.0, 380.0, 320.0, 240.0)  # fx, fy, cx, cy at 640 x 480
SIZE = (640, 480)
GROUND_Z = -0.87  # robot frame


@pytest.fixture(scope="module")
def nav_camera():
    if not (RHIZOME / "src/nav_model/nav_camera.py").exists():
        pytest.skip("no Rhizome checkout")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(RHIZOME / "src"))
    try:
        from nav_model import nav_camera
    finally:
        sys.path.remove(str(RHIZOME / "src"))
    return nav_camera


def camera_pose(facing, pitch_deg=30.0, x=0.45, z=0.25):
    """(R_cam_robot, t_cam_robot) of a nav camera looking along robot +x (front) or -x
    (rear), pitched down; OpenCV axes (x right, y down, z optical)."""
    p = math.radians(pitch_deg)
    s = 1.0 if facing == "front" else -1.0
    zc = np.array([s * math.cos(p), 0.0, -math.sin(p)])   # optical axis
    xc = np.array([0.0, -s, 0.0])                        # image right
    yc = np.cross(zc, xc)                                # image down
    return np.column_stack((xc, yc, zc)), np.array([s * x, 0.0, z])


def projector(nav_camera, facing):
    R, t = camera_pose(facing)
    return nav_camera.GroundProjector(nav_camera.CameraModel(
        name=f"nav_{facing}", fx=K[0], fy=K[1], cx=K[2], cy=K[3], width=SIZE[0], height=SIZE[1],
        R_cam_robot=R, t_cam_robot=t, ground_z=GROUND_Z))


def observe(proj, near, far):
    return proj.row_observation(near, far, heading_sample_v=0.55, min_baseline_m=1.0, max_range_m=4.0)


def test_a_row_round_trips_through_nav_models_projector(nav_camera):
    proj = projector(nav_camera, "front")
    R, t = camera_pose("front")
    seen = T.image_row((-5.0, 0.38), (20.0, 0.38), GROUND_Z, R, t, K, SIZE)  # robot at the odom origin
    assert seen is not None
    near, far = seen
    assert near[1] == pytest.approx(1.0) and far[1] < near[1]  # enters at the bottom edge
    ob = observe(proj, near, far)
    assert ob is not None
    near_robot, heading = ob
    bottom, _ = proj.pixel_to_ground([[near[0] * SIZE[0], SIZE[1]]])
    assert near_robot[1] == pytest.approx(0.38, abs=1e-6)
    assert near_robot[0] == pytest.approx(bottom[0][0], abs=1e-6)
    assert heading == pytest.approx(0.0, abs=1e-6)


def test_the_vanishing_point_gives_the_row_heading(nav_camera):
    proj = projector(nav_camera, "front")
    R, _ = camera_pose("front")
    yaw = math.radians(10)
    vp = T.vanishing_point((math.cos(yaw), math.sin(yaw)), R, K, SIZE)
    assert proj.vp_heading(vp) == pytest.approx(yaw, abs=1e-9)


@pytest.mark.parametrize("facing", ["front", "rear"])
def test_the_straddled_rows_fill_the_left_and_right_slots(nav_camera, facing):
    proj = projector(nav_camera, facing)
    R, t = camera_pose(facing)
    rows = [((-10.0, y), (10.0, y)) for y in (-1.14, -0.38, 0.38, 1.14)]
    pred = SimpleNamespace(row_vis_prob=np.zeros(3))
    T.truth_prediction(pred, rows, 2, R, t, np.eye(3), np.zeros(3), K, SIZE, GROUND_Z)
    assert pred.row_mask.tolist() == [1.0, 0.0, 1.0]
    assert pred.row_visible.tolist() == [True, False, True]
    lateral = {}
    for slot in (0, 2):
        near_robot, _ = observe(proj, pred.row_pts[slot, 0], pred.row_pts[slot, 1])
        lateral[proj.robot_slot(slot)] = round(float(near_robot[1]), 6)
    # Whatever the camera, nav_model's robot LEFT slot (0) holds the row on the robot's left.
    assert lateral == {0: 0.38, 2: -0.38}
    assert proj.mirrored() is (facing == "rear")
    assert pred.vp_sigma[0] * SIZE[0] == pytest.approx(T.VP_SIGMA_GOOD_PX)


def test_arrangements_one_and_three_use_the_nearest_row_in_the_centre():
    rows = [((-10.0, y), (10.0, y)) for y in (-0.76, 0.05, 0.81)]
    assert T.straddled(rows, (0.0, 0.0), 0.0, 1) == {0: 1}
    assert T.straddled(rows, (0.0, 0.0), 0.0, 3) == {0: 1, 1: 2, -1: 0}
    assert T.straddled(rows, (0.0, 0.0), math.pi, 2) == {1: 0, -1: 1}  # heading -x: left is -y
    with pytest.raises(ValueError):
        T.straddled(rows, (0.0, 0.0), 0.0, 0)


def test_rows_end_where_the_crop_ends(nav_camera):
    proj = projector(nav_camera, "front")
    R, t = camera_pose("front")
    bottom, _ = proj.pixel_to_ground([[SIZE[0] / 2, SIZE[1]]])
    first_ground_x = float(bottom[0][0])  # nearest ground the camera images, ahead of the robot
    assert T.image_row((-5.0, 0.38), (first_ground_x - 0.2, 0.38), GROUND_Z, R, t, K, SIZE) is None
    assert T.image_row((-5.0, 0.38), (-0.5, 0.38), GROUND_Z, R, t, K, SIZE) is None  # behind the camera
    near, far = T.image_row((-5.0, 0.38), (3.0, 0.38), GROUND_Z, R, t, K, SIZE)
    end, ok = proj.pixel_to_ground(proj.to_px(far))
    assert ok[0] and end[0] == pytest.approx([3.0, 0.38], abs=1e-6)
    pred = SimpleNamespace(row_vis_prob=np.zeros(3))
    rows = [((-10.0, 0.38), (first_ground_x - 0.2, 0.38)), ((-10.0, -0.38), (10.0, -0.38))]
    T.truth_prediction(pred, rows, 2, R, t, np.eye(3), np.zeros(3), K, SIZE, GROUND_Z)
    assert pred.row_visible.tolist() == [False, False, True]  # the ended row is gone, its slot empty


def test_the_wrapper_replaces_only_rows_and_vp():
    class Package:
        width, height, post, max_rows = 640, 480, "post", 3

        def __init__(self):
            self.sets = []

        def set(self, key, value):
            self.sets.append((key, value))

        def set_intrinsics(self, cx, cy, fx, fy):
            self.sets.append(("intrinsics", (cx, cy, fx, fy)))

        def infer(self, images, depths, arrangement, transforms, path_xy=None, speed_mps=0.0):
            preds = [SimpleNamespace(vp_uv=np.array([0.1, 0.2]), vp_sigma=np.array([0.3, 0.3]),
                                     row_pts=np.full((3, 2, 2), 0.7), row_vis_prob=np.array([0.9, 0.1, 0.8]),
                                     row_visible=np.array([True, False, True]), row_mask=np.ones(3),
                                     obstacle_prob=0.42, obstacle_detected=True, obstacle_map=np.ones((30, 40)))]
            return preds, "decision", 12.5

    R, t = camera_pose("front")
    transforms = (R[None], t[None], np.eye(3), np.zeros(3))
    rows = [((-10.0, 0.38), (10.0, 0.38)), ((-10.0, -0.38), (10.0, -0.38))]
    wrapped = T.TruthRows(Package(), rows)
    untouched, decision, ms = wrapped.infer(None, None, 2, transforms)  # no intrinsics yet: the model's own
    assert untouched[0].row_vis_prob.tolist() == [0.9, 0.1, 0.8] and (decision, ms) == ("decision", 12.5)
    wrapped.set_intrinsics(K[2], K[3], K[0], K[1])
    wrapped.set("robot_ground_z_m", GROUND_Z)
    assert wrapped.post == "post" and wrapped._package.sets[-1] == ("robot_ground_z_m", GROUND_Z)
    preds, decision, ms = wrapped.infer(None, None, 2, transforms)
    p = preds[0]
    assert (p.obstacle_prob, p.obstacle_detected, decision, ms) == (0.42, True, "decision", 12.5)
    assert np.all(p.obstacle_map == 1.0)
    assert p.row_visible.tolist() == [True, False, True] and p.row_vis_prob.tolist() == [1.0, 0.0, 1.0]
    assert not np.allclose(p.row_pts, 0.7)


def node_command():
    source = (Path(__file__).resolve().parents[1] / "scripts/isaac_weeding_nodes.py").read_text()
    fn = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "node_command")
    space = dict(sys=sys, Path=Path)
    exec(compile(ast.Module([fn], []), "isaac_weeding_nodes.py", "exec"), space)
    return space["node_command"]


def test_the_setting_off_runs_nav_models_own_main(tmp_path):
    (tmp_path / "src/nav_model").mkdir(parents=True)
    (tmp_path / "src/nav_model/nav_model.main.py").write_text("")
    command = node_command()
    assert command("nav_model", tmp_path, "/host")[-1].endswith("src/nav_model/nav_model.main.py")
    assert command("nav_model", tmp_path, "/host", row_detections="model")[-1].endswith("nav_model.main.py")
    assert command("nav_model", tmp_path, "/host", row_detections="ground-truth")[-2:] == [
        "-m", "scene_pipeline.nav_truth_rows"]
    assert command("odometry", tmp_path, "/host", row_detections="ground-truth") == [
        "stdbuf", "-oL", "-eL", "/host/bin/odometry"]


def test_the_task_records_the_switch_and_gives_rows_only_when_asked(tmp_path):
    from agent_evals.tasks.map_record import MapRecord

    crop = [{"endpoints_m": [[0.0, y], [10.0, y]]} for y in (-1.143, -0.381, 0.381, 1.143)]

    class Plot(MapRecord):
        def bundle(self):
            return {"rows": crop}

    params = dict(start={"lane": 0, "ahead_m": 0.0, "xy": [1.0, 0.0]}, auto_record={"spacing_m": 0.762, "lines_per_pass": 1})
    native = Plot(tmp_path, 0, **params).describe()["native"]
    assert native["row_detections"] == "model" and "row_truth_map" not in native
    native = Plot(tmp_path, 0, row_detections="ground-truth", **params).describe()["native"]
    assert native["row_detections"] == "ground-truth"
    assert native["row_truth_map"][0] == [[-1.0, -1.143], [9.0, -1.143]]  # world less the start
    with pytest.raises(ValueError):
        Plot(tmp_path, 0, row_detections="perfect", **params).describe()


def test_rows_given_in_map_land_on_the_crop_when_odom_has_drifted(nav_camera):
    """MAP != ODOM: odometry has drifted 0.5 m, -0.3 m and 3 degrees. The rows are in MAP;
    through /frames/map (odom_in_map) they must land where the crop is relative to the robot."""
    proj = projector(nav_camera, "front")
    R, t = camera_pose("front")  # robot at the odom origin, heading +x in odom
    frame = (0.5, -0.3, math.radians(3.0))  # odom origin in MAP: p_map = Rz(yaw) p_odom + (x, y)
    c, s = math.cos(frame[2]), math.sin(frame[2])

    def to_map(p):
        return (c * p[0] - s * p[1] + frame[0], s * p[0] + c * p[1] + frame[1])

    rows_map = [(to_map((-10.0, y)), to_map((10.0, y))) for y in (-0.38, 0.38)]
    assert T.odom_from_map(frame, to_map((2.0, 0.38))) == pytest.approx((2.0, 0.38))

    class Package:
        width, height = 640, 480

        def set(self, key, value):
            pass

        def set_intrinsics(self, cx, cy, fx, fy):
            pass

        def infer(self, *args, **kwargs):
            return [SimpleNamespace(row_vis_prob=np.zeros(3))], "decision", 1.0

    wrapped = T.TruthRows(Package(), rows_map, lambda: frame)
    wrapped.set_intrinsics(K[2], K[3], K[0], K[1])
    wrapped.set("robot_ground_z_m", GROUND_Z)
    pred = wrapped.infer(None, None, 2, (R[None], t[None], np.eye(3), np.zeros(3)))[0][0]
    for slot, lateral in ((0, 0.38), (2, -0.38)):
        near, heading = observe(proj, pred.row_pts[slot, 0], pred.row_pts[slot, 1])
        assert near[1] == pytest.approx(lateral, abs=1e-6) and heading == pytest.approx(0.0, abs=1e-6)
    # Unused as MAP, the same rows would sit 0.3 m and 3 degrees off: the frame matters.
    off = T.TruthRows(Package(), rows_map)
    off.set_intrinsics(K[2], K[3], K[0], K[1])
    off.set("robot_ground_z_m", GROUND_Z)
    wrong = off.infer(None, None, 2, (R[None], t[None], np.eye(3), np.zeros(3)))[0][0]
    near, heading = observe(proj, wrong.row_pts[0, 0], wrong.row_pts[0, 1])
    assert abs(heading - math.radians(3.0)) < 1e-6
    # No /frames/map yet: the model's own rows pass through.
    waiting = T.TruthRows(Package(), rows_map, lambda: None)
    waiting.set_intrinsics(K[2], K[3], K[0], K[1])
    waiting.set("robot_ground_z_m", GROUND_Z)
    untouched = waiting.infer(None, None, 2, (R[None], t[None], np.eye(3), np.zeros(3)))[0][0]
    assert untouched.row_vis_prob.tolist() == [0, 0, 0] and not hasattr(untouched, "row_pts")


def test_crop_detections_off_replaces_crop_ie_with_the_stand_in(tmp_path):
    from scene_pipeline import crop_standin

    (tmp_path / "src/crop_inference_engine").mkdir(parents=True)
    for slot in (0, 1):
        (tmp_path / f"src/crop_inference_engine/crop_ie_{slot}.main.py").write_text("")
    command = node_command()
    assert command("crop_ie_0", tmp_path, "/host")[-1].endswith("crop_ie_0.main.py")  # default: the model
    assert command("crop_ie_1", tmp_path, "/host", crop_detections="off")[-2:] == ["-m", "scene_pipeline.crop_standin"]
    assert command("crop_ie_1", tmp_path, "/host", plant_observations="ground-truth")[-2:] == [
        "-m", "scene_pipeline.isaac_oracle"]
    assert command("nav_model", tmp_path, "/host", crop_detections="off")[-1] != "scene_pipeline.crop_standin"
    assert command("nav_model", tmp_path, "/host", row_detections="off")[-2:] == ["-m", "scene_pipeline.nav_truth_rows"]
    assert crop_standin.slot_of("crop_ie_1") == "1"
    with pytest.raises(ValueError):
        crop_standin.slot_of("tracker_1")


def test_the_task_takes_three_modes_per_subsystem_and_refuses_the_old_names(tmp_path):
    from agent_evals.tasks.map_record import MapRecord

    crop = [{"endpoints_m": [[0.0, y], [10.0, y]]} for y in (-1.143, -0.381, 0.381, 1.143)]

    class Plot(MapRecord):
        def bundle(self):
            return {"rows": crop}

    params = dict(start={"lane": 0, "ahead_m": 0.0, "xy": [1.0, 0.0]}, auto_record={"spacing_m": 0.762, "lines_per_pass": 1})
    native = Plot(tmp_path, 0, **params).describe()["native"]
    assert (native["crop_detections"], native["plant_observations"], native["row_detections"]) == ("model", "rgbd", "model")
    native = Plot(tmp_path, 0, crop_detections="ground-truth", **params).describe()["native"]
    assert (native["crop_detections"], native["plant_observations"]) == ("ground-truth", "ground-truth")
    native = Plot(tmp_path, 0, crop_detections="off", row_detections="off", **params).describe()["native"]
    assert (native["crop_detections"], native["plant_observations"], native["row_detections"]) == ("off", "rgbd", "off")
    assert "row_truth_map" not in native  # rows off: no truth handed over
    for bad in (dict(crop_detections="empty"), dict(plant_observations="ground-truth"), dict(row_detections="perfect"),
                dict(crop_detections=False)):
        with pytest.raises(ValueError):
            Plot(tmp_path, 0, **bad, **params).describe()


def test_rows_off_blanks_rows_and_keeps_the_obstacle_outputs():
    class Package:
        width, height = 640, 480

        def infer(self, *args, **kwargs):
            return [SimpleNamespace(vp_uv=np.array([0.3, 0.4]), vp_sigma=np.array([0.001, 0.001]),
                                    row_pts=np.full((3, 2, 2), 0.7), row_vis_prob=np.array([0.9, 0.0, 0.8]),
                                    row_visible=np.array([True, False, True]), row_mask=np.array([1.0, 0.0, 1.0]),
                                    obstacle_prob=0.42, obstacle_detected=True)], "decision", 3.0

    preds, decision, ms = T.NoRows(Package()).infer(None, None, 2, None)
    p = preds[0]
    assert not p.row_visible.any() and not p.row_vis_prob.any() and not p.row_pts.any()
    assert p.vp_sigma[0] * 640 > 20  # over max_vp_sigma_px: nav_model ignores the VP
    assert (p.obstacle_prob, p.obstacle_detected, decision, ms) == (0.42, True, "decision", 3.0)
    assert p.row_mask.tolist() == [1.0, 0.0, 1.0] and T.NoRows(Package()).width == 640
