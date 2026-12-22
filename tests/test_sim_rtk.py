"""scene_pipeline.sim_rtk: Rhizome's rtk node compute_frame (from RHIZOME_ROOT, read only)
run on simulated fixes puts the stack's MAP pose on the simulated chassis; and the scorer's
localisation diagnostic."""

import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from scene_pipeline import sim_rtk

RHIZOME = Path(os.environ.get("RHIZOME_ROOT", Path.home() / "construction-sim/worktrees/rhizome-robot"))
ROVER, BASE = (0.4625, 0.96905, 0.0996), (0.4625, -0.96905, 0.0996)


@pytest.fixture(scope="module")
def rhizome():
    """Rhizome's rtk.main.py compute_frame and the host build's pyzome (skipped without them:
    the venv has no pyzome; run under the host Python, docs/agent_evals.md)."""
    if not (RHIZOME / "src/gps/rtk.main.py").exists():
        pytest.skip("no Rhizome checkout")
    core = pytest.importorskip("pyzome.core")
    return core, sim_rtk.node_compute_frame(RHIZOME)


def drive(steps=300):
    """Truth: the robot drives 6 m along +x, turns, and drives back, in MAP."""
    poses = []
    for k in range(steps):
        t = k / steps
        if t < 0.4:
            poses.append((15 * t, 0.0, 0.0))
        elif t < 0.6:
            a = (t - 0.4) / 0.2 * math.pi
            poses.append((6 + 0.4 * math.sin(a), 0.4 - 0.4 * math.cos(a), a))
        else:
            poses.append((6 - 15 * (t - 0.6), 0.8, math.pi))
    return poses


def test_the_nodes_compute_frame_places_drifting_odometry_on_the_truth(rhizome):
    core, compute_frame = rhizome
    view = sim_rtk.NodeView(core, ROVER, BASE, (-88.0, 40.0))
    errors = []
    for k, (x, y, yaw) in enumerate(drive()):
        # Odometry slips in the turn: by its end 0.3 m, 0.5 m and 2 degrees off.
        d = min(max((k / 300 - 0.4) / 0.2, 0.0), 1.0)
        dx, dy, ot = 0.3 * d, 0.5 * d, math.radians(2.0) * d
        c, s = math.cos(-ot), math.sin(-ot)
        ox, oy = c * (x - dx) - s * (y - dy), s * (x - dx) + c * (y - dy)
        oyaw = yaw - ot
        view.odom = dict(x=ox, y=oy, z=0.0, qw=math.cos(oyaw / 2), qx=0.0, qy=0.0, qz=math.sin(oyaw / 2))
        ant = np.array([x, y, 0.0]) + np.array(sim_rtk.rotate((math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)), ROVER))
        g = core.geo.map_to_gps(core.Point(x=ant[0], y=ant[1], z=0.0, frame=core.Frame.MAP), view.route.origin)
        rel = sim_rtk.baseline_in_map(ROVER, BASE, yaw)
        rtk = core.Rtk(dict(position=dict(frame="gps", x=g.x, y=g.y, z=ant[2]),
                            relative_position=dict(frame="map", x=rel[0], y=rel[1], z=rel[2]),
                            position_status="RTK_FIXED"))
        frame = compute_frame(view, rtk)
        robot = core.Pose(frame=core.Frame.ODOM)
        robot.x, robot.y, robot.z = ox, oy, 0.0
        robot.setYaw(oyaw)
        m = core.from_parent(frame, robot)
        errors.append(math.hypot(m.x - x, m.y - y))
        assert abs(((m.getYaw() - yaw) + math.pi) % (2 * math.pi) - math.pi) < 1e-6
    # Each fix sets the frame: the robot's MAP pose is the truth throughout, slip or not.
    assert max(errors) < 1e-6


def test_the_frame_carries_one_fixs_noise(rhizome):
    core, compute_frame = rhizome
    view = sim_rtk.NodeView(core, ROVER, BASE, (-88.0, 40.0))
    view.odom = dict(x=0.0, y=0.0, z=0.0, qw=1.0, qx=0.0, qy=0.0, qz=0.0)
    ant = np.array(ROVER) + np.array([0.007, -0.005, 0.0])  # a fix 8.6 mm off
    g = core.geo.map_to_gps(core.Point(x=ant[0], y=ant[1], z=0.0, frame=core.Frame.MAP), view.route.origin)
    rel = sim_rtk.baseline_in_map(ROVER, BASE, 0.0035)  # and 3.5 mrad of heading
    rtk = core.Rtk(dict(position=dict(frame="gps", x=g.x, y=g.y, z=0.0),
                        relative_position=dict(frame="map", x=rel[0], y=rel[1], z=rel[2]), position_status="RTK_FIXED"))
    frame = compute_frame(view, rtk)
    m = core.from_parent(frame, core.Pose(frame=core.Frame.ODOM))
    # The robot origin is ~1.07 m from the rover antenna: 8.6 mm + 3.5 mrad x 1.07 m at most.
    assert 0.004 < math.hypot(m.x, m.y) < 0.0086 + 0.0035 * 1.07 + 1e-6


def test_the_geo_port_matches_rhizomes():
    from agent_evals.tasks.map_record import gps_to_map

    # Rhizome's own geo.map_to_gps((3, -2)) at the eval's origin, from the host build.
    x, y = gps_to_map(-88.00001790610825, 40.00076962292415, (-88.0, 40.0))
    assert (x, y) == pytest.approx((3.0, -2.0), abs=1e-6)


def test_the_localisation_diagnostic_compares_pose_gps_with_the_chassis():
    from agent_evals.tasks.map_record import localisation_error

    fixes = [(100.0, -88.00001790610825, 40.00076962292415), (101.0, -88.00001790610825, 40.00076962292415),
             (500.0, -88.00001790610825, 40.00076962292415)]  # the last has no chassis sample near it
    start = (-5.0, 1.0)
    track = [(100.02, 0.0, -2.0, -1.0), (100.98, 0.0, -2.0, -0.7)]  # MAP (3, -2) and (3, -1.7)
    mean, worst, n = localisation_error(fixes, track, (-88.0, 40.0), start)
    assert n == 2 and worst == pytest.approx(0.3, abs=1e-6) and mean == pytest.approx(0.15, abs=1e-6)
