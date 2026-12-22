"""The crop-protection and arm ownership rules can be tested without Isaac."""

from pathlib import Path
import runpy

import numpy as np
from scipy.spatial.transform import Rotation

setpoints = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "scripts/isaac_payload_pass.py")
)["setpoints"]


def commands(y, crops=()):
    arms = [
        dict(
            position_chassis_m=[0, offset, 0.42],
            quaternion_chassis_wxyz=[0, 0, 0, 1],
            blade_edge_pitch_frame_m=[[0.59, -0.05, -0.04], [0.59, 0.05, -0.04]],
        )
        for offset in [-0.14, 0.14]
    ]
    tracks = dict(weed=[np.array([-0.40, y, 0])], crop=crops)
    return np.asarray(
        setpoints(arms, tracks, np.zeros(3), Rotation.identity())
    ).reshape(2, 2)


def test_midline_and_crop_guard_keep_both_arms_retracted():
    assert not commands(0).any()
    assert not commands(0.14, [np.array([-0.42, 0.14, 0])]).any()


def test_only_owning_arm_lowers_to_target():
    assert commands(0.14)[1, 1] > 0.3 and commands(0.14)[0, 1] == 0
    assert commands(-0.14)[0, 1] > 0.3 and commands(-0.14)[1, 1] == 0
