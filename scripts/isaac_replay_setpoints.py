"""Replay a recorded 100 Hz Isaac wheel/arm command trace on an exported embodiment."""
import argparse
from contextlib import ExitStack
import json
import math
from pathlib import Path

import numpy as np


def replay(args):
    from sim_harness.runtime import open_runtime

    scene = json.loads(args.scene.read_text())
    profile = json.loads(args.profile.read_text())
    commands = [json.loads(line) for line in args.trace.open()]
    signals = [r["simulation_s"] for r in commands]
    if not signals or abs(signals[0]) > 1e-8 or not np.allclose(np.diff(signals), .01):
        raise ValueError("Expected a contiguous command trace at 100 Hz starting at zero")
    wheels = profile["wheels"]
    arms = profile["arms"]
    signs = np.array([a["motor_to_joint_sign"] for a in arms])
    with ExitStack() as resources:
        runtime, joints, dt = resources.enter_context(open_runtime(args.scene, motors=True, duration_s=len(commands) * .01))
        stride = round(.01 / dt)
        if stride < 1 or not np.isclose(stride * dt, .01):
            raise ValueError("100 Hz control interval must contain whole physics steps")
        art = joints.articulation
        wheel_ids = [joints.index("element/" + w["id"]) for w in wheels]
        arm_ids = [joints.index("element/" + a[key]) for a in arms for key in ("yaw_joint", "pitch_joint")]
        lower, upper = (x.numpy()[0] for x in art.view.get_dof_limits(dof_indices=arm_ids))
        arm_names = [a[k] for a in arms for k in ("yaw_joint", "pitch_joint")]
        limits = {name: [float(lo), float(hi)] for name,lo,hi in zip(arm_names, lower, upper)}
        start, _ = art.get_world_pose()
        max_arm_error = 0.
        worst = None
        squared = 0.
        for cmd in commands:
            v, yaw_rate = cmd["drive"]
            rates = [(v - yaw_rate * w["center_m"][1]) * w["drive_sign"] / w["radius_m"] for w in wheels]
            angles = (np.asarray(cmd["targets"]) * signs).ravel()
            xyz, _ = art.get_world_pose()
            squared += math.dist(xyz[:2], cmd["xyz"][:2]) ** 2
            actual = art.get_joint_positions(joint_indices=arm_ids).reshape(-1, 2) * signs
            errors = abs(actual - cmd["angles"])
            if errors.max() > max_arm_error:
                row, col = np.unravel_index(np.argmax(errors), errors.shape)
                max_arm_error = errors[row, col]
                worst = dict(time_s=cmd["simulation_s"], arm=arms[row]["id"], joint=("yaw","pitch")[col],
                             angle_rad=float(actual[row,col]), reference_rad=cmd["angles"][row][col],
                             target_rad=cmd["targets"][row][col])
            art.set_targets(wheel_ids, rates, arm_ids, angles)
            runtime.step(stride)
        xyz, _ = art.get_world_pose()
        result = dict(arm_limits_rad=limits, physics_backend=scene["physics_backend"], samples=len(commands),
                      duration_s=len(commands)*.01, displacement_m=math.dist(xyz[:2], start[:2]),
                      final_xyz_m=xyz.tolist(), rms_xy_difference_m=math.sqrt(squared/len(commands)),
                      max_arm_angle_difference_rad=float(max_arm_error), worst_arm_sample=worst)
        if not np.isfinite([result["displacement_m"],result["rms_xy_difference_m"], max_arm_error]).all():
            raise RuntimeError("Nonfinite articulation state during replay")
        args.result.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("scene", "profile", "trace", "result"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    from isaacsim import SimulationApp
    app = SimulationApp({"headless": True, "multi_gpu": False, "renderer": "MinimalRendering", "disable_viewport_updates": True})
    try:
        replay(args)
    except BaseException:
        import traceback
        traceback.print_exc()
        raise
    finally:
        app.close()
