#!/usr/bin/env python3
"""Drive the forest carrier's six wheel joints directly in Isaac and measure what the chassis does.

No Rhizome stack and no cameras, as scripts/transit_drive_probe.py does for the rover: the
wheel references are the skid-steer ones for a (v, w) command, each wheel at its own radius,
`(v -+ w * y_wheel) / r_wheel`, and the chassis pose and wheel speeds are read back every
10 ms of simulated time. Legs: straight, a pivot on the spot through 90 degrees, an arc and
a reverse. For each it reports commanded against achieved speed and yaw rate, and what wheel
odometry would report (mean wheel surface speed; wheel-differential heading for reference)
against the simulator.

What "right" is for this machine: the front and rear contact stations carry passive lateral
rollers (the track-shear surrogate of scripts/forest_masticator.py), so a pivot costs little
lateral scrub and the chassis should yaw at close to the wheel-implied rate
(v_right - v_left) / track; MuJoCo gives 0.92 of it (runs/forest-eval/isaac-spike/mujoco-reference.json).

    ISAAC_PYTHON scripts/forest_drive_probe.py OUT_DIR --scene STAGE/isaac.json [--set key=value ...]

`--set` overrides the manifest's `physics` block (sim_harness.isaac_physics.apply_physics),
`timestep_s`, or `wheel_drive` (a JSON object: {"model": "velocity_pi", "kp": .., "ki": ..,
"max_integrator": .., "max_torque": ..}, N m s/rad, N m/rad, N m at the wheel); without a
wheel_drive the stage's own PhysX velocity drive runs (the MuJoCo actuator's gain and limit).
"""

import argparse
import json
import math
from contextlib import ExitStack
from pathlib import Path
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))


def schedule(speed, turn_rate):
    """(name, v, w, seconds, stop at this yaw change or None)."""
    return [
        ("settle", 0.0, 0.0, 2.0, None),
        ("straight", speed, 0.0, 5.0 / speed, None),
        ("rest1", 0.0, 0.0, 1.5, None),
        ("pivot", 0.0, turn_rate, 4 * (math.pi / 2) / turn_rate, math.pi / 2),
        ("rest2", 0.0, 0.0, 1.5, None),
        ("arc", 0.30, 0.30, 5.0, None),
        ("rest3", 0.0, 0.0, 1.5, None),
        ("pivot_back", 0.0, -turn_rate, 4 * (math.pi / 2) / turn_rate, math.pi / 2),
        ("rest4", 0.0, 0.0, 1.5, None),
        ("reverse", -0.30, 0.0, 6.0, None),
        ("rest5", 0.0, 0.0, 1.5, None),
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--profile", type=Path,
                        default=Path.home() / "construction-sim/runs/forest-masticator/robot-bogie/robot_profile.json")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--turn-rate", type=float, default=0.45)
    parser.add_argument("--speed", type=float, default=0.48)
    args = parser.parse_args()
    over = {}
    for item in args.set:
        key, value = item.split("=", 1)
        try:
            over[key] = json.loads(value)
        except json.JSONDecodeError:
            over[key] = value
    args.out.mkdir(parents=True, exist_ok=True)
    config = json.loads(args.scene.read_text())
    profile = json.loads(args.profile.read_text())
    config["physics"] = {**config.get("physics", {}), **over}
    if "timestep_s" in over:
        config["timestep_s"] = config["physics"].pop("timestep_s")
    roller_friction = config["physics"].pop("roller_joint_friction", None)

    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "multi_gpu": False, "fast_shutdown": False,
                         "disable_viewport_updates": True})
    import numpy as np
    from isaacsim.core.experimental.utils.stage import open_stage
    import omni.usd

    stage_path = (args.scene.parent / config["stage"]).resolve()
    opened, _ = open_stage(str(stage_path))
    if not opened:
        raise RuntimeError(f"Isaac could not open {stage_path}")
    stage = omni.usd.get_context().get_stage()
    if roller_friction is not None:
        from pxr import Sdf
        for name, path in config["joint_paths"].items():
            if "_roller_" in name:
                stage.GetPrimAtPath(path).CreateAttribute("physxJoint:jointFriction", Sdf.ValueTypeNames.Float).Set(
                    float(roller_friction))

    from sim_harness import isaac_physics
    from scene_pipeline.external_motors import IsaacJoints

    dt = float(config["timestep_s"])
    with ExitStack() as resources:
        world, art, _ = isaac_physics.start(config, "physx", resources, True, None)
        joints = IsaacJoints(art, dt, config.get("joints"))
        wheels = profile["wheels"]
        ids = np.array([joints.index("element/" + w["id"]) for w in wheels])
        radius = np.array([w["radius_m"] for w in wheels])
        side_y = np.array([w["center_m"][1] for w in wheels])
        left = [i for i, w in enumerate(wheels) if w["center_m"][1] > 0]
        right = [i for i, w in enumerate(wheels) if w["center_m"][1] < 0]
        track = float(np.mean(side_y[left]) - np.mean(side_y[right]))
        names = list(art.view.dof_names)
        rollers = np.array([i for i, n in enumerate(names) if "front_left_roller" in n])
        stride = round(0.01 / dt)
        loop = port = None
        drive = config["physics"].get("wheel_drive") or {}
        if drive.get("model") == "velocity_pi":
            from scene_pipeline.wheel_drive import VelocityLoop

            loop = VelocityLoop([1 if y > 0 else -1 for y in side_y], **drive)
            art.view.set_dof_gains(0.0, 0.0, dof_indices=ids)
            port = art.port()
        signs = np.array([w["drive_sign"] for w in wheels], dtype=float)
        rows, legs = [], []
        sim_t = 0.0
        started = time.monotonic()

        def pose():
            xyz, q = art.get_world_pose()
            w, x, y, z = (float(v) for v in q)
            return float(xyz[0]), float(xyz[1]), float(xyz[2]), math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

        for name, v, w, seconds, yaw_stop in schedule(args.speed, args.turn_rate):
            x0, y0, _, yaw0 = pose()
            t0 = sim_t
            path = turned = odo = odo_yaw = along = 0.0
            px, py, pyaw = x0, y0, yaw0
            first = len(rows)
            rates = (v - w * side_y) * signs / radius
            for tick in range(round(seconds / dt)):
                if loop is None:
                    if tick % stride == 0:
                        art.view.set_dof_velocity_targets(np.asarray(rates, np.float32).reshape(1, -1), dof_indices=ids)
                else:
                    measured = port.velocities(ids) * signs
                    torque = loop.step(rates * signs, measured, 0.0, dt, feed_forward=np.zeros(len(ids)))
                    port.set_efforts(ids, torque * signs)
                world.step()
                sim_t += dt
                if (tick + 1) % stride == 0:
                    x, y, z, yaw = pose()
                    spin = art.get_joint_velocities(joint_indices=ids) * signs
                    surface = spin * radius
                    v_left, v_right = float(np.mean(surface[left])), float(np.mean(surface[right]))
                    step_t = stride * dt
                    path += math.hypot(x - px, y - py)
                    along += (x - px) * math.cos(yaw) + (y - py) * math.sin(yaw)
                    turned += (yaw - pyaw + math.pi) % (2 * math.pi) - math.pi
                    odo += (v_left + v_right) / 2 * step_t
                    odo_yaw += (v_right - v_left) / track * step_t
                    px, py, pyaw = x, y, yaw
                    torque = art.view.get_dof_projected_joint_forces(dof_indices=ids).numpy()[0]
                    roll = art.get_joint_velocities(joint_indices=rollers) if len(rollers) else []
                    rows.append(dict(leg=name, sim_s=round(sim_t, 4), wall=time.monotonic() - started, cmd=[v, w],
                                     xyz=[x, y, z], yaw=yaw, wheels=[float(s) for s in spin], path_m=path,
                                     along_m=along, turned_rad=turned,
                                     torque=[round(float(t), 1) for t in torque],
                                     roller_max_rad_s=round(float(np.max(np.abs(roll))), 2) if len(rollers) else None,
                                     odom_m=odo, wheel_yaw_rad=odo_yaw))
                    if yaw_stop is not None and abs(turned) >= yaw_stop:
                        break
            if name.startswith(("settle", "rest")):
                continue
            leg = rows[first:]
            half = leg[len(leg) // 2:]  # steady state: the second half of the leg
            span = half[-1]["sim_s"] - half[0]["sim_s"]
            steady_w = (half[-1]["turned_rad"] - half[0]["turned_rad"]) / span if span > 0 else 0.0
            steady_v = (half[-1]["along_m"] - half[0]["along_m"]) / span if span > 0 else 0.0
            wheel_w = (half[-1]["wheel_yaw_rad"] - half[0]["wheel_yaw_rad"]) / span if span > 0 else 0.0
            x, y, _, yaw = pose()
            lateral = -(x - x0) * math.sin(yaw0) + (y - y0) * math.cos(yaw0)
            legs.append(dict(
                leg=name, cmd_v=v, cmd_w=w, sim_s=round(sim_t - t0, 2),
                reached_90deg=None if yaw_stop is None else abs(turned) >= yaw_stop,
                achieved_v=round(steady_v, 4), achieved_w=round(steady_w, 4),
                v_ratio=round(steady_v / v, 3) if v else None, w_ratio=round(steady_w / w, 3) if w else None,
                wheel_implied_w=round(wheel_w, 4),
                true_over_wheel_w=round(steady_w / wheel_w, 3) if abs(wheel_w) > 1e-3 else None,
                true_along_m=round(along, 4), odom_along_m=round(odo, 4),
                odom_error=round(odo / along - 1, 4) if abs(along) > 0.05 else None,
                true_turn_deg=round(math.degrees(turned), 2), wheel_turn_deg=round(math.degrees(odo_yaw), 2),
                centre_drift_m=round(math.hypot(x - x0, y - y0), 4), lateral_drift_m=round(lateral, 4),
                max_abs_torque=round(max(abs(t) for r in leg for t in r["torque"]), 1),
                roller_max_rad_s=max((r["roller_max_rad_s"] or 0.0) for r in leg)))
        wall = time.monotonic() - started
        result = dict(scene=str(args.scene), physics=config.get("physics", {}), timestep_s=dt,
                      roller_joint_friction=roller_friction, track_m=track, legs=legs,
                      physics_only_rtf=round(sim_t / wall, 2))
        (args.out / "probe.json").write_text(json.dumps(result, indent=2) + "\n")
        with (args.out / "trace.jsonl").open("w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print("PROBE " + json.dumps(result), flush=True)
    app.close()


if __name__ == "__main__":
    main()
