#!/usr/bin/env python3
"""Drive the Gen 3 rover's wheel joints directly in Isaac and measure what the chassis does.

No Rhizome stack, no cameras: the four wheel velocity targets are set exactly as
scene_pipeline.isaac_setpoints sets them from a /drive command (v, w), and the
chassis pose and wheel speeds are read back every 10 ms of simulated time. The
schedule is a straight run, a turn on the spot at local_control's max_turn_rate
through 90 degrees, and an arc. For each leg it reports commanded against achieved
speed and yaw rate, and the distance and heading the robot's own odometry rule
would report (mean wheel speed times the CAD effective radius, as
rhizome src/nav/odometry.hpp; wheel-differential heading for reference) against
the simulator's.

    ISAAC_PYTHON scripts/transit_drive_probe.py OUT_DIR [--scene isaac.json] [--set key=value ...]

Run it with the Isaac python (with Kit's libcudart preloaded, see
agent_evals.arms.native_rover.run). `--set` overrides the manifest's `physics`
block (sim_harness.isaac_physics.apply_physics) or the probe's own switches:
  ground=plane        an analytic ground plane instead of the terrain mesh
  wheel_damping=..    wheel drive gain, N m s/rad     wheel_max_torque=..  N m
  no_tuning=1         ignore the manifest's physics block (the stage as built)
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

EFFECTIVE_RADIUS_M = 0.1699  # rhizome robot_cad.yml gen-3.0 wheel.effective_radius (odometry's)
TRACKWIDTH_M = 1.6764


def schedule(turn_rate, speed):
    """(name, v, w, seconds, stop at this yaw change or None)."""
    return [
        ("settle", 0.0, 0.0, 2.0, None),
        ("straight", speed, 0.0, 4.0 / speed, None),
        ("rest1", 0.0, 0.0, 1.5, None),
        ("turn", 0.0, turn_rate, 4 * (math.pi / 2) / turn_rate, math.pi / 2),
        ("rest2", 0.0, 0.0, 1.5, None),
        ("arc", 0.32, 0.26, 8.0, None),
        ("rest3", 0.0, 0.0, 1.5, None),
        ("pivot", 0.32, turn_rate, 4 * (math.pi / 2) / turn_rate, math.pi / 2),
        ("rest4", 0.0, 0.0, 1.5, None),
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--scene", type=Path, default=Path.home() / "construction-sim/runs/transit-fields/isaac.json")
    parser.add_argument("--profile", type=Path,
                        default=Path.home() / "construction-sim/runs/gen3-weeding-field/robot_profile.json")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--turn-rate", type=float, default=0.5)
    parser.add_argument("--speed", type=float, default=0.5)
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
    probe_keys = ("ground", "wheel_damping", "wheel_max_torque", "no_tuning")
    switches = {k: over.pop(k) for k in probe_keys if k in over}
    config["physics"] = {} if switches.get("no_tuning") else {**config.get("physics", {}), **over}
    if "timestep_s" in over:
        config["timestep_s"] = config["physics"].pop("timestep_s")

    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "multi_gpu": False, "fast_shutdown": False,
                         "disable_viewport_updates": True})
    import numpy as np
    from isaacsim.core.experimental.utils.stage import open_stage
    import omni.usd
    from pxr import Gf, UsdGeom, UsdPhysics, UsdShade

    stage_path = (args.scene.parent / config["stage"]).resolve()
    opened, _ = open_stage(str(stage_path))
    if not opened:
        raise RuntimeError(f"Isaac could not open {stage_path}")
    stage = omni.usd.get_context().get_stage()
    if switches.get("ground") == "plane":
        stage.GetPrimAtPath("/World/Terrain").SetActive(False)
        plane = UsdGeom.Plane.Define(stage, "/World/ProbeGround")
        plane.CreateAxisAttr("Z")
        UsdPhysics.CollisionAPI.Apply(plane.GetPrim())
        UsdShade.MaterialBindingAPI.Apply(plane.GetPrim()).Bind(
            UsdShade.Material(stage.GetPrimAtPath("/World/Surface")), materialPurpose="physics")
    for wheel in profile["wheels"]:
        drive = UsdPhysics.DriveAPI.Get(stage.GetPrimAtPath(config["joint_paths"]["element/" + wheel["id"]]), "angular")
        if "wheel_damping" in switches:
            drive.GetDampingAttr().Set(math.radians(float(switches["wheel_damping"])))
        if "wheel_max_torque" in switches:
            drive.GetMaxForceAttr().Set(float(switches["wheel_max_torque"]))

    from sim_harness import isaac_physics
    from scene_pipeline.external_motors import IsaacJoints

    dt = float(config["timestep_s"])
    with ExitStack() as resources:
        world, art, _ = isaac_physics.start(config, "physx", resources, True, None)
        joints = IsaacJoints(art, dt, config.get("joints"))
        wheels = profile["wheels"]
        ids = np.array([joints.index("element/" + w["id"]) for w in wheels])
        left = [i for i, w in enumerate(wheels) if w["center_m"][1] > 0]
        right = [i for i, w in enumerate(wheels) if w["center_m"][1] < 0]
        stride = round(0.01 / dt)
        links = art.view.get_link_indices([w["id"] for w in wheels])
        loop = None
        drive = config["physics"].get("wheel_drive") or {}
        if drive.get("model") == "velocity_pi":
            from scene_pipeline.wheel_drive import VelocityLoop

            loop = VelocityLoop([1 if w["center_m"][1] > 0 else -1 for w in wheels], **drive)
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

        for name, v, w, seconds, yaw_stop in schedule(args.turn_rate, args.speed):
            x0, y0, _, yaw0 = pose()
            t0 = sim_t
            path = turned = odo = odo_yaw = 0.0
            px, py, pyaw = x0, y0, yaw0
            first = len(rows)
            for tick in range(round(seconds / dt)):
                if tick % stride == 0:
                    rates = [(v - w * wh["center_m"][1]) * wh["drive_sign"] / wh["radius_m"] for wh in wheels]
                    if loop is None:
                        art.view.set_dof_velocity_targets(np.asarray(rates).reshape(1, -1), dof_indices=ids)
                if loop is not None:
                    measured = port.velocities(ids) * signs
                    port.set_efforts(ids, loop.step(np.asarray(rates) * signs, measured, w, dt) * signs)
                world.step()
                sim_t += dt
                if (tick + 1) % stride == 0:
                    x, y, z, yaw = pose()
                    spin = art.get_joint_velocities(joint_indices=ids)
                    spin = [float(s * wh["drive_sign"]) for s, wh in zip(spin, wheels)]
                    v_left = sum(spin[i] for i in left) / len(left) * EFFECTIVE_RADIUS_M
                    v_right = sum(spin[i] for i in right) / len(right) * EFFECTIVE_RADIUS_M
                    step_t = stride * dt
                    path += math.hypot(x - px, y - py)
                    turned += (yaw - pyaw + math.pi) % (2 * math.pi) - math.pi
                    odo += (v_left + v_right) / 2 * step_t
                    odo_yaw += (v_right - v_left) / TRACKWIDTH_M * step_t
                    px, py, pyaw = x, y, yaw
                    # Wheel torque about its axle, and the force each wheel's axle carries (joint frame).
                    torque = art.view.get_dof_projected_joint_forces(dof_indices=ids).numpy()[0]
                    force = art.view.get_link_incoming_joint_force(link_indices=links)[0].numpy()[0]
                    rows.append(dict(leg=name, sim_s=round(sim_t, 4), wall=time.monotonic() - started, cmd=[v, w],
                                     xyz=[x, y, z], yaw=yaw, wheels=spin, path_m=path, turned_rad=turned,
                                     torque=[round(float(t), 2) for t in torque],
                                     axle_force=[[round(float(c), 1) for c in f] for f in force],
                                     odom_m=odo, wheel_yaw_rad=odo_yaw))
                    if yaw_stop is not None and abs(turned) >= yaw_stop:
                        break
            if name.startswith(("settle", "rest")):
                continue
            leg = rows[first:]
            # Steady state: the second half of the leg.
            half = leg[len(leg) // 2:]
            span = half[-1]["sim_s"] - half[0]["sim_s"]
            steady_w = (half[-1]["turned_rad"] - half[0]["turned_rad"]) / span if span > 0 else 0.0
            steady_v = (half[-1]["path_m"] - half[0]["path_m"]) / span if span > 0 else 0.0
            x, y, _, yaw = pose()
            lateral = -(x - x0) * math.sin(yaw0) + (y - y0) * math.cos(yaw0)
            legs.append(dict(
                leg=name, cmd_v=v, cmd_w=w, sim_s=round(sim_t - t0, 2),
                reached_90deg=None if yaw_stop is None else abs(turned) >= yaw_stop,
                achieved_v=round(steady_v, 4), achieved_w=round(steady_w, 4),
                v_ratio=round(steady_v / v, 3) if v else None, w_ratio=round(steady_w / w, 3) if w else None,
                true_path_m=round(path, 4), odom_path_m=round(odo, 4),
                odom_error=round(odo / path - 1, 4) if path > 0.05 else None,
                odom_minus_true_m=round(odo - path, 4),
                true_turn_deg=round(math.degrees(turned), 2), wheel_turn_deg=round(math.degrees(odo_yaw), 2),
                wheel_over_true_turn=round(odo_yaw / turned, 3) if abs(turned) > 0.02 else None,
                lateral_drift_m=round(lateral, 4)))
        wall = time.monotonic() - started
        result = dict(scene=str(args.scene), physics=config.get("physics", {}), switches=switches, timestep_s=dt,
                      turn_rate=args.turn_rate, legs=legs, physics_only_rtf=round(sim_t / wall, 2))
        (args.out / "probe.json").write_text(json.dumps(result, indent=2) + "\n")
        with (args.out / "trace.jsonl").open("w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(json.dumps(result, indent=2), flush=True)
    app.close()


if __name__ == "__main__":
    main()
