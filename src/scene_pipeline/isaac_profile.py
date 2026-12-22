"""A task's simulator profile, merged into an Isaac scene manifest.

A task's `isaac` params (evals/tasks/<id>/task.yaml) are its simulator profile, the same
for every arm; the launchers (scripts/run_isaac_weeding.sh, scripts/run_isaac_forest.sh)
get it as ALAMIN_ISAAC_PROFILE and merge it into the run's `scene.json` here. What each key
is: docs/eval_config_overrides.md, "Simulator profile".
"""

KEYS = {"physics", "timestep_s", "capture", "render", "realtime_catch_up_s", "imu_hz", "fabric_on_capture",
        "cut_evaluation", "node_cuda_devices"}  # the last two are read by the launcher and the node supervisor


def apply(scene, isaac, wheel_drive=None):
    """Merge profile `isaac` into manifest `scene` (in place; returned). `wheel_drive()`
    gives the robot's own wheel loop settings for `physics.wheel_drive: rhizome`."""
    unknown = set(isaac) - KEYS
    if unknown:
        raise ValueError(f"Unknown ALAMIN_ISAAC_PROFILE keys {sorted(unknown)}")
    if "timestep_s" in isaac:
        scene["timestep_s"] = float(isaac["timestep_s"])
    # `capture`: `fps`, camera frames per simulated second; `streams`, the cameras rendered and
    # streamed (the rest are not created). `render`: Kit launch config and carb settings
    # (sim_harness.runtime.main).
    capture = isaac.get("capture") or {}
    if set(capture) - {"fps", "streams", "async_push"}:
        raise ValueError(f"Unknown capture keys {sorted(set(capture))}")
    # `async_push`: frames go to the SHM publishers on a worker thread. `imu_hz`,
    # `fabric_on_capture`: see sim_harness.runtime.run.
    if capture.get("async_push"):
        scene["capture_async_push"] = True
    for key in ("imu_hz", "fabric_on_capture"):
        if key in isaac:
            scene[key] = isaac[key]
    if "fps" in capture:
        scene["capture_fps"] = int(capture["fps"])
    if capture.get("streams") is not None:
        known = {c["name"] for c in scene["rig"]["cameras"]}
        if set(capture["streams"]) - known:
            raise ValueError(f"capture.streams {capture['streams']} not all in {sorted(known)}")
        scene["rig"]["cameras"] = [c for c in scene["rig"]["cameras"] if c["name"] in capture["streams"]]
    if isaac.get("render"):
        scene["render"] = isaac["render"]
    # How far behind the wall clock the realtime loop may run before it drops the debt
    # instead of running fast to make it up (sim_harness.runtime).
    if "realtime_catch_up_s" in isaac:
        scene["realtime_catch_up_s"] = float(isaac["realtime_catch_up_s"])
    if isaac.get("physics"):
        physics = {**scene.get("physics", {}), **isaac["physics"]}
        if physics.get("wheel_drive") == "rhizome":
            if wheel_drive is None:
                raise ValueError("wheel_drive rhizome: this launcher has no robot wheel loop to give")
            physics["wheel_drive"] = wheel_drive()
        scene["physics"] = physics
    return scene
