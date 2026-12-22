"""Kit entry point for the dump truck simulator, serving its line protocol on stdio.

    HAUL_MISSION_DIR   directory holding isaac_truck.py and its modules
    HAUL_SITE_PACKAGES site-packages providing mujoco (read for the truck's MJCF)
    HAUL_ARCHIVE=0     do not record the continuous six-camera sensor archive;
                       cameras still render whenever a tool or the depth guard asks
    HAUL_PHYSICS       JSON, the eval's material profile (docs/eval_config_overrides.md, "Dump
                       truck"): {"sleep": true, "settle_s": 3, "coupling_stride": 2,
                       "soil_solver": {"voxel_size": 0.25, "max_iterations": 10}}. Empty: the
                       full-physics settings of the rivera-haul runs.
    HAUL_PROFILE=1     time the physics, soil, rendering and archive phases and
                       write profile.json in the run directory at finish
"""

import json
import os
import sys
import time
from pathlib import Path

wire = os.fdopen(os.dup(1), "w", buffering=1)
os.dup2(2, 1)
out = Path(sys.argv[1])
sys.argv = sys.argv[:1]
mission_dir = os.environ["HAUL_MISSION_DIR"]
sys.path.insert(0, mission_dir)
from isaacsim import SimulationApp

app = SimulationApp({
    "headless": True, "renderer": "RaytracedLighting", "multi_gpu": False,
    "active_gpu": int(os.getenv("ISAAC_RENDER_GPU", "0")),
    "disable_viewport_updates": True, "fast_shutdown": True,
})
site = os.environ["HAUL_SITE_PACKAGES"]
sys.path.insert(0, site)
import mujoco  # noqa: F401  the truck asset is read with its MJCF schema

sys.path.remove(site)
sys.path.append(site)
import omni.kit.app

omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate("isaacsim.physics.newton", True)
import isaac_truck
import isaac_truck_views
from mixed_sim import Earth, core, encode_scalar

archive = os.getenv("HAUL_ARCHIVE", "1") != "0"
profile = os.getenv("HAUL_PROFILE") == "1"
spent: dict[str, list] = {}


def timed(owner, name, label):
    inner = getattr(owner, name)

    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        try:
            return inner(*args, **kwargs)
        finally:
            row = spent.setdefault(label, [0, 0.0])
            row[0] += 1
            row[1] += time.perf_counter() - start

    setattr(owner, name, wrapper)


if not archive:
    isaac_truck_views.TruckViews.record = lambda self: None
if profile:
    timed(isaac_truck.IsaacTruck, "_advance", "physics_total")
    timed(isaac_truck.IsaacTruck, "_granular", "granular_awake")
    timed(isaac_truck.IsaacTruck, "_carry", "carry_asleep")
    timed(Earth, "update", "soil_mpm")
    timed(isaac_truck_views.TruckViews, "capture", "render_total")
    timed(isaac_truck_views.TruckViews, "record", "archive_total")
    import earth_surface

    timed(earth_surface, "reconstruct_truck_load", "soil_surface_mesh")

here = Path(mission_dir)
rock_contact = json.loads((here / "rock_material.json").read_text())
soil_material = json.loads((here / "soil_material.json").read_text())
soil_material.update(core.vehicle.definition["backends"]["isaac"].get("soil_contact", {}))
started = time.perf_counter()
physics = json.loads(os.getenv("HAUL_PHYSICS") or "{}")
truck = isaac_truck.IsaacTruck(out, app, rock_contact=rock_contact, soft_start=True, soil_material=soil_material,
                               **{"coupling_stride": 1, **physics})
setup_s = time.perf_counter() - started
if profile:
    timed(truck.rs.rig, "capture", "rtx_render")
    for row in spent.values():  # count the episode only, not scene construction
        row[0], row[1] = 0, 0.0
print(json.dumps({"ready": True}), file=wire)
serving = time.perf_counter()
for line in sys.stdin:
    req = json.loads(line)
    op = req.pop("op")
    ans = truck.command(op, req)
    if op == "finish" and profile:
        (out / "profile.json").write_text(json.dumps({
            "setup_s": round(setup_s, 1), "episode_wall_s": round(time.perf_counter() - serving, 1),
            "sim_time_s": round(float(truck.d.time), 2), "steps": truck.steps, "archive": archive,
            "physics": physics,
            "phases": {k: {"calls": n, "seconds": round(s, 1)} for k, (n, s) in sorted(spent.items())},
        }, indent=2) + "\n")
    print(json.dumps(ans, default=encode_scalar, allow_nan=False), file=wire)
    if op == "finish":
        break
app.close()
