"""Start Kit and serve the existing Rhizome truck tool protocol."""

import json
import os
import sys
from pathlib import Path

wire = os.fdopen(os.dup(1), "w", buffering=1)
os.dup2(2, 1)
out = Path(sys.argv[1])
sys.argv = sys.argv[:1]
from isaacsim import SimulationApp

app = SimulationApp(
    {
        "headless": True,
        "renderer": "RaytracedLighting",
        "multi_gpu": False,
        "active_gpu": int(os.getenv("ISAAC_RENDER_GPU", "0")),
        "disable_viewport_updates": True,
        "fast_shutdown": True,
    }
)
import numpy as np

# Read the legacy truck asset with its original MJCF schema.
root = Path(__file__).resolve().parents[2]
site = str(root / ".venv/lib/python3.12/site-packages")
sys.path.insert(0, site)
import mujoco

sys.path.remove(site)
sys.path.append(site)
print("asset reader", mujoco.__version__, file=sys.stderr, flush=True)
import omni.kit.app

omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate(
    "isaacsim.physics.newton", True
)
from isaac_truck import IsaacTruck
from mixed_sim import core, encode_scalar

rock_contact = json.loads(Path(__file__).with_name("rock_material.json").read_text())
soil_material = json.loads(Path(__file__).with_name("soil_material.json").read_text())
soil_material.update(core.vehicle.definition["backends"]["isaac"].get("soil_contact", {}))
truck = IsaacTruck(
    out, app, rock_contact=rock_contact, coupling_stride=1, soft_start=True,
    soil_material=soil_material,
)
print(json.dumps({"ready": True}), file=wire)
for line in sys.stdin:
    req = json.loads(line)
    op = req.pop("op")
    ans = truck.command(op, req)
    print(json.dumps(ans, default=encode_scalar, allow_nan=False), file=wire)
    if op == "finish":
        break
app.close()
