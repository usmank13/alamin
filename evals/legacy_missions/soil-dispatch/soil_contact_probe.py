"""Compare bed-relative dirt motion under identical drive and tip commands."""
import json
import sys
from pathlib import Path
from mixed_sim import core
from isaac_truck import IsaacTruck
import numpy as np

material = json.loads(sys.argv[1])
out = Path(sys.argv[2])
rock = json.loads(Path(__file__).with_name("rock_material.json").read_text())
t = IsaacTruck(out, None, rock_contact=rock, coupling_stride=1, soft_start=True, soil_material=material)
pre = ~t.earth.mound
def local():
    return ((t.earth.pos[pre] - t.d.xpos[t.bed]) @ t.d.xmat[t.bed].reshape(3, 3))
result = {"material": t.earth.material}
for stage, speed, duration in [("parked", 0, 2), ("haul", 1, 4), ("brake", 0, 2)]:
    start = local()
    for _ in range(round(duration / core.dt)):
        t.step(speed)
    displacement = np.linalg.norm(local() - start, axis=1)
    result[stage] = dict(p95_mm=float(np.percentile(displacement, 95)*1000), mean_mm=float(displacement.mean()*1000), retained_kg=float(t.earth.mass[t.earth.in_bed() & pre].sum()))
t.n = 1
t.set_hoist("raise")
result["after_tip_kg"] = float(t.earth.mass[t.earth.in_bed() & pre].sum())
out.write_text(json.dumps(result, indent=2))
