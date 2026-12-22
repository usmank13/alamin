"""Audit granular replay bounds and the two material ledgers."""
import json
from pathlib import Path

import numpy as np

result = json.loads(Path("result.json").read_text())
with np.load("soil-playback.npz") as playback:
    pos = playback["pos"]
with np.load("scene/mixed-seeds.npz") as seeds:
    mass = seeds["mass"]
    mound = seeds["mound"]
with np.load("scene/terrain.npz") as terrain:
    z = terrain["z"]
escaped = np.zeros(len(mass), dtype=bool)
deep = np.zeros(len(mass), dtype=bool)
for frame in pos:
    if not np.isfinite(frame).all():
        raise ValueError("Nonfinite particle coordinates in replay")
    xy = (frame[:, :2] + [40, 28]) / .2
    escaped |= ((xy < 0) | (xy > [z.shape[1]-1,z.shape[0]-1])).any(1)
    xy = np.clip(xy, [0,0], [z.shape[1]-1.001,z.shape[0]-1.001])
    i,j = xy.astype(int).T
    u,v = (xy - xy.astype(int)).T
    ground = (1-u)*(1-v)*z[j,i] + u*(1-v)*z[j,i+1] + (1-u)*v*z[j+1,i] + u*v*z[j+1,i+1]
    deep |= frame[:,2] < ground-.25
errors = {}
for material,row in result["materials"].items():
    available = row["initial_preload_kg"] + row["scooped_into_bed_kg"]
    accounted = sum(row[key] for key in ("on_pad_kg","off_pad_and_out_of_bed_kg","remaining_in_bed_kg"))
    errors[material] = round(available-accounted,3)
    if abs(errors[material]) > .05:
        raise ValueError(f"Unbalanced {material} mass ledger")
audit = dict(frames=len(pos),material_balance_residual_kg=errors,
             outside_site_from_preload_kg=float(mass[escaped & ~mound].sum()),
             outside_site_from_excavation_mound_kg=float(mass[escaped & mound].sum()),
             dirt_ever_outside_site_kg=float(mass[escaped].sum()),
             dirt_ever_more_than_25cm_below_terrain_kg=float(mass[deep].sum()))
Path("material-audit.json").write_text(json.dumps(audit,indent=2))
print(json.dumps(audit))
