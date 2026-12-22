"""Build map-field-t2's wider plot: the eight-row Gen 3 weeding scene with rows added.

The scene every native rover task drives (runs/gen3-isaac-weeding/lane-pass.json over
weed-pass.usdc, field runs/gen3-weeding-field) has eight soybean rows, seven lanes.
nav_model's road-turn planner mis-plans some turns on a field that narrow, so the
mapping task wants at least ten lanes. This adds rows on the +y side by copying the
last `--copy` rows (plants and the weeds among them) `--copy` row pitches over:
8 + 5 = 13 rows, twelve lanes, same row length. Nothing is regenerated or simulated:

- <out>/map-field.usda sublayers the original weed-pass.usdc and adds, under
  /World/Field, one prim per copied plant that references the original plant prim
  (internal reference) with a translate. Plant meshes are in world coordinates with
  no transform, so the translate is the whole move.
- <out>/lane-pass.json is the original scene manifest with that stage.
- <out>/bundle/bundle.json is the field bundle with the new rows and instances (the
  truth the task scores against); copied instances keep their mesh file names, which
  only the cut evaluation reads, and that is off for the mapping task.
- <out>/robot_profile.json is the original, copied.

The copies are exact duplicates of the originals' shapes, shifted: rows 8 to 12 look
like rows 3 to 7.

    ~/construction-sim/.venv/bin/python scripts/build_map_field.py \\
        --scene runs/gen3-isaac-weeding/lane-pass.json --field runs/gen3-weeding-field \\
        --out runs/gen3-map-field-12 --copy 5
"""

import argparse
import json
import os
import shutil
import statistics
from pathlib import Path


def plan(bundle, copy):
    """(shift_m, rows to copy, new rows, new instances) for copying the last `copy` rows
    `copy` row pitches toward +y."""
    rows = sorted(bundle["rows"], key=lambda r: statistics.fmean(e[1] for e in r["endpoints_m"]))
    ys = [statistics.fmean(e[1] for e in r["endpoints_m"]) for r in rows]
    pitch = statistics.median(b - a for a, b in zip(ys, ys[1:]))
    shift = copy * pitch
    source = rows[-copy:]
    lo, hi = ys[-copy] - pitch / 2, ys[-1] + pitch / 2
    base = len(rows)
    new_rows = []
    for k, r in enumerate(source):
        row = json.loads(json.dumps(r))
        row["endpoints_m"] = [[e[0], e[1] + shift, *e[2:]] for e in r["endpoints_m"]]
        for key in ("id", "row_id", "name"):
            if key in row:
                row[key] = f"{row[key]}_copy{base + k}"
        new_rows.append(row)
    new_instances = []
    for inst in bundle["instances"]:
        if lo <= inst["position_m"][1] < hi:
            c = json.loads(json.dumps(inst))
            c["position_m"] = [inst["position_m"][0], inst["position_m"][1] + shift, *inst["position_m"][2:]]
            c["id"] = inst["id"] + "_copy"
            c["copy_of"] = inst["id"]
            if c.get("row_id"):
                c["row_id"] = c["row_id"] + "_copy"
            for m in c.get("meshes") or []:
                if "bounds_m" in m:
                    m["bounds_m"] = [[b[0], b[1] + shift, *b[2:]] for b in m["bounds_m"]]
            new_instances.append(c)
    return shift, source, new_rows, new_instances


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--field", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--copy", type=int, default=5)
    args = parser.parse_args()
    from pxr import Sdf, Usd, UsdGeom

    scene = json.loads(args.scene.read_text())
    source_stage = (args.scene.parent / scene["stage"]).resolve(strict=True)
    bundle = json.loads((args.field / "bundle/bundle.json").read_text())
    shift, _, new_rows, new_instances = plan(bundle, args.copy)

    args.out.mkdir(parents=True, exist_ok=False)
    original = Usd.Stage.Open(str(source_stage))
    prims = {str(p.GetName()).split("_", 1)[1]: p.GetPath() for p in original.GetPrimAtPath("/World/Field").GetChildren()}
    layer = Sdf.Layer.CreateNew(str(args.out / "map-field.usda"))
    layer.subLayerPaths.append(os.path.relpath(source_stage, args.out))
    stage = Usd.Stage.Open(layer)
    stage.SetEditTarget(layer)
    # Stage units, up axis and default prim are read from the root layer only.
    UsdGeom.SetStageMetersPerUnit(stage, UsdGeom.GetStageMetersPerUnit(original))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.GetStageUpAxis(original))
    stage.SetDefaultPrim(stage.GetPrimAtPath(original.GetDefaultPrim().GetPath()))
    for k, inst in enumerate(new_instances):
        target = prims[inst["copy_of"]]
        prim = stage.DefinePrim(f"/World/Field/c{k}_{inst['id']}", "Xform")
        prim.GetReferences().AddInternalReference(target)
        UsdGeom.Xformable(prim).AddTranslateOp().Set((0.0, shift, 0.0))
    layer.Save()

    scene["stage"] = "map-field.usda"
    (args.out / "lane-pass.json").write_text(json.dumps(scene, indent=2))
    (args.out / "bundle").mkdir()
    bundle["rows"] = bundle["rows"] + new_rows
    bundle["instances"] = bundle["instances"] + new_instances
    bundle["provenance"] = {"derived_from": str(args.field.resolve()), "copied_rows": args.copy,
                            "shift_m": round(shift, 4), "builder": "scripts/build_map_field.py"}
    (args.out / "bundle/bundle.json").write_text(json.dumps(bundle))
    shutil.copy(args.field / "robot_profile.json", args.out / "robot_profile.json")
    print(json.dumps({"rows": len(bundle["rows"]), "instances": len(bundle["instances"]),
                      "added_prims": len(new_instances), "shift_m": round(shift, 4)}))


if __name__ == "__main__":
    main()
