"""Compare the first static capture against separate axial depth observations."""

import numpy as np

from ..contracts import sha256, read_json
from ..sensor_archive import read_camera_frame
from .evidence import inspect
from .plant import rigid


def study_reference(study, model, scene):
    """Reproduce the cauliflower study's sampling region without reading its scores."""
    if model["scope"] != "plant" or model.get("query") != "fourth":
        raise ValueError("Expected a plant fit for --study")
    mapping = read_json(study / "results/test_assets/review_map.json")
    matches = [r["src"] for r in mapping if r["key"] == model["specimen"]]
    if len(matches) != 1 or not isinstance(matches[0], str) or "/" in matches[0]:
        raise ValueError("Expected one specimen in the review map")
    path = study / "data/real" / (matches[0] + ".npz")
    meta = read_json(scene / "bundle/camera.json")
    with np.load(path, allow_pickle=False) as data:
        k = data["K"][3]
        p = data["P"][3] @ rigid(meta["local_to_original"])
        z, seg = data["z"][3], data["seg"][3]
    if z.dtype != np.uint8 or z.shape != (448, 512) or seg.shape != z.shape:
        raise ValueError("Expected canonical 4 mm depth codes and registered segment IDs")
    pose = np.linalg.inv(rigid(p))
    pose[:3, 3] /= 1000
    y, x = np.mgrid[:448, :512]
    mask = (x - 255.5) ** 2 + (y - 223.5) ** 2 <= (100 / 0.5625) ** 2
    mask &= (x % 4 == 2) & (y % 4 == 2) & np.isin(seg, [2, 6])
    depth = np.where((z > 0) & (z < 255) & mask, z.astype(float) * 0.004, np.nan)
    return path, k, pose, depth


def depth_errors(observed, rendered, *, cap_mm=None):
    if observed.ndim != 2 or rendered is None or rendered.shape != observed.shape:
        raise ValueError("Depth images must have the same height and width")
    keep = np.isfinite(observed) & (observed > 0)
    if keep.sum() < 25:
        raise ValueError("Insufficient reference depth (need at least 25 valid samples)")
    if not np.all(np.isfinite(rendered[keep]) & (rendered[keep] > 0)):
        raise ValueError("Missing simulated returns at measured pixels")
    errors = (rendered[keep].astype(float) - observed[keep]) * 1000
    absolute = np.abs(errors)
    return dict(
        samples=int(keep.sum()),
        mae_mm=float(absolute.mean()),
        bias_mm=float(errors.mean()),
        p95_mm=float(np.percentile(absolute, 95)),
        cap_mm=cap_mm,
        score_mm=float(np.minimum(absolute, cap_mm).mean() if cap_mm else absolute.mean()),
    )


def score(scene, archive, tolerance_mm, *, study=None, reference=None):
    if not np.isfinite(tolerance_mm) or tolerance_mm <= 0:
        raise ValueError("Expected positive finite tolerance in mm")
    model = inspect(scene)
    meta = read_json(archive / "manifest.json")
    engine = meta["engine"]
    if engine not in ("mujoco", "isaac") or not meta["complete"] or meta["frames"] < 1:
        raise ValueError("Expected a complete simulator archive")
    manifest = engine + ".json"
    config = read_json(scene / manifest)
    if (
        meta["manifest_sha256"] != model["artifacts"][manifest]
        or meta["stage_sha256"] != model["artifacts"][config["stage"]]
    ):
        raise ValueError("Archive comes from a different model")
    name = config["rig"]["cameras"][0]["name"]
    frame = read_camera_frame(archive, name, 0)
    if study is not None:
        path, k, pose, depth = study_reference(study, model, scene)
        scope, cap = "cauliflower_fourth_view", 50
        if tolerance_mm >= cap:
            raise ValueError("Tolerance must be smaller than the 50 mm study cap")
    else:
        path = reference
        with np.load(path, allow_pickle=False) as data:
            k, pose, depth = data["K"], rigid(data["world_from_optical"]), data["depth_m"]
        scope, cap = "registered_axial_depth", None
    if (
        frame.K.shape != (3, 3)
        or k.shape != (3, 3)
        or not np.allclose(frame.K, k, atol=1e-5, rtol=0)
        or not np.allclose(frame.world_from_optical, pose, atol=1e-5, rtol=0)
    ):
        raise ValueError("Reference and capture intrinsics or camera pose disagree")
    if depth.dtype.kind not in "fiu":
        raise ValueError("Expected real-valued depth")
    metrics = depth_errors(depth, frame.depth_m, cap_mm=cap)
    return dict(
        schema_version=1,
        scope=scope,
        engine=engine,
        camera=name,
        frame=0,
        reference_sha256=sha256(path),
        stage_sha256=meta["stage_sha256"],
        manifest_sha256=meta["manifest_sha256"],
        capture_sha256=sha256(archive / name / "depth/000000.png"),
        **metrics,
        tolerance_mm=tolerance_mm,
        passed=bool(model["passed"] and metrics["score_mm"] <= tolerance_mm),
    )
