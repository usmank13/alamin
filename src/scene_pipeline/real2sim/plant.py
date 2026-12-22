"""Bridge the curved Inicio fit exports and the separate four-camera study archive."""

import numpy as np
from scipy.spatial.transform import Rotation

from sim_harness.camera_rig import CameraSpec
from ..contracts import read_json, write_json
from .evidence import claim, inventory


def rigid(matrix):
    a = np.asarray(matrix, dtype=float)
    if (
        a.shape != (4, 4)
        or not np.isfinite(a).all()
        or not np.allclose(a[3], [0, 0, 0, 1])
        or not np.allclose(a[:3, :3].T @ a[:3, :3], np.eye(3), atol=1e-6)
        or not np.isclose(np.linalg.det(a[:3, :3]), 1)
    ):
        raise ValueError("Expected a proper rigid 4x4 transform")
    return a


def query_camera(meta):
    k = np.asarray(meta["K"], dtype=float)
    if k.shape != (3, 3) or not np.allclose(k[2], [0, 0, 1]) or k[0, 1] or k[1, 0]:
        raise ValueError("Expected rectified intrinsics")
    pose = np.linalg.inv(rigid(meta["P"]))
    pose[:3, 3] /= 1000
    quat = Rotation.from_matrix(pose[:3, :3]).as_quat(scalar_first=True)
    return CameraSpec(
        "query", 512, 448, k[0, 0], k[1, 1], k[0, 2], k[1, 2], position=pose[:3, 3], quaternion_wxyz=quat
    )


def read_fit(path):
    # Only the fitter's plain triangle format. No external materials or file references.
    lines = path.read_text().splitlines()
    if not lines or lines[0] != "# Fitted Inicio asset in mm. Z is up.":
        raise ValueError("Expected a fitted Inicio OBJ with explicit mm and Z-up header")
    vertices, faces, organs = [], [], []
    organ = "unknown"
    for line in lines[1:]:
        if not line.strip():
            continue
        tag, *values = line.split()
        if tag == "o" and len(values) == 1:
            organ = values[0]
        elif tag == "v" and len(values) == 3:
            vertices.append(list(map(float, values)))
        elif tag == "f" and len(values) == 3:
            faces.append(list(map(int, values)))
            organs.append(organ)
        else:
            raise ValueError("Unsupported fitted OBJ record")
    v = np.asarray(vertices, dtype=float) / 1000
    f = np.asarray(faces, dtype=np.int32) - 1
    if len(v) < 4 or not np.isfinite(v).all() or not len(f) or f.min() < 0 or f.max() >= len(v):
        raise ValueError("Invalid fitted mesh")
    return v, f, organs


def portable_camera(path):
    """Read only portable calibration and source coverage, never the private RGB arrays."""
    with np.load(path, allow_pickle=False) as data:
        k, p, z = data["K"], data["P"], data["z"]
        if (
            k.shape != (3, 3, 3)
            or p.shape != (3, 4, 4)
            or z.shape != (2, 448, 512)
            or z.dtype != np.uint8
            or not np.isfinite(k).all()
        ):
            raise ValueError("Expected two registered source crops and a third query calibration")
        for pose in p:
            rigid(pose)
        valid = ((z > 0) & (z < 255)).sum(axis=(1, 2))
        if not valid.all():
            raise ValueError("Each source must supply valid depth")
        meta = dict(
            K=k[2].tolist(),
            P=p[2].tolist(),
            local_to_original=rigid(data.get("local_to_original", np.eye(4))).tolist(),
        )
        if "crop_to_world" in data:
            meta["crop_to_world"] = rigid(data["crop_to_world"]).tolist()
        return meta, valid.tolist()


def plant(path, root, *, views=None, kind=None):
    inputs = {
        "mesh": path,
        "fit": path.with_suffix(".json"),
        "camera": views or path.with_name("camera.json"),
    }
    fit = read_json(inputs["fit"])
    if views is None:
        meta = read_json(inputs["camera"])
    else:
        meta, valid = portable_camera(views)
    camera = query_camera(meta)
    rigid(meta["local_to_original"])
    v, f, organs = read_fit(path)
    level = float(fit["level"]) / 1000
    if not np.isfinite(level):
        raise ValueError("Invalid fitted bed level")
    np.savez_compressed(root / "plant.npz", vertices=v, faces=f, face_organs=organs)
    # Retain the editable parameters but keep the study's precomputed scores out of the model.
    write_json(root / "fit.json", fit)
    write_json(
        root / "camera.json",
        {k: meta[k] for k in ("K", "P", "local_to_original", "crop_to_world") if k in meta},
    )
    mesh = dict(
        file="plant.npz",
        rgba=[0.18, 0.45, 0.08, 1],
        class_id=2,
        bounds_m=[v.min(axis=0).tolist(), v.max(axis=0).tolist()],
    )
    instance = dict(id="plant", category="crop", meshes=[mesh], position_m=[0, 0, level])
    claims = [
        claim("template", fit["i"], "index", "fitted", "fit"),
        claim("bed_level", level, "m", "fitted", "fit"),
        claim("mesh_extent_xyz", np.ptp(v, axis=0).tolist(), "m", "fitted", "mesh"),
        claim("query_intrinsics", meta["K"], "px", "sourced", "camera"),
        claim("local_to_optical", meta["P"], "translation mm", "fitted", "camera"),
    ]
    if "grammar" in fit:
        claims.append(claim("grammar_controls", fit["grammar"], "template parameters", "fitted", "fit"))
    if views is not None:
        claims.append(claim("source_depth_returns", valid, "pixels", kind, "camera"))
    ledger = inventory(
        "plant",
        "estimated local bed, Z up, metres",
        inputs,
        claims,
        [
            "Compare a separate view against sensor depth. Predictions are hypotheses.",
            "Template organs are visual only. Their identity, mechanics and hidden surfaces are unverified.",
            "Flat soil and friction are assumptions.",
        ],
    )
    ledger.update(specimen=path.parent.name, variant=path.stem, query="fourth" if views is None else "third")
    return np.full((3, 3), level), [[-1, -1], [1, 1]], [instance], camera, ledger
