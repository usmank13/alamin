"""Evaluate one joint against a time-aligned effort and position trace."""
import hashlib
import json
import math
from pathlib import Path

from .camera_rig import CameraRuntime
from .joints import JointIO
from .manifest import RuntimeManifest


def _finite(row, key):
    value = row.get(key) if isinstance(row, dict) else None
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError(f"Expected a finite {key}")
    return value


def compare(runtime: CameraRuntime, joints: JointIO, reference: dict) -> dict:
    """Hold each command up to the next measurement. Never reset to the observations."""
    if not isinstance(reference, dict) or type(reference.get("schema_version")) is not int or reference["schema_version"] != 1:
        raise ValueError("Expected joint trace schema_version 1")
    if reference.get("kind") not in ("analytic", "measured", "simulated"):
        raise ValueError("Declare reference kind as analytic, measured or simulated")
    for key in ("joint", "source"):
        if not isinstance(reference.get(key), str) or not reference[key].strip():
            raise ValueError(f"Missing {key} in reference")
    tolerance = _finite(reference, "tolerance_rad")
    if tolerance <= 0:
        raise ValueError("tolerance_rad must be positive")
    samples = reference.get("samples")
    if not isinstance(samples, list) or len(samples) < 2:
        raise ValueError("Provide at least two samples starting at time zero")
    ticks = []
    for row in samples:
        time_s = _finite(row, "time_s")
        _finite(row, "effort_nm")
        _finite(row, "position_rad")
        tick = round(time_s / joints.timestep)
        if (not ticks and tick != 0) or (ticks and tick <= ticks[-1]):
            raise ValueError("Sample times must start at zero and strictly increase")
        if not math.isclose(time_s, tick * joints.timestep, abs_tol=1e-9, rel_tol=0):
            raise ValueError(f"Sample at {time_s} s is between physics steps")
        ticks.append(tick)

    index = joints.index(reference["joint"])
    joints.enable_effort(index)
    residuals = []
    try:
        for i, row in enumerate(samples):
            if i:
                for _ in range(ticks[i] - ticks[i-1]):
                    joints.set_effort(index, samples[i-1]["effort_nm"])
                    runtime.step()
            residual = joints.position(index) - row["position_rad"]
            if not math.isfinite(residual):
                raise RuntimeError("Nonfinite joint response")
            residuals.append(residual)
    finally:
        joints.set_effort(index, 0.0)
    peak = max(map(abs, residuals))
    return dict(schema_version=1, scope="single_joint_response", joint=reference["joint"],
                kind=reference["kind"], source=reference["source"], timestep_s=joints.timestep,
                steps=ticks[-1], samples=len(samples), residuals_rad=residuals,
                rmse_rad=math.sqrt(math.fsum(x*x for x in residuals) / len(samples)),
                max_abs_error_rad=peak, tolerance_rad=tolerance, passed=peak <= tolerance)


def compare_file(scene: RuntimeManifest, path: Path):
    from .runtime import open_runtime

    raw = path.read_bytes()
    reference = json.loads(raw)
    with open_runtime(scene, motors=True) as (runtime, joints, _):
        result = compare(runtime, joints, reference)
    with scene.stage.open("rb") as stream:
        stage_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    return dict(result, engine=scene.config["engine"], stage_sha256=stage_hash,
                reference_sha256=hashlib.sha256(raw).hexdigest(),
                manifest_sha256=hashlib.sha256(scene.path.read_bytes()).hexdigest())
