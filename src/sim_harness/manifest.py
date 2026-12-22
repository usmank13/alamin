"""The portable part of a simulator launch. No engine, Kit or robot imports."""
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

from .camera_rig import CameraRig


@dataclass(frozen=True)
class RuntimeManifest:
    path: Path
    config: dict
    stage: Path
    rig: CameraRig
    sha256: str

    @classmethod
    def load(cls, path):
        if isinstance(path, cls):
            return path
        path = Path(path)
        raw = path.read_bytes()
        cfg = json.loads(raw)
        if not isinstance(cfg, dict) or type(cfg.get("schema_version")) is not int or cfg["schema_version"] != 1:
            raise ValueError(f"{path}: expected simulation manifest schema_version 1")
        engine = cfg.get("engine")
        if engine not in ("mujoco", "isaac"):
            raise ValueError(f"{path}: unknown engine {engine!r}")
        render = cfg.get("render") or {}
        if not isinstance(render, dict) or type(render.get("double_sided", False)) is not bool:
            raise ValueError(f"{path}: expected render options with boolean double_sided")
        if "physics_backend" in cfg and (engine != "isaac" or cfg["physics_backend"] not in ("physx", "newton")):
            raise ValueError(f"{path}: physics_backend must be physx or newton on Isaac")
        if engine == "isaac" or "timestep_s" in cfg:
            dt = cfg.get("timestep_s")
            if type(dt) not in (float, int) or not math.isfinite(dt) or dt <= 0:
                raise ValueError(f"{path}: expected positive finite timestep_s")
        fps = cfg.get("capture_fps", 1)
        if type(fps) is not int or fps < 1:
            raise ValueError(f"{path}: expected positive integer capture_fps")
        if not isinstance(cfg.get("stage"), str) or not cfg["stage"].strip():
            raise ValueError(f"{path}: expected stage path")
        stage = (path.parent / cfg["stage"]).resolve()
        if not stage.is_file():
            raise FileNotFoundError(stage)
        try:
            if not isinstance(cfg["rig"]["cameras"], list):
                raise ValueError("expected a camera list")
            rig = CameraRig.from_dict(cfg["rig"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"{path}: invalid camera rig ({error})") from error
        return cls(path, cfg, stage, rig, hashlib.sha256(raw).hexdigest())

    def stage_sha256(self):
        with self.stage.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()

    def check_step(self, dt):
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError(f"{self.path}: invalid engine timestep {dt}")
        declared = self.config.get("timestep_s", dt)
        if not math.isclose(dt, declared, rel_tol=1e-6):
            raise ValueError(f"{self.path}: timestep_s {declared} differs from stage timestep {dt}")
