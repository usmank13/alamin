"""Pinhole camera descriptions shared by simulation backends.

Positions are metres; quaternions rotate optical (+X right, +Y down, +Z forward)
coordinates into the named mount frame. Pixel centres are indexed from zero.
"""
from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class CameraSpec:
    name: str
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    parent: str | None = None
    position: tuple = (0., 0., 0.)
    quaternion_wxyz: tuple = (1., 0., 0., 0.)
    modalities: tuple = ("rgb", "depth")

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Camera name must be nonempty")
        if any(type(n) is not int or n < 1 for n in (self.width, self.height)):
            raise ValueError("Image dimensions must be positive integers")
        if not np.isfinite([self.fx, self.fy, self.cx, self.cy]).all() or min(self.fx, self.fy) <= 0:
            raise ValueError("Expected finite pinhole calibration with positive focal lengths")
        for key, length in (("position", 3), ("quaternion_wxyz", 4)):
            value = np.asarray(getattr(self, key), dtype=float)
            if value.shape != (length,) or not np.isfinite(value).all():
                raise ValueError(f"Invalid camera {key}")
            object.__setattr__(self, key, tuple(value))
        if not np.isclose(np.linalg.norm(self.quaternion_wxyz), 1., atol=1e-6):
            raise ValueError("Expected a unit camera quaternion")
        modes = tuple(self.modalities)
        if not modes or len(set(modes)) != len(modes) or set(modes) - {"rgb", "depth", "semantic"}:
            raise ValueError("Invalid camera modalities")
        object.__setattr__(self, "modalities", modes)

    @property
    def K(self):
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1.]], dtype=float)

    @property
    def graphics_quaternion(self):
        # Optical -> camera-graphics basis differs by a half turn about local X.
        w, x, y, z = self.quaternion_wxyz
        return (-x, w, z, -y)


@dataclass(frozen=True)
class CameraRig:
    cameras: tuple[CameraSpec, ...]

    def __post_init__(self):
        cameras = tuple(self.cameras)
        if len({c.name for c in cameras}) != len(cameras):
            raise ValueError("Camera names must be unique within a rig")
        object.__setattr__(self, "cameras", cameras)

    @classmethod
    def from_dict(cls, config):
        return cls(tuple(CameraSpec(**entry) for entry in config["cameras"]))


@dataclass
class CameraFrame:
    time_s: float
    K: np.ndarray
    world_from_optical: np.ndarray
    rgb: np.ndarray | None = None
    depth_m: np.ndarray | None = None
    semantic_ids: np.ndarray | None = None


class CameraRuntime(Protocol):
    def step(self, n: int = 1) -> None: ...
    def capture(self) -> dict[str, CameraFrame]: ...
    def close(self) -> None: ...


class PinholeProjection:
    """Sample a symmetric render at the requested calibrated pixel rays.

    This also handles off-centre principal points and non-square pixels on
    renderers that force their horizontal aperture from the output aspect.
    Standard centred square-pixel cameras use the native image directly.
    """
    def __init__(self, spec):
        self.focal = max(spec.fx, spec.fy)

        def axis(size, focal, center):
            offsets = (np.arange(size) - center) * self.focal / focal
            native = int(np.ceil(2 * np.max(np.abs(offsets)) + 1))
            pixels = np.floor(offsets + native / 2).astype(int)
            return native, pixels

        self.width, self.x = axis(spec.width, spec.fx, spec.cx)
        self.height, self.y = axis(spec.height, spec.fy, spec.cy)
        self.native = (self.width == spec.width and self.height == spec.height
                       and np.array_equal(self.x, np.arange(spec.width))
                       and np.array_equal(self.y, np.arange(spec.height)))

    def sample(self, image):
        if image.shape[:2] != (self.height, self.width):
            raise RuntimeError(f"Unexpected rendered frame size {image.shape}")
        return image.copy() if self.native else image[self.y[:, None], self.x]
