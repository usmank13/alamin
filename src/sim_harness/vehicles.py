"""Backend-independent embodiment descriptions with named simulator bindings."""

import json
import os
from dataclasses import dataclass
from pathlib import Path
from .camera_rig import CameraRig, PinholeProjection


@dataclass(frozen=True)
class Vehicle:
    definition: dict
    backend: str

    @property
    def binding(self):
        common = {k: self.definition[k] for k in ("asset",) if k in self.definition}
        return {**common, **self.definition["backends"][self.backend]}

    def author_cameras(self, target, parents):
        from .camera_backends import add_mujoco_cameras, add_usd_cameras

        if self.backend == "isaac":
            return add_usd_cameras(target, self.rig, parents)
        return add_mujoco_cameras(target, self.rig, parents)

    def source_asset(self, directory, *, adapter):
        binding = self.binding
        if binding["adapter"] != adapter:
            raise ValueError(
                f"{self.definition['id']} uses {binding['adapter']} for {self.backend}, expected {adapter}"
            )
        return Path(directory) / binding["asset"]

    @property
    def rig(self):
        return CameraRig.from_dict(self.definition)

    def apply_mjcf_cameras(self, model):
        """Bind the shared optics and mounts to cameras in a compiled source asset."""
        import numpy as np

        for camera in self.rig.cameras:
            i = model.camera(camera.name).id
            parent = model.body(self.definition["links"][camera.parent]).id
            if model.cam_bodyid[i] != parent:
                raise ValueError(
                    f"{camera.name} is not attached to its declared {camera.parent} mount"
                )
            lens = PinholeProjection(camera)
            model.cam_fovy[i] = np.degrees(
                2 * np.arctan(lens.height / (2 * lens.focal))
            )
            model.cam_pos[i] = camera.position
            model.cam_quat[i] = camera.graphics_quaternion


def catalog():
    sources = [Path(__file__).with_name("vehicle_configs")]
    sources.extend(
        Path(p) for p in os.getenv("ALAMIN_VEHICLE_PATH", "").split(os.pathsep) if p
    )
    vehicles = {}
    for directory in sources:
        for file in sorted(directory.glob("*.json")):
            spec = json.loads(file.read_text())
            name = spec["id"]
            if name in vehicles:
                raise ValueError(f"Duplicate vehicle {name} in {file}")
            vehicles[name] = spec
    return vehicles


def resolve(name, backend):
    vehicles = catalog()
    if name not in vehicles:
        raise ValueError(
            f"Unknown vehicle {name}. Available: {', '.join(sorted(vehicles))}"
        )
    spec = vehicles[name]
    if backend not in spec["backends"]:
        raise ValueError(f"{name} has no {backend} binding")
    key = os.getenv("ALAMIN_VEHICLE_CAMERAS")
    if key:
        # Another camera list of the vehicle in its rig's place (the truck's retrofit
        # `nav_cameras` when it runs the Rhizome stack): `nav_front` stands where `front`
        # did, and cameras the list does not replace (the bed camera) are kept.
        swapped = [dict(c, name=c["name"].removeprefix("nav_")) for c in spec[key]]
        names = {c["name"] for c in swapped}
        spec = dict(spec, cameras=swapped + [c for c in spec["cameras"] if c["name"] not in names])
    return Vehicle(spec, backend)
