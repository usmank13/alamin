"""Reconstruct the visible MPM soil surface from each recorded particle state."""

import os
import sys
from importlib.util import find_spec
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.ndimage import gaussian_filter
import trimesh
from PIL import Image


def prepare(tree):
    world = tree.find("worldbody")
    for geom in list(world.findall("geom")):
        if geom.get("name", "").startswith("soil_mpm_"):
            world.remove(geom)
    # Reserve a mesh display list large enough for the soil contours.
    template = Path("scene/soil_surface_capacity.obj")
    mesh = trimesh.creation.icosphere(subdivisions=6)
    mesh.visual = trimesh.visual.TextureVisuals(uv=mesh.vertices[:, :2] * .5 + .5)
    template.write_text(mesh.export(file_type="obj", include_normals=True, write_texture=False))
    rng = np.random.default_rng(517)
    noise = rng.standard_normal((256, 256))
    tone = 1 + .17 * noise + .29 * gaussian_filter(noise, 1, mode="wrap")
    color = np.clip(tone[:, :, None] * [109, 78, 52], 0, 255).astype("uint8")
    Image.fromarray(color).save("scene/soil_grain.png")
    assets = tree.find("asset")
    ET.SubElement(assets,"texture",name="soil_grain",type="2d",file="soil_grain.png")
    ET.SubElement(assets,"material",name="loose_earth",texture="soil_grain",specular=".02",shininess=".01")
    ET.SubElement(tree.find("asset"), "mesh", name="earth_surface", file=template.name)
    ET.SubElement(
        world,
        "geom",
        name="soil_surface",
        type="mesh",
        mesh="earth_surface",
        material="loose_earth",
        mass="0",
        contype="0",
        conaffinity="0",
    )


class Surface:
    def __init__(self, model, renderer):
        if find_spec("warp") is None:
            kit = Path(os.environ.get("ISAAC_ROOT", Path.home() / "isaacsim-6.1/verified"))
            sys.path.extend(str(path) for path in (kit / "extscache").glob("omni.warp.core-*"))
        import warp as wp

        self.wp = wp
        self.m = model
        self.ctx = renderer._mjr_context
        self.g = model.geom("soil_surface").id
        self.mesh = model.geom_dataid[self.g]
        self.capacity = (
            model.mesh_vertnum[self.mesh],
            model.mesh_normalnum[self.mesh],
            model.mesh_facenum[self.mesh],
        )
        self.mass = np.load("scene/mixed-seeds.npz")["mass"]
        self.spacing = 0.13

    def update(self, data, xyz):
        v, f, vn = reconstruct(xyz,self.mass,self.wp,self.spacing)
        if len(v) > min(self.capacity[:2]) or len(f) > self.capacity[2]:
            raise ValueError("Soil surface exceeds display mesh capacity")
        m, j = self.m, self.mesh
        va, na, fa = m.mesh_vertadr[j], m.mesh_normaladr[j], m.mesh_faceadr[j]
        m.mesh_vert[va : va + len(v)] = v
        m.mesh_normal[na : na + len(v)] = vn
        m.mesh_face[fa : fa + len(f)] = f
        ta = m.mesh_texcoordadr[j]
        if ta < 0 or m.mesh_texcoordnum[j] < len(v):
            raise ValueError("Soil display mesh lacks texture coordinates")
        m.mesh_texcoord[ta:ta+len(v)] = (v[:,:2] + v[:,2,None]*[.32,.47]) / .70
        m.mesh_facetexcoord[fa:fa+len(f)] = f
        m.mesh_facenormal[fa : fa + len(f)] = f
        m.mesh_facenum[j] = len(f)
        data.geom_xpos[self.g] = 0
        data.geom_xmat[self.g] = np.eye(3).ravel()
        mj.mjr_uploadMesh(m, self.ctx, j)


def reconstruct(xyz,mass,wp,s=.13):
    # Sample occupied volume on a common world-space lattice throughout the replay.
    inside = (
        (abs(xyz[:, 0]) < 40)
        & (abs(xyz[:, 1]) < 28)
        & (xyz[:, 2] > -6)
        & (xyz[:, 2] < 15)
    )
    pts = xyz[inside] / s
    origin = np.floor(pts.min(0)).astype(int) - 3
    local = pts - origin
    grid = np.floor(local).astype(int)
    fraction = local - grid
    volumes = mass[inside] / (1650 * s**3)
    density = np.zeros(grid.max(0) + 5, dtype="f4")
    # Distribute particle volume continuously as a moving load crosses grid cells.
    for offset in np.ndindex(2, 2, 2):
        weight = np.where(offset, fraction, 1 - fraction).prod(axis=1)
        np.add.at(density, tuple((grid + offset).T), volumes * weight)
    density = gaussian_filter(density, 0.77, radius=2)
    verts, tris = wp.MarchingCubes.extract_surface_marching_cubes(
        wp.array(density, device="cuda:0"), 0.16
    )
    v = (verts.numpy() + origin) * s
    f = tris.numpy().reshape(-1, 3)
    # Orient faces toward decreasing particle density.
    normals = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    idx = tuple(np.rint(v[f].mean(1) / s - origin).astype(int).T)
    gradient = np.column_stack([a[idx] for a in np.gradient(density)])
    if np.sum(normals * gradient) > 0:
        f = f[:, ::-1]
        normals = -normals
    vn = np.zeros_like(v)
    for i in range(3):
        np.add.at(vn, f[:, i], normals)
    vn /= np.maximum(1e-12, np.linalg.norm(vn, axis=1, keepdims=True))
    return v, f, vn


def reconstruct_truck_load(xyz, mass, wp, origin, rotation, bounds):
    """Use a bed-fixed lattice for isolated cargo and a site lattice for other soil."""
    local = (xyz - origin) @ rotation
    lo, hi = np.asarray(bounds)
    aboard = np.all((local >= lo) & (local <= hi), axis=1)
    # Use a single continuous surface while a scoop or a discharge crosses the tray.
    nearby = np.all((local >= lo - 1) & (local <= hi + 1), axis=1)
    if not aboard.any() or np.any(nearby & ~aboard):
        return reconstruct(xyz, mass, wp)
    vertices, faces, normals = reconstruct(local[aboard], mass[aboard], wp)
    vertices = vertices @ rotation.T + origin
    normals = normals @ rotation.T
    if not (~aboard).any():
        return vertices, faces, normals
    ground, ground_faces, ground_normals = reconstruct(xyz[~aboard], mass[~aboard], wp)
    return (np.vstack((vertices, ground)), np.vstack((faces, ground_faces + len(vertices))),
            np.vstack((normals, ground_normals)))
