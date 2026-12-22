"""Retarget Rivera's FBX pivots, four-bar bucket linkage and three cylinder pairs."""

import json
import numpy as np
from pxr import Gf, UsdGeom, Usd, Vt
from scipy.spatial.transform import Rotation
from scene_pipeline.inicio_usd import _class

Y_UP = Rotation.from_euler("z", -90, degrees=True).as_matrix()


def anchored(rotation, source, target, scale=1.0):
    mat = np.eye(4)
    mat[:3, :3] = rotation * scale
    mat[:3, 3] = target - mat[:3, :3] @ source
    return mat


def at(matrix, point):
    return matrix[:3, :3] @ point + matrix[:3, 3]


class RiveraLoader:
    def __init__(self, stage, folder, label):
        root = "/World/RiveraExcavator"
        prim = UsdGeom.Xform.Define(stage, root).GetPrim()
        prim.GetReferences().AddReference(str(folder / "excavator.usdc"), "/Excavator")
        _class(prim, label)
        self.pins = {
            key: Y_UP @ value
            for key, value in json.loads((folder / "pins.json").read_text()).items()
        }
        self.ops = {}
        for name in self.pins:
            xf = UsdGeom.Xformable(stage.GetPrimAtPath(root + "/" + name))
            self.ops[name] = xf.MakeMatrixXform()

        self.hoses = []
        for name, (start, end, chain) in json.loads(
            (folder / "hoses.json").read_text()
        ).items():
            obj = stage.GetPrimAtPath(f"{root}/{start}/Visual_{name}")
            mesh = next(
                UsdGeom.Mesh(p) for p in Usd.PrimRange(obj) if p.IsA(UsdGeom.Mesh)
            )
            points = np.array(mesh.GetPointsAttr().Get())
            nearest = np.argmin(
                np.linalg.norm(
                    points[:, None, :] - np.asarray(chain)[None, :, :], axis=2
                ),
                axis=1,
            )
            blend = (nearest / (len(chain) - 1))[:, None]
            self.hoses.append((mesh, start, end, points, blend))
        self.last_pose = None

    def update(self, pos, rot):
        state = np.concatenate([rot[k].ravel() for k in rot] + [pos[k] for k in pos])
        if self.last_pose is not None and np.array_equal(state, self.last_pose):
            return
        self.last_pose = state
        p = self.pins
        pose = {
            "base": anchored(rot["base"], p["base"], pos["base"], 0.89),
            "house": anchored(rot["house"], p["boom"], pos["boom"], 0.96),
        }
        for name, child in (("boom", "stick"), ("stick", "bucket")):
            delta = p[child] - p[name]
            angle = np.arctan2(delta[2], delta[0])
            scale = np.linalg.norm(pos[child] - pos[name]) / np.linalg.norm(delta)
            pose[name] = anchored(
                rot[name] @ Rotation.from_euler("y", angle).as_matrix(),
                p[name],
                pos[name],
                scale,
            )
        pose["bucket"] = anchored(
            rot["bucket"] @ Rotation.from_euler("y", 94, degrees=True).as_matrix(),
            p["bucket"],
            pos["bucket"],
            1.18,
        )
        anchor = lambda link, pin: at(pose[link], p[pin])
        left = rot["house"][:, 1]
        h, k = anchor("bucket", "hlink"), anchor("stick", "linkage")
        chord = k - h
        distance = np.linalg.norm(chord)
        axis = chord / distance
        radius_h = np.linalg.norm(p["bucket_rod"] - p["hlink"])
        radius_k = np.linalg.norm(p["bucket_rod"] - p["linkage"])
        along = np.clip(
            (radius_h**2 - radius_k**2 + distance**2) / (2 * distance), 0, distance
        )
        pin = (
            h
            + along * axis
            + np.sqrt(max(0, radius_h**2 - along**2)) * np.cross(left, axis)
        )

        def aim(name, other, start, end, stretch=False):
            rest = p[other] - p[name]
            delta = end - start
            pitch = np.arctan2(rest[2], rest[0]) - np.arctan2(
                delta[2], np.dot(delta, rot["house"][:, 0])
            )
            rotation = rot["house"] @ Rotation.from_euler("y", pitch).as_matrix()
            if stretch:
                u = rest / np.linalg.norm(rest)
                rotation = rotation @ (
                    np.eye(3)
                    + (np.linalg.norm(delta) / np.linalg.norm(rest) - 1)
                    * np.outer(u, u)
                )
            pose[name] = anchored(rotation, p[name], start)

        aim("hlink", "bucket_rod", h, pin, True)
        aim("linkage", "bucket_rod", k, pin, True)
        for cylinder, lo, hi in (
            ("boom", anchor("house", "boom_barrel"), anchor("boom", "boom_rod")),
            ("arm", anchor("boom", "arm_barrel"), anchor("stick", "arm_rod")),
            ("bucket", anchor("stick", "bucket_barrel"), pin),
        ):
            barrel, rod = cylinder + "_barrel", cylinder + "_rod"
            aim(barrel, rod, lo, hi)
            aim(rod, barrel, hi, lo)
        for name, mat in pose.items():
            mat[:3, :3] = mat[:3, :3] @ Y_UP
            self.ops[name].Set(Gf.Matrix4d(mat.T.tolist()))

        for mesh, start, end, points, blend in self.hoses:
            relative = np.linalg.solve(pose[start], pose[end])
            other = points @ relative[:3, :3].T + relative[:3, 3]
            coords = points + blend * (other - points)
            mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(coords.astype("f4")))
            mesh.GetExtentAttr().Set(
                [Gf.Vec3f(*coords.min(0)), Gf.Vec3f(*coords.max(0))]
            )
