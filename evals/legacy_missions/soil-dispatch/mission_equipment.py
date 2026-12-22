"""Bind the two visual assets to the haul mission's measured link poses."""

import json
from pathlib import Path
import numpy as np
from pxr import Gf, Usd, UsdGeom
from scipy.spatial.transform import Rotation
from scene_pipeline.inicio_usd import _class


class MissionEquipment:
    parts = ("base", "house", "boom", "stick", "bucket")

    def __init__(self, views, core):
        self.core = core
        self.truck = views.truck
        stage = views.stage
        # The station's runs (the excavator and truck assets): beside the live copy of this
        # directory, or named by the eval when it runs the repo's copy.
        import os

        runs = Path(os.environ.get("HAUL_STATION") or Path(__file__).resolve().parents[2]) / "runs"
        folder = runs / "rivera-adt"
        curves = json.loads((folder / "angles.json").read_text())
        self.keys = np.array([(a, int(f)) for f, a in curves.items()])
        source = Usd.Stage.Open(str(folder / "rivera-tip.usdc"))
        self.source = source
        root = views.mount(self.truck.body) + "/Rivera"
        model = UsdGeom.Xform.Define(stage, root)
        model.GetPrim().GetReferences().AddReference(
            str(folder / "rivera-tip.usdc"), "/Truck"
        )
        if self.truck.vehicle.binding.get("paint") == "yellow":
            self.apply_yellow_paint(folder, root, stage)
        model.AddTranslateOp().Set((0.95, 0, -0.27))
        model.AddRotateZOp().Set(90)
        model.AddScaleOp().Set((0.86, 1, 0.975))
        _class(
            model.GetPrim(),
            views.names[int(views.labels.lookup[core.m.geom("chassis").id])],
        )
        self.samples = []
        self.fan_transforms = []
        for p in source.Traverse():
            dest = stage.GetPrimAtPath(p.GetPath().ReplacePrefix("/Truck", root))
            for a in p.GetAttributes():
                if a.GetNumTimeSamples() > 0:
                    # The exported fans animate about an offset pivot. Interpolating
                    # the compensating translation and Euler rotation independently
                    # moves the blades outside the engine bay between authored keys.
                    fan_key = p.GetName() in ("ADT_L_Fan", "ADT_R_Fan") and a.GetName().startswith("xformOp:")
                    samples = self.fan_transforms if fan_key else self.samples
                    samples.append((a, dest.GetAttribute(a.GetName())))
        self.last = None
        self.exc = []
        self.rivera_loader = None
        if self.truck.vehicle.binding["equipment"] == "rivera_pair":
            from rivera_loader import RiveraLoader
            label = views.names[int(views.labels.lookup[core.m.geom("loading_excavator_base").id])]
            self.rivera_loader = RiveraLoader(stage, runs/"rivera-excavator", label)
            self.ids = {part: core.m.body("loading_excavator_"+part).id for part in self.parts}
            return
        cet = UsdGeom.Xform.Define(stage, "/World/CET200")
        cet.GetPrim().GetReferences().AddReference(
            str(runs / "equipment-candidates/cet200-usd/cet200-visual.usdc"), "/cet200"
        )
        _class(
            cet.GetPrim(),
            views.names[
                int(views.labels.lookup[core.m.geom("loading_excavator_base").id])
            ],
        )
        bodies = [
            "RB_TrackFrame",
            "RB_UpperStructure",
            "RB_Boom",
            "RB_Arm",
            "RB_Bucket",
        ]
        path = "/World/CET200/Geometry/TF_Origin"
        for part, link in zip(self.parts, bodies):
            path += "/" + link
            xf = UsdGeom.Xformable(stage.GetPrimAtPath(path))
            xf.ClearXformOpOrder()
            op = xf.AddTransformOp(opSuffix="mission")
            xf.SetResetXformStack(True)
            self.exc.append((part, core.m.body("loading_excavator_" + part).id, op))

    def apply_yellow_paint(self, folder, root, stage):
        """Tint light neutral paint in the authored albedo; retain grime and markings."""
        from PIL import Image
        from pxr import Sdf

        output = self.truck.out / "textures"
        output.mkdir(parents=True, exist_ok=True)
        for part in ("Bed", "Cab", "Front", "FrontChasis", "Chasis"):
            material = "M_ADT_" + part
            path = output / (material + "_Yellow_BaseColor.png")
            texture = Image.open(folder / "maps" / (material + "_BaseColor.png")).convert("RGB")
            rgb = np.asarray(texture, dtype=np.float32) / 255
            high, low = rgb.max(axis=2), rgb.min(axis=2)
            light = np.clip((low - 0.28) / 0.36, 0, 1)
            neutral = np.clip(1 - (high - low) / 0.20, 0, 1)
            amount = (light * neutral)[:, :, None]
            color = rgb * (1 + amount * np.array([0.12, -0.20, -0.88], dtype="f4"))
            Image.fromarray(np.uint8(np.clip(color, 0, 1) * 255 + 0.5)).save(path)
            shader = stage.GetPrimAtPath(root + "/_materials/" + material + "/Image_Texture")
            shader.GetAttribute("inputs:file").Set(Sdf.AssetPath(str(path.resolve())))

    def update(self):
        d = self.core.d
        angle = np.degrees(d.qpos[self.truck.hoist])
        if self.last != angle:
            frame = np.interp(angle, self.keys[:, 0], self.keys[:, 1])
            for src, dst in self.samples:
                dst.Set(src.Get(Usd.TimeCode(frame)))
            for src, dst in self.fan_transforms:
                dst.Set(src.Get(Usd.TimeCode(round(frame))))
            self.last = angle
        if self.rivera_loader:
            self.rivera_loader.update({k:d.xpos[i] for k,i in self.ids.items()},
                                      {k:d.xmat[i].reshape(3,3) for k,i in self.ids.items()})
            return
        # The CET boom and arm meshes use bent/downward rest axes.
        corrections = {
            "boom": (34.12, 5.45264 / 5.6945),
            "stick": (-90.012, 3.01086 / 2.9),
        }
        for part, i, op in self.exc:
            rot = Rotation.from_matrix(d.xmat[i].reshape(3, 3))
            offset, scale = corrections.get(part, (0, 1))
            rot = rot * Rotation.from_euler("y", offset, degrees=True)
            mat = np.eye(4)
            mat[:3, :3] = rot.as_matrix().T * scale
            mat[3, :3] = d.xpos[i]
            op.Set(Gf.Matrix4d(mat.tolist()))

    @staticmethod
    def replaces(m, body):
        while body:
            name = m.body(body).name
            if name == "truck" or name.startswith("loading_excavator_"):
                return True
            body = int(m.body_parentid[body])
        return False
