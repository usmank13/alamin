import os
"""USD truck site and synchronized RTX sensors for the live haul."""

from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image
from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade, Vt
from scipy.spatial.transform import Rotation
from sim_harness.camera_backends import IsaacCameraAdapter
from sim_harness.camera_rig import CameraRig, CameraSpec
from scene_pipeline.inicio_usd import _mesh, _class, _pose
from scene_pipeline.sensor_archive import Labels, RigArchive
from live_sim import core


class TruckViews:
    def __init__(self, truck, *, record=True):
        import omni.usd

        self.truck = truck
        self.stage = stage = omni.usd.get_context().get_stage()
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdGeom.Xform.Define(stage, "/World")
        sky = UsdLux.DomeLight.Define(stage, "/World/Sky")
        sky.CreateIntensityAttr(425.0)
        sky.CreateColorAttr(Gf.Vec3f(0.65, 0.80, 1.0))
        sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
        sun.CreateIntensityAttr(1500.0)
        sun.AddRotateXYZOp().Set((25, -35, -25))
        m = core.m
        self.ops = {}
        self.labels = Labels(m, "construction", Path("inicio"), core.terrain["cls"])
        self.names = {k: "site_" + str(k) for k in self.labels.classes}
        ids = {v: k for k, v in self.names.items()}
        z = core.terrain_z
        y, x = np.indices(z.shape)
        verts = np.stack((x * 0.2 - 40, y * 0.2 - 28, z), axis=-1).reshape(-1, 3)
        a = np.arange(z.size).reshape(z.shape)[:-1, :-1].ravel()
        faces = np.concatenate(
            (
                np.stack((a, a + 1, a + z.shape[1] + 1), 1),
                np.stack((a, a + z.shape[1] + 1, a + z.shape[1]), 1),
            )
        )
        cls = np.tile(core.terrain["cls"][:-1, :-1].ravel(), 2)
        img = (
            np.asarray(
                Image.open("scene/ground.png").convert("RGB").resize(z.shape[::-1])
            )[::-1]
            / 255
        )
        for k in np.unique(cls):
            ground = _mesh(
                stage,
                "/World/Ground_" + str(k),
                verts,
                faces[cls == k],
                [0.45, 0.33, 0.2],
            )
            ground.CreateDisplayColorAttr(
                Vt.Vec3fArray.FromNumpy(
                    np.ascontiguousarray(img.reshape(-1, 3) ** 2.2, dtype="f4")
                )
            )
            ground.GetDisplayColorPrimvar().SetInterpolation("vertex")
            _class(ground.GetPrim(), self.names[int(k)])
        self.equipment = None
        if truck.vehicle.binding.get("equipment") in ("rivera_cet200","rivera_pair"):
            from mission_equipment import MissionEquipment
            self.equipment = MissionEquipment(self, core)
        self.materials = {}
        for i in range(m.ngeom):
            name = m.geom(i).name
            if (
                m.geom_group[i] >= 3
                or m.geom_rgba[i, 3] < 0.01
                or name.startswith("soil_mpm_")
                or name == "terrain"
            ):
                continue
            body = m.geom_bodyid[i]
            if self.equipment and self.equipment.replaces(m, body):
                continue
            parent = self.mount(body)
            path = parent + "/G" + str(i)
            color = m.geom_rgba[i, :3]
            kind = m.geom_type[i]
            if kind == mj.mjtGeom.mjGEOM_MESH:
                j = m.geom_dataid[i]
                va, fa = m.mesh_vertadr[j], m.mesh_faceadr[j]
                shape = _mesh(
                    stage,
                    path,
                    m.mesh_vert[va : va + m.mesh_vertnum[j]],
                    m.mesh_face[fa : fa + m.mesh_facenum[j]],
                    color,
                )
                if m.geom_matid[i] >= 0 and name.startswith("skin"):
                    mat = m.material(m.geom_matid[i]).name
                    tex = Path("scene/tipper") / mat
                    if tex.is_file() and m.mesh_texcoordadr[j] >= 0:
                        from shutil import copy2

                        target = truck.out / "textures" / tex.name
                        target.parent.mkdir(exist_ok=True)
                        if not target.exists():
                            copy2(tex, target)
                        if mat not in self.materials:
                            self.materials[mat] = self.material(
                                f"/World/TruckMat{m.geom_matid[i]}", texture=target
                            )
                        coord = m.mesh_texcoord[
                            m.mesh_texcoordadr[j] : m.mesh_texcoordadr[j]
                            + m.mesh_texcoordnum[j]
                        ]
                        index = m.mesh_facetexcoord[fa : fa + m.mesh_facenum[j]].ravel()
                        uv = UsdGeom.PrimvarsAPI(shape).CreatePrimvar(
                            "st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying"
                        )
                        uv.Set(
                            Vt.Vec2fArray.FromNumpy(
                                np.ascontiguousarray(coord[index], dtype="f4")
                            )
                        )
                        UsdShade.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(
                            self.materials[mat]
                        )
            elif kind == mj.mjtGeom.mjGEOM_BOX:
                shape = UsdGeom.Cube.Define(stage, path)
                shape.CreateSizeAttr(2.0)
            elif kind == mj.mjtGeom.mjGEOM_CYLINDER:
                shape = UsdGeom.Cylinder.Define(stage, path)
                shape.CreateHeightAttr(float(2 * m.geom_size[i, 1]))
                shape.CreateRadiusAttr(float(m.geom_size[i, 0]))
            else:
                continue
            _pose(shape, m.geom_pos[i], m.geom_quat[i])
            if kind == mj.mjtGeom.mjGEOM_BOX:
                shape.AddScaleOp().Set(Gf.Vec3f(*map(float, m.geom_size[i])))
            if kind != mj.mjtGeom.mjGEOM_MESH:
                shape.CreateDisplayColorAttr([Gf.Vec3f(*map(float, color))])
            _class(shape.GetPrim(), self.names[int(self.labels.lookup[i])])
        self.soil = UsdGeom.Mesh.Define(stage, "/World/Dirt")
        self.soil.CreateSubdivisionSchemeAttr("none")
        self.soil.CreateDoubleSidedAttr(True)
        self.soil.CreateDisplayColorAttr([Gf.Vec3f(0.19, 0.105, 0.054)])
        self.soil.SetNormalsInterpolation("vertex")
        UsdShade.MaterialBindingAPI.Apply(self.soil.GetPrim()).Bind(
            self.material("/World/EarthMat", color=(0.16, 0.081, 0.038))
        )
        _class(self.soil.GetPrim(), self.names[6])
        self.exterior = UsdGeom.Xform.Define(stage, "/World/Follow").AddTranslateOp()
        specs = list(truck.vehicle.rig.cameras)
        for i in range(m.ncam):
            n = m.camera(i).name
            if n != "exterior" or os.environ.get("HAUL_STACK"):
                continue  # on the Rhizome stack only the machine's own cameras are rendered
            parent = "/World/Follow"
            graphics = Rotation.from_quat(np.roll(m.cam_quat[i], -1))
            optical = graphics * Rotation.from_euler("x", 180, degrees=True)
            f = 240 / np.tan(np.deg2rad(m.cam_fovy[i]) / 2)
            specs.append(
                CameraSpec(
                    n,
                    640,
                    480,
                    f,
                    f,
                    319.5,
                    239.5,
                    parent,
                    tuple(m.cam_pos[i]),
                    tuple(np.roll(optical.as_quat(), 1)),
                    ("rgb", "depth", "semantic"),
                )
            )
        self.rig = IsaacCameraAdapter(
            self,
            CameraRig(tuple(specs)),
            parents={
                link: self.mount(m.body(name).id)
                for link, name in truck.vehicle.definition["links"].items()
            },
            class_ids=ids,
        )
        self.archive = None
        if record:
            self.archive = RigArchive(
                truck.out / "sensors",
                self.rig.rig,
                5,
                classes=self.labels.classes,
                profile=self.labels.profile,
                source=self.labels.source,
            )
            self.archive.meta["renderer"] = "Isaac Sim 6.1 RTX"
            self.archive.metadata()
        self.frames = None
        self.last = -1

    def material(self, path, *, texture=None, color=None):
        mat = UsdShade.Material.Define(self.stage, path)
        sh = UsdShade.Shader.Define(self.stage, path + "/Surface")
        sh.CreateIdAttr("UsdPreviewSurface")
        sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.94)
        sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
        diffuse = sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
        if texture:
            reader = UsdShade.Shader.Define(self.stage, path + "/UV")
            reader.CreateIdAttr("UsdPrimvarReader_float2")
            reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
            tex = UsdShade.Shader.Define(self.stage, path + "/Texture")
            tex.CreateIdAttr("UsdUVTexture")
            tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(texture))
            tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
            tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
                reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
            )
            diffuse.ConnectToSource(tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
        else:
            diffuse.Set(Gf.Vec3f(*color))
        mat.CreateSurfaceOutput().ConnectToSource(
            sh.CreateOutput("surface", Sdf.ValueTypeNames.Token)
        )
        return mat

    @property
    def current_time(self):
        return core.d.time

    def mount(self, i):
        path = "/World/B" + str(i)
        if i not in self.ops:
            obj = UsdGeom.Xform.Define(self.stage, path)
            self.ops[i] = (obj.AddTranslateOp(), obj.AddOrientOp())
        return path

    def capture(self):
        if self.last == self.current_time:
            return self.frames
        d = core.d
        for i, (pos, rot) in self.ops.items():
            pos.Set(Gf.Vec3d(*d.xpos[i]))
            q = d.xquat[i]
            rot.Set(Gf.Quatf(float(q[0]), Gf.Vec3f(*map(float, q[1:]))))
        # On the Rhizome stack the cameras run continuously: while the material sleeps, the
        # excavator's and the truck's animated parts and the load's surface are brought up
        # to date every few captures only (nothing of them moves but with the truck).
        every = int(os.environ.get("HAUL_SOIL_MESH_EVERY") or 1)
        self.captures = getattr(self, "captures", -1) + 1
        light = bool(every > 1 and getattr(self.truck, "asleep", False) and self.captures % every)
        if self.equipment and not light:
            self.equipment.update()
        center = d.xpos[self.truck.body]
        self.exterior.Set(
            Gf.Vec3d(*np.r_[center[:2] - self.truck.f["load"], center[2] - 0.20])
        )
        from earth_surface import reconstruct_truck_load
        import warp as wp

        if light:
            self.frames = self.rig.capture(rt_subframes=int(os.environ.get("HAUL_RT_SUBFRAMES") or 2))
            self.last = self.current_time
            return self.frames
        bed = self.truck.bed
        v, f, n = reconstruct_truck_load(
            self.truck.earth.pos, self.truck.earth.mass, wp, d.xpos[bed],
            d.xmat[bed].reshape(3, 3), self.truck.vehicle.definition["bed_bounds_m"]
        )
        if self.truck.earth.profile:
            v, n = self.truck.earth.profile.fit_visible_surface(
                v, f, n, self.truck.earth.pos, d.xpos[bed], d.xmat[bed].reshape(3,3)
            )
        self.soil.CreatePointsAttr().Set(
            Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(v, dtype="f4"))
        )
        self.soil.CreateNormalsAttr().Set(
            Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(n, dtype="f4"))
        )
        self.soil.CreateFaceVertexIndicesAttr().Set(
            Vt.IntArray.FromNumpy(np.ascontiguousarray(f.ravel(), dtype="i4"))
        )
        self.soil.CreateFaceVertexCountsAttr().Set(
            Vt.IntArray.FromNumpy(np.full(len(f), 3, dtype="i4"))
        )
        self.frames = self.rig.capture(rt_subframes=int(os.environ.get("HAUL_RT_SUBFRAMES") or 2))
        self.last = self.current_time
        return self.frames

    def record(self):
        self.archive.write_frames(self.capture())

    def close(self):
        if self.archive is not None:
            self.archive.close()
        self.rig.close()
