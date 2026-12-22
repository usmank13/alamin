"""Author the CET200 visual layer from glTF part instances and URDF joint frames."""
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt
from scipy.spatial.transform import Rotation
import trimesh


def pose(xform, origin):
    if origin is None:
        return
    xyz = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
    rpy = np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
    xform.AddTranslateOp().Set(Gf.Vec3d(*xyz))
    x, y, z, w = Rotation.from_euler("xyz", rpy).as_quat()
    xform.AddOrientOp().Set(Gf.Quatf(w, x, y, z))


def author_part(stage, path, glb):
    scene = trimesh.load_scene(glb, process=False)
    root = UsdGeom.Xform.Define(stage, path)
    y_up_to_z_up = trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0])
    materials = {}
    for index, node in enumerate(sorted(scene.graph.nodes_geometry)):
        transform, name = scene.graph[node]
        part = scene.geometry[name].copy()
        part.apply_transform(y_up_to_z_up @ transform)
        mesh = UsdGeom.Mesh.Define(stage, f"{path}/Mesh_{index}")
        mesh.GetPrim().SetDisplayName(node)
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(part.vertices.astype("f4")))
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(part.faces),3,"i4")))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(part.faces.ravel().astype("i4")))
        mesh.CreateSubdivisionSchemeAttr("none")
        mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(part.vertex_normals.astype("f4")))
        mesh.SetNormalsInterpolation("vertex")
        source = part.visual.material
        key = source.name or "default"
        if key not in materials:
            material = UsdShade.Material.Define(stage,f"{path}/Materials/M{len(materials)}")
            shader = UsdShade.Shader.Define(stage,material.GetPath().AppendChild("Surface"))
            shader.CreateIdAttr("UsdPreviewSurface")
            rgba = np.asarray(source.baseColorFactor) / 255 if source.baseColorFactor is not None else [1,1,1,1]
            shader.CreateInput("diffuseColor",Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgba[:3]))
            shader.CreateInput("opacity",Sdf.ValueTypeNames.Float).Set(float(rgba[3]))
            material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),"surface")
            materials[key] = material
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(materials[key])
    return root


def build(source, output):
    stage = Usd.Stage.CreateNew(str(output))
    UsdGeom.SetStageUpAxis(stage,"Z")
    UsdGeom.SetStageMetersPerUnit(stage,1)
    root = UsdGeom.Xform.Define(stage,"/cet200")
    stage.SetDefaultPrim(root.GetPrim())
    stage.CreateClassPrim("/Library")
    urdf = ET.parse(source/"cet200_description/urdf/cet200.urdf")
    paths={"TF_Origin":"/cet200/Geometry/TF_Origin"}
    UsdGeom.Xform.Define(stage,paths["TF_Origin"])
    for joint in urdf.findall("joint"):
        name=joint.find("child").get("link")
        paths[name]=paths[joint.find("parent").get("link")]+"/"+name
        pose(UsdGeom.Xform.Define(stage,paths[name]),joint.find("origin"))
    parts={}
    for link in urdf.findall("link"):
        for visual in link.findall("visual"):
            name=Path(visual.find("geometry/mesh").get("filename")).stem
            if name not in parts:
                parts[name]="/Library/"+name
                author_part(stage,parts[name],source/f"exchange_formats/parts/{name}.glb")
            assembly=UsdGeom.Xform.Define(stage,paths[link.get("name")]+"/"+name)
            assembly.GetPrim().GetReferences().AddInternalReference(parts[name])
            pose(assembly,visual.find("origin"))
    stage.GetRootLayer().Save()


if __name__=="__main__":
    assets=Path(__file__).resolve().parents[2]/"runs/equipment-candidates"
    build(assets/"cet200",assets/"cet200-usd/cet200-visual.usdc")
