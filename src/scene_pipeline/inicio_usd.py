"""Author an Isaac-ready USD stage from the validated Inicio v1 field and robot."""
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Tf, Usd, UsdGeom, UsdLux, UsdPhysics, Vt

from sim_harness.camera_backends import add_usd_cameras
from .inicio_rig import bundle_rig, bundle_palette
from .agriculture import checked_path, terrain_data


def _vec(v):
    return Gf.Vec3f(*map(float, v))


def _pose(shape, pos, quat=None):
    shape.AddTranslateOp().Set(Gf.Vec3d(*map(float, pos)))
    if quat is not None:
        shape.AddOrientOp().Set(Gf.Quatf(float(quat[0]), _vec(quat[1:])))


def _class(prim, label):
    # Isaac 5.1's SemanticsAPI also reads layers authored with plain OpenUSD.
    prim.AddAppliedSchema("SemanticsAPI:Semantics")
    for key, value in (("semanticType", "class"), ("semanticData", label)):
        prim.CreateAttribute("semantic:Semantics:params:" + key, Sdf.ValueTypeNames.String).Set(value)


def _mesh(stage, path, vertices, faces, color):
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(vertices, dtype=np.float32)))
    triangles = np.ascontiguousarray(faces, dtype=np.int32)
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, dtype=np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(triangles.ravel()))
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(True)
    mesh.CreateDisplayColorAttr([_vec(color[:3])])
    return mesh


def _visuals(stage, parent, records, source, classes, default_class=0):
    for index, record in enumerate(records):
        with np.load(checked_path(source, record['file']), allow_pickle=False) as data:
            mesh = _mesh(stage, f"{parent}/mesh_{index}", data['vertices'], data['faces'], record['rgba'])
        _class(mesh.GetPrim(), classes[str(record.get('class_id', default_class))])


def _collider(shape, material, hidden=True):
    prim = shape.GetPrim()
    UsdPhysics.CollisionAPI.Apply(prim)
    from pxr import UsdShade
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, materialPurpose="physics")
    if hidden:
        shape.CreateVisibilityAttr("invisible")


def _body(stage, path, model, data, name):
    body = UsdGeom.Xform.Define(stage, path)
    idx = model.body(name).id
    _pose(body, data.xpos[idx], data.xquat[idx])
    UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
    mass = UsdPhysics.MassAPI.Apply(body.GetPrim())
    mass.CreateMassAttr(float(model.body_mass[idx]))
    mass.CreateCenterOfMassAttr(_vec(model.body_ipos[idx]))
    mass.CreateDiagonalInertiaAttr(_vec(model.body_inertia[idx]))
    q = model.body_iquat[idx]
    mass.CreatePrincipalAxesAttr(Gf.Quatf(float(q[0]), _vec(q[1:])))
    return body


def _articulation(stage, model, data, material, label):
    """Transfer the assembled rigid-body tree, including passive and driven hinges."""
    import mujoco as mj
    from scipy.spatial.transform import Rotation

    def quat(rotation):
        x,y,z,w = rotation.as_quat()
        return Gf.Quatf(float(w), _vec((x,y,z)))

    robot = '/World/Robot'
    UsdGeom.Xform.Define(stage, robot)
    root = model.body('element/chassis').id
    paths, parents, joints = {}, {}, {}
    collision_groups = {}
    for i in range(root, model.nbody):
        if model.body_rootid[i] != root:
            continue
        name = model.body(i).name
        short = name.removeprefix('element/')
        usd_name = Tf.MakeValidIdentifier(short)
        parent = model.body_parentid[i]
        fixed = i != root and model.body_jntnum[i] == 0
        if fixed and model.body_mass[i] > 0:
            raise ValueError(f'Fixed link with independent mass needs inertial merging: {name}')
        path = (paths[parent] if fixed else robot)+'/'+usd_name
        if path in paths.values():
            raise ValueError(f'USD link name collision: {name}')
        paths[i] = parents[name] = parents[short] = path
        if fixed:
            shape = UsdGeom.Xform.Define(stage,path)
            _pose(shape, model.body_pos[i],model.body_quat[i])
        else:
            body = _body(stage,path,model,data,name)
            if i == root:
                UsdPhysics.ArticulationRootAPI.Apply(body.GetPrim())
            else:
                j = model.body_jntadr[i]
                if model.body_jntnum[i]!=1 or model.jnt_type[j]!=mj.mjtJoint.mjJNT_HINGE:
                    raise ValueError(f'Unsupported articulation joint on {name}')
                logical = model.joint(j).name
                dof = Tf.MakeValidIdentifier(logical.removeprefix('element/'))+'_hinge'
                if dof in joints.values():
                    raise ValueError(f'USD joint name collision: {logical}')
                joints[logical] = dof
                joint = UsdPhysics.RevoluteJoint.Define(stage,robot+'/joints/'+dof)
                joint.CreateBody0Rel().SetTargets([paths[parent]])
                joint.CreateBody1Rel().SetTargets([path])
                axis = model.jnt_axis[j]
                # Construct a right-handed basis whose X is the MuJoCo hinge axis.
                y = np.cross(axis,np.eye(3)[np.argmin(abs(axis))])
                y /= np.linalg.norm(y)
                basis = Rotation.from_matrix(np.column_stack((axis,y,np.cross(axis,y))))
                rel = Rotation.from_quat(model.body_quat[i],scalar_first=True)
                anchor = model.jnt_pos[j]
                joint.CreateAxisAttr('X')
                joint.CreateLocalPos1Attr(_vec(anchor))
                joint.CreateLocalPos0Attr(_vec(model.body_pos[i]+rel.apply(anchor)))
                joint.CreateLocalRot1Attr(quat(basis))
                joint.CreateLocalRot0Attr(quat(rel*basis))
                if model.jnt_limited[j]:
                    lo,hi = np.degrees(model.jnt_range[j])
                    joint.CreateLowerLimitAttr(float(lo))
                    joint.CreateUpperLimitAttr(float(hi))
                k = model.jnt_stiffness[j]
                d = model.dof_damping[model.jnt_dofadr[j]]
                spring = k*model.qpos_spring[model.jnt_qposadr[j]]
                motor_ids = np.flatnonzero((model.actuator_trntype==mj.mjtTrn.mjTRN_JOINT)&(model.actuator_trnid[:,0]==j))
                drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(),'angular')
                if len(motor_ids):
                    a, = motor_ids
                    kp = -model.actuator_biasprm[a,1]
                    k += kp
                    d -= model.actuator_biasprm[a,2]
                    spring += kp*data.ctrl[a]
                    if model.actuator_forcelimited[a]:
                        drive.CreateMaxForceAttr(float(max(abs(model.actuator_forcerange[a]))))
                drive.CreateStiffnessAttr(float(np.radians(k)))
                drive.CreateDampingAttr(float(np.radians(d)))
                drive.CreateTargetPositionAttr(float(np.degrees(spring/k)) if k else 0.)
                drive.CreateTargetVelocityAttr(0.)
        for g in range(model.body_geomadr[i],model.body_geomadr[i]+model.body_geomnum[i]):
            geom = path+'/geom_'+str(g)
            kind = mj.mjtGeom(model.geom_type[g])
            size = model.geom_size[g]
            if kind == mj.mjtGeom.mjGEOM_MESH:
                m = model.geom_dataid[g]
                v,f = model.mesh_vertadr[m],model.mesh_faceadr[m]
                shape = _mesh(stage,geom,model.mesh_vert[v:v+model.mesh_vertnum[m]],
                              model.mesh_face[f:f+model.mesh_facenum[m]],model.geom_rgba[g])
            elif kind == mj.mjtGeom.mjGEOM_BOX:
                shape = UsdGeom.Cube.Define(stage,geom)
                shape.CreateSizeAttr(2.)
            elif kind in (mj.mjtGeom.mjGEOM_CYLINDER,mj.mjtGeom.mjGEOM_CAPSULE):
                cls = UsdGeom.Cylinder if kind==mj.mjtGeom.mjGEOM_CYLINDER else UsdGeom.Capsule
                shape = cls.Define(stage,geom)
                shape.CreateRadiusAttr(float(size[0]))
                shape.CreateHeightAttr(float(2*size[1]))
            elif kind == mj.mjtGeom.mjGEOM_SPHERE:
                shape = UsdGeom.Sphere.Define(stage,geom)
                shape.CreateRadiusAttr(float(size[0]))
            else:
                raise ValueError(f'Unsupported robot geometry {kind} in {name}')
            _pose(shape,model.geom_pos[g],model.geom_quat[g])
            if kind == mj.mjtGeom.mjGEOM_BOX:
                shape.AddScaleOp().Set(_vec(size))
            shape.CreateDisplayColorAttr([_vec(model.geom_rgba[g,:3])])
            _class(shape.GetPrim(),label)
            if model.geom_contype[g] or model.geom_conaffinity[g]:
                if kind == mj.mjtGeom.mjGEOM_MESH:
                    UsdPhysics.MeshCollisionAPI.Apply(shape.GetPrim()).CreateApproximationAttr('convexHull')
                _collider(shape,material,hidden=model.geom_group[g]==3)
                bits = (int(model.geom_contype[g]), int(model.geom_conaffinity[g]))
                if bits not in collision_groups:
                    group = UsdPhysics.CollisionGroup.Define(stage,f'{robot}/filters/mask_{bits[0]}_{bits[1]}')
                    collision_groups[bits] = group
                collection = collision_groups[bits].GetCollidersCollectionAPI()
                collection.CreateIncludesRel().AddTarget(shape.GetPath())
    for (kind_a,mask_a), a in collision_groups.items():
        for (kind_b,mask_b), b in collision_groups.items():
            if not (kind_a & mask_b or kind_b & mask_a):
                a.CreateFilteredGroupsRel().AddTarget(b.GetPath())
    return paths[root], parents, joints


def author_environment(output, source, bundle, timestep, friction):
    """Build the metric stage shared by static reconstructions and vehicle scenes."""
    from pxr import UsdShade
    path = Path(output)
    stage = Usd.Stage.CreateNew(str(path / 'scene.usdc'))
    world = UsdGeom.Xform.Define(stage, '/World')
    stage.SetDefaultPrim(world.GetPrim())
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    scene = UsdPhysics.Scene.Define(stage, '/World/Physics')
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    scene.CreateGravityMagnitudeAttr(9.81)
    scene.GetPrim().CreateAttribute('physxScene:timeStepsPerSecond', Sdf.ValueTypeNames.UInt).Set(round(1/timestep))
    material = UsdShade.Material.Define(stage, '/World/Surface')
    contact = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    contact.CreateStaticFrictionAttr(friction)
    contact.CreateDynamicFrictionAttr(friction)
    contact.CreateRestitutionAttr(0.)
    UsdLux.DomeLight.Define(stage, '/World/Light').CreateIntensityAttr(800.)
    z, bounds = terrain_data(bundle, source)
    ny, nx = z.shape
    x, y = np.meshgrid(np.linspace(*bounds[:,0], nx), np.linspace(*bounds[:,1], ny))
    indices = np.arange(z.size).reshape(z.shape)[:-1,:-1].ravel()
    faces = np.vstack([np.stack((indices, indices+1, indices+nx+1), axis=1),
                       np.stack((indices, indices+nx+1, indices+nx), axis=1)])
    ground = _mesh(stage, '/World/Terrain', np.stack([x,y,z],axis=-1).reshape(-1,3), faces, [.28,.19,.11])
    classes = bundle['class_names']
    _class(ground.GetPrim(), classes['0'])
    _collider(ground, material, hidden=False)
    for index, item in enumerate(bundle['instances']):
        parent = f"/World/Field/i{index}_{Tf.MakeValidIdentifier(item['id'])}"
        inst = UsdGeom.Xform.Define(stage, parent)
        inst.GetPrim().SetCustomDataByKey('inicioId', item['id'])
        _visuals(stage, parent, item['meshes'], source, classes)
        if item.get('rock') and item['meshes']:
            lo = np.min([m['bounds_m'][0] for m in item['meshes']], axis=0)
            hi = np.max([m['bounds_m'][1] for m in item['meshes']], axis=0)
            if max(hi-lo) >= .04:
                proxy = UsdGeom.Sphere.Define(stage, parent+'/collision')
                proxy.CreateRadiusAttr(1.)
                _pose(proxy, (hi+lo)/2)
                proxy.AddScaleOp().Set(_vec(np.maximum(.001,(hi-lo)/2)))
                _collider(proxy, material)
    return stage, material


def export_field(output, source, bundle, model, data, profile, rig=None):
    """Use the same validated spawn, inertias, wheel axes and geometry as MuJoCo."""
    path = Path(output)
    stage, material = author_environment(path, source, bundle, model.opt.timestep, profile['friction'][0])
    classes = bundle['class_names']
    chassis, parents, joints = _articulation(stage, model, data, material, classes['4'])
    rig = bundle_rig(profile['cameras']) if rig is None else rig
    add_usd_cameras(stage, rig, parents)
    stage.GetRootLayer().Save()
    runtime = dict(schema_version=1,engine='isaac',embodiment=profile['embodiment'],stage='scene.usdc',articulation=chassis, timestep_s=float(model.opt.timestep),
                   parents=parents,joints=joints,joint_paths={k:'/World/Robot/joints/'+v for k,v in joints.items()},
                   class_ids={v:int(k) for k,v in classes.items()},
                   rig=asdict(rig),profile='agriculture',palette=bundle_palette(bundle))
    (path/'isaac.json').write_text(json.dumps(runtime, indent=2)+'\n')
    return runtime


def validate_field(root):
    config = json.loads((root/'isaac.json').read_text())
    stage = Usd.Stage.Open(str(root/config['stage']))
    if not stage:
        raise ValueError('USD stage could not be opened')
    cameras = {prim.GetCustomDataByKey('alaminCameraName') for prim in stage.Traverse()
               if prim.IsA(UsdGeom.Camera)}
    rig = {camera['name'] for camera in config['rig']['cameras']}
    valid = (UsdGeom.GetStageUpAxis(stage) == 'Z' and np.isclose(UsdGeom.GetStageMetersPerUnit(stage),1)
             and bool(UsdPhysics.ArticulationRootAPI.Get(stage,config['articulation']))
             and cameras == rig and all(UsdPhysics.RevoluteJoint.Get(stage,path)
                                        for path in config.get('joint_paths',{}).values()))
    return dict(passed=bool(valid), cameras=len(cameras), articulation=config['articulation'])
