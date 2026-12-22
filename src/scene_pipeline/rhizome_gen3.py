"""Build the Gen 3 from Rhizome's own description frames and shipped CAD meshes."""
import os
from pathlib import Path
import struct
import sys
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
import yaml

from .agriculture import PROFILE, encode_mesh, sha256, vector

COLORS = dict(frame="2a2b2f", solar="141a26", starlink="f2f2f0", metal="b4b9bf",
              motor="101010", tyre="161616", hub="2e3034", enclosure="e6e7e9",
              battery="dfe0e2", camera="121212")
add = ET.SubElement


def quaternion(matrix):
    return Rotation.from_matrix(matrix).as_quat(scalar_first=True).tolist()


def build():
    src = Path(os.environ.get('RHIZOME_ROOT', Path(__file__).resolve().parents[3]/'rhizome'))/'src'
    if not (src/'robot_description/robot_cad.yml').is_file():
        raise FileNotFoundError(f'Set RHIZOME_ROOT to the Rhizome checkout containing robot_description ({src})')
    sys.path.insert(0, str(src))
    try:
        from robot_description import robot_geometry as geometry
        from robot_description.resolve import resolve
        from robot_description.poses import robot_pose
    finally:
        sys.path.remove(str(src))
    cad = src/'robot_description/robot_cad.yml'
    tools = src/'base_control/tools.yml'
    resolved = resolve(yaml.safe_load(cad.read_text()), yaml.safe_load(tools.read_text()),
                       'gen-3.0', 'raptor_4x_30in_gen3')
    xml = ET.Element('mujoco', model='element_gen3')
    add(xml, 'compiler', angle='radian')
    asset = add(xml, 'asset')
    motors = add(xml, 'actuator')
    chassis = add(add(xml, 'worldbody'), 'body', name='chassis')
    add(chassis, 'freejoint', name='root')
    add(chassis, 'inertial', pos='0 0 -.18', mass='70', diaginertia='20 8 24')
    add(chassis, 'geom', name='chassis_collision', type='box', size='.45 .77 .05', group='3')
    blobs, digests = {}, {}
    profile = dict(PROFILE, robot_type='element_gen3', arms=[], suspension=[], cameras={}, wheels=[],
                   initial_joint_positions={}, initial_controls={},
                   limitations=['Nominal optics; estimated inertias, contact and motor gains', 'Rigid terrain and vegetation'],
                   provenance=dict(geometry='Rhizome gen-3.0 / raptor_4x_30in_gen3', cad_sha256=sha256(cad),
                                   meshes=digests, dynamics='Prototype estimates'))

    def visual(body, file, rotation=np.eye(3), scale=(1,1,1), pos=(0,0,0)):
        path = src/'robot_description/viz/meshes'/file
        mesh = geometry.read_mesh(path)
        raw = path.read_bytes()
        digests[file] = sha256(path)
        start = 0
        for i, material in enumerate(mesh.materials):
            count = struct.unpack_from('<I', raw, 12+16*i)[0]
            faces = mesh.triangles[start:start+count]
            start += count
            indices, inverse = np.unique(faces, return_inverse=True)
            verts = np.asarray(mesh.vertices[indices]*scale, dtype='<f4')
            key = file.replace('/', '_').replace('.bin','')+f'_{i}'
            filename = key+'.msh'
            if filename not in blobs:
                blobs[filename] = encode_mesh(verts, inverse.reshape(-1,3).astype('<i4'), path)
                add(asset,'mesh',name=key,file=filename,inertia='shell',maxhullvert='48')
            rgb = bytes.fromhex(COLORS.get(material,'85888a'))
            add(body,'geom',name=body.get('name')+'_'+key,type='mesh',mesh=key,group='2',mass='0',
                contype='0',conaffinity='0',rgba=vector([*(v/255 for v in rgb),1]),
                pos=vector(pos),quat=vector(quaternion(rotation)))

    body, right, left, *wheel_parts = geometry.robot_parts(resolved)
    visual(chassis, body.mesh)
    sides = {}
    for name, part in [('right',right),('left',left)]:
        joint = 'rocker_'+name
        side = add(chassis,'body',name=joint,pos=vector(part.t))
        sides[name] = side
        add(side,'joint',name=joint,axis='0 1 0',range='-.22 .22',stiffness='800',damping='60')
        add(side,'inertial',pos='0 0 -.3',mass='12',diaginertia='1.5 2 1')
        visual(side,part.mesh,part.R)
        profile['suspension'].append(dict(joint=joint,home_rad=0.,range_rad=[-.22,.22]))
    for name, w, part in zip(('front_left','front_right','rear_left','rear_right'),geometry.wheels(resolved).values(),wheel_parts,strict=True):
        side = name.split('_')[1]
        link = add(sides[side],'body',name=name,pos=vector([w.center[0],0,w.center[2]]))
        add(link,'joint',name=name,axis='0 1 0',damping='.1')
        add(link,'geom',name=name+'_collision',type='cylinder',size=vector([w.radius,w.width/2]),
            quat='.70710678 .70710678 0 0',mass='2',group='3')
        visual(link,part.mesh,part.R,part.scale)
        add(motors,'velocity',name=name,joint=name,kv='30',forcerange='-35 35')
        profile['wheels'].append(dict(id=name,center_m=w.center,radius_m=w.radius,half_width_m=w.width/2,drive_sign=1))
    for item in resolved.frames:
        R,t = robot_pose(item,resolved.frames)
        if item.kind in ('crop','nav'):
            name = item.capture_id if item.payload else item.name
            q = quaternion(R @ np.diag([1,-1,-1]))
            optics = dict(resolution_x=640,resolution_y=360,lens_mm=3.25,sensor_width_mm=6.4,sensor_height_mm=3.6)
            add(chassis,'camera',name=name,pos=vector(t),quat=vector(q),fovy=str(np.degrees(2*np.arctan(180/325))))
            profile['cameras'][name] = dict(position_m=t.tolist(),quaternion_wxyz=q,optics=optics,
                                          role="navigation" if item.kind=="nav" else "crop")
        if item.kind != 'arm':
            continue
        name = item.capture_id
        tube = resolved.description.arm_config(item)['tube']
        yaw, pitch = name+'_yaw', name+'_pitch'
        link = add(chassis,'body',name=yaw,pos=vector(t),quat=vector(quaternion(R)))
        add(link,'inertial',pos='0 0 0',mass='1',diaginertia='.005 .005 .005')
        visual(link,geometry.ARM_MESHES['yaw'])
        # The fixed bracket shares the joint origin but stays with the chassis.
        bracket = add(chassis,'body',name=name+'_bracket',pos=vector(t),quat=vector(quaternion(R)))
        visual(bracket,geometry.ARM_MESHES['bracket'])
        end = add(link,'body',name=pitch)
        visual(end,geometry.ARM_MESHES['pitch'])
        visual(end,geometry.ARM_MESHES['adapter'],pos=[tube['length'],0,0])
        add(end,'geom',name=name+'_tube',type='capsule',size=str(tube['radius']),
            fromto=vector([0,0,0,tube['length'],0,0]),mass='1',contype='2',conaffinity='1')
        tool_type = resolved.description.tool_type(item)
        tool = resolved.tool_catalog.entry(tool_type)
        outline = np.array([[p[k] for k in ('x','y','z')] for p in tool.tool])
        outline[:, 0] += tube['length']
        # The flathead outline is specified in its YZ plane. Give the sheet 3 mm thickness.
        if tool_type != 'flathead':
            raise ValueError(f'Unsupported Gen 3 blade mesh: {tool_type}')
        vertices = np.vstack((outline-[.0015,0,0], outline+[.0015,0,0]))
        hull = ConvexHull(vertices)
        faces = hull.simplices.copy()
        for j, (a,b,c) in enumerate(vertices[faces]):
            if np.dot(np.cross(b-a,c-a),hull.equations[j,:3]) < 0:
                faces[j] = faces[j,::-1]
        blade = name+'_blade'
        add(asset,'mesh',name=blade,vertex=vector(vertices.ravel()),face=' '.join(map(str,faces.ravel())))
        add(end,'geom',name=blade,type='mesh',mesh=blade,rgba='.64 .65 .62 1',
            mass='.08',contype='2',conaffinity='1')
        add(end,'site',name=name+'_tip',pos=vector([tube['length'],0,0]),size='.003',group='4')
        for node,joint,axis,limits in [(link,yaw,'0 0 -1',[-.65,.65]),(end,pitch,'0 1 0',[-.15,1.15])]:
            add(node,'joint',name=joint,axis=axis,range=vector(limits),damping='1',armature='.01')
            add(motors,'position',name=joint,joint=joint,kp='100',kv='5',ctrlrange=vector(limits),forcerange='-12 12')
        profile['arms'].append(dict(id=name,camera=name.replace('arm_','crop_',1),yaw_joint=yaw,pitch_joint=pitch,
            tool_site=name+'_tip',tool_type=tool_type,blade_edge_pitch_frame_m=outline[
                tool.blade.leading_edge].tolist(),position_chassis_m=t.tolist(),quaternion_chassis_wxyz=quaternion(R),
            motor_to_joint_sign=[1,1],motor_limits_rad=[[-.65,.65],[-.15,1.15]],home_motor_rad=[0,0]))
    mounts = [a['position_chassis_m'] for a in profile['arms']]
    if len(set(tuple(np.round(p,5)) for p in mounts)) != len(mounts):
        raise ValueError('Overlapping Gen 3 payload frames; check crop camera lateral offsets in robot_cad.yml')
    add(chassis,'site',name='imu',size='.002',group='4')
    sensors = add(xml,'sensor')
    for kind in ('gyro','accelerometer'):
        add(sensors,kind,name=kind,site='imu')
    profile['track_width_m'] = resolved.description.chassis['drive']['trackwidth']
    profile['root_ground_height_m'] = max(w['radius_m']-w['center_m'][2] for w in profile['wheels'])
    return mujoco.MjSpec.from_string(ET.tostring(xml,encoding='unicode'),assets=blobs), profile
