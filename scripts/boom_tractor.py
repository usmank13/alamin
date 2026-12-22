"""Build a mobile 9RX visual surrogate with eight native RAPTOR payloads on a rear toolbar."""
import argparse
import copy
from io import BytesIO
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
import sys
import tempfile
from xml.etree import ElementTree as ET

os.environ.setdefault('MUJOCO_GL','egl')
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

from john_deere_asset import prepare, METADATA, CREDIT
from offroad_weed_rover import make as build_raptor
from scene_pipeline.agriculture import vector

HEIGHT=1.
MOUNT_X=-4.6
LATERAL=[(3.5-i)*.762 for i in range(8)]
rgba=lambda c:vector([*c,1.])

def msh(verts,tri,uv=None):
    f=np.asarray(tri,dtype='<i4').reshape(-1,3)
    uv=np.zeros((0,2),dtype='<f4') if uv is None else np.asarray(uv,dtype='<f4')
    return struct.pack('<4i',len(verts),0,len(uv),len(f))+np.asarray(verts,'<f4').tobytes()+uv.tobytes()+f.tobytes()


def tractor_skin(glb,asset,chassis,files,track_gauge_m=None):
    raw=glb.read_bytes();n=struct.unpack_from('<I',raw,12)[0]
    doc=json.loads(raw[20:20+n]);binary=memoryview(raw)[28+n:]
    def view(i):
        v=doc['bufferViews'][i];off=v.get('byteOffset',0)
        return binary[off:off+v['byteLength']]
    def acc(i):
        a=doc['accessors'][i];v=doc['bufferViews'][a['bufferView']]
        dt=np.dtype({5121:'u1',5123:'<u2',5125:'<u4',5126:'<f4'}[a['componentType']])
        ndim=dict(SCALAR=1,VEC2=2,VEC3=3,VEC4=4)[a['type']]
        return np.ndarray((a['count'],ndim),dt,buffer=view(a['bufferView']),offset=a.get('byteOffset',0),
                          strides=(v.get('byteStride',ndim*dt.itemsize),dt.itemsize))
    prims=[]
    def visit(i,T,path):
        node=doc['nodes'][i];path=path+'/'+node.get('name','')
        if 'matrix' in node:R=np.array(node['matrix']).reshape(4,4).T
        else:
            R=np.eye(4);R[:3,:3]=Rotation.from_quat(node.get('rotation',[0,0,0,1])).as_matrix()@np.diag(node.get('scale',[1,1,1]));R[:3,3]=node.get('translation',[0,0,0])
        T=T@R
        if 'mesh' in node:
            for p in doc['meshes'][node['mesh']]['primitives']:
                v=acc(p['attributes']['POSITION'])@T[:3,:3].T+T[:3,3]
                prims.append((path,p,v))
        for child in node.get('children',[]):visit(child,T,path)
    for i in doc['scenes'][0]['nodes']:visit(i,np.eye(4),'')
    # Recover forward from the named front and rear assemblies in the source asset.
    def centroid(token):
        vv=np.concatenate([v for path,_,v in prims if '/'+token+'/' in path]);return (vv.max(0)+vv.min(0))/2
    direction=centroid('FrontWheels')-centroid('BackWheels');direction[1]=0;direction/=np.linalg.norm(direction)
    up=np.array([0,1.,0]);world=np.stack([direction,np.cross(up,direction),up],axis=1)
    V=np.concatenate([v@world for _,_,v in prims]);lo=V.min(0);hi=V.max(0);scale=8./(hi[0]-lo[0])
    center=np.r_[((hi+lo)/2)[:2],lo[2]]
    for i,material in enumerate(doc['materials']):
        p=material.get('pbrMetallicRoughness',{})
        kw=dict(name=f'jd_mat{i}',specular='.17',shininess='.14')
        if 'baseColorTexture' in p:
            tex=doc['textures'][p['baseColorTexture']['index']]['source']
            im=Image.open(BytesIO(view(doc['images'][tex]['bufferView']))).convert('RGB');im.thumbnail((1024,1024))
            buf=BytesIO();im.save(buf,format='PNG');name=f'jd_tex{i}'
            files[name+'.png']=buf.getvalue()
            ET.SubElement(asset,'texture',name=name,type='2d',file=name+'.png');kw['texture']=name
        base=p.get('baseColorFactor',[1.,1.,1.,1.]).copy()
        if 'Glass' in material.get('name',''):base=[.60,.74,.78,.33]
        kw['rgba']=vector(base);ET.SubElement(asset,'material',**kw)
    source_gauge=min(float((hi[1]-lo[1])*scale)-.70,3.10)
    gauge=source_gauge if track_gauge_m is None else float(track_gauge_m)
    if not math.isfinite(gauge) or gauge<=.70:raise ValueError('Track gauge must exceed one track width')
    offset=(gauge-source_gauge)/2
    adjusted=[]
    for i,(path,p,v) in enumerate(prims):
        name=f'jd_piece{i}';uv=acc(p['attributes']['TEXCOORD_0']).copy();uv[:,1]=1-uv[:,1]
        vv=(v@world-center)*scale-[0,0,HEIGHT]
        # Both track modules are modelled in these named GLB node groups. Move
        # each side rigidly; connect through-axle pieces across the centre.
        if '/FrontWheels/' in path or '/BackWheels/' in path:
            vv[:,1]+=offset*np.clip(vv[:,1]/.4,-1,1)
        adjusted.append([vv.min(0),vv.max(0)])
        files[name+'.msh']=msh(vv,acc(p['indices']),uv)
        ET.SubElement(asset,'mesh',name=name,file=name+'.msh',inertia='shell',maxhullvert='32')
        ET.SubElement(chassis,'geom',name=name,type='mesh',mesh=name,material=f'jd_mat{p["material"]}',group='2',mass='0',contype='0',conaffinity='0')
    landmarks={k:((centroid(k)@world-center)*scale).tolist() for k in ('Drawbar','Engine','Hoot','RearDifferential','FrontDifferential')}
    dims=np.max(np.array(adjusted)[:,1],axis=0)-np.min(np.array(adjusted)[:,0],axis=0)
    return dims.tolist(),landmarks


def payload_meshes(root,asset,files):
    for part in ['arm_bracket','arm_yaw_link','arm_pitch_hub','tool_adapter']:
        path=root/'src/robot_description/viz/meshes/raptor'/(part+'.bin');raw=path.read_bytes()
        nv,nt,ng=struct.unpack_from('<III',raw);off=12+ng*16
        vert=np.frombuffer(raw,'<f4',nv*3,off).reshape(-1,3);tri=np.frombuffer(raw,'<u2',nt*3,off+nv*12).reshape(-1,3)
        files[part+'.msh']=msh(vert,tri);ET.SubElement(asset,'mesh',name=part,file=part+'.msh',inertia='shell')

def directional_contacts(body,name,outer_radius):
    """Physical lateral-shear surrogate. The driven axle retains its scalar encoder.

    Perimeter capsules grip along the tractor travel axis and passively spin
    about circumferential tangent axes to yield laterally in a skid-steer turn.
    The nominal belt envelope remains available for geometric crop exposure.
    """
    roller_radius=.063
    count=24
    for i in range(count):
        a=2*math.pi*i/count
        normal=np.array([math.sin(a),0.,math.cos(a)])
        tangent=np.array([math.cos(a),0.,-math.sin(a)])
        patch=ET.SubElement(body,'body',name=f'{name}_contact_{i}',pos=vector((outer_radius-roller_radius)*normal))
        ET.SubElement(patch,'joint',name=f'{name}_lateral_{i}',type='hinge',axis=vector(tangent),
                      damping='4.7',frictionloss='9')
        half=.015*tangent
        ET.SubElement(patch,'geom',name=f'{name}_patch_{i}',type='capsule',size=str(roller_radius),
                      fromto=vector([*-half,*half]),mass='.4',contype='0',conaffinity='1',
                      group='3',friction='.85 .004 .0001',rgba='0 0 0 0')


def build(root,out,track_gauge_m=None):
    out.mkdir(parents=True,exist_ok=False)
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'raptor';build_raptor(path,root)
        template=mj.MjSpec.from_zip(str(path/'robot.mjz'))
        xml=ET.fromstring(template.to_xml())
        prof=json.loads((path/'robot_profile.json').read_text())
    xml.set('model','rear_toolbar_9rx_raptor')
    ch=xml.find('./worldbody/body');act=xml.find('actuator')
    asset=ET.Element('asset');xml.insert(1,asset);files={}
    for g in list(ch.findall('geom')):ch.remove(g)
    ch.find('inertial').attrib.update(pos='0 0 .65',mass='18500',diaginertia='29000 87000 92000')
    ET.SubElement(ch,'geom',name='tractor_hull',type='box',size='3.25 1.05 .57',pos='0 0 .48',group='3',rgba='0 0 0 0')
    dims,landmarks=tractor_skin(prepare(),asset,ch,files,track_gauge_m)
    payload_meshes(root,asset,files)
    track=min(dims[1]-.70,3.10) if track_gauge_m is None else track_gauge_m
    for w in prof['wheels']:
        n=w['id'];body=ch.find(f'body[@name="{n}"]');sign=1 if 'left' in n else -1
        w.update(center_m=[2.07 if 'front' in n else -2.07,sign*track/2,-.36],radius_m=.64,half_width_m=.35,drive_sign=1)
        body.set('pos',vector(w['center_m']));body.find('geom').attrib.update(size='.64 .35',group='3',rgba='0 0 0 0',mass='160',friction='.90 .005 .0001')
        body.find('geom').attrib.update(contype='0',conaffinity='0',mass='150.4')
        directional_contacts(body,n,w['radius_m'])
        motor=act.find(f'*[@name="{n}"]');motor.attrib.update(gainprm='12000',biasprm='0 0 -12000',forcerange='-8000 8000')
    prof.update(track_width_m=track,root_ground_height_m=HEIGHT,chassis_mass_kg=18500.,wheel_mass_kg=160.,
                max_wheel_torque_nm=8000.,velocity_gain=12000.,max_forward_mps=.30,
                footprint_xy_m=[[-5.26,-max(3.05,dims[1]/2)],[4.,max(3.05,dims[1]/2)]])
    def member(n,a,b,r):
        ET.SubElement(ch,'geom',name=n,type='capsule',size=str(r),fromto=vector([*a,*b]),
                      rgba='.84 .53 .09 1',group='1')
    member('toolbar',[-4.6,-3.035,-.29],[-4.6,3.035,-.29],.050)
    for sign in [-1,1]:
        member(f'hitch_lower_{sign}',[-3.38,sign*.46,-.21],[-4.6,sign*1.02,-.29],.046)
        member(f'hitch_diagonal_{sign}',[-3.56,sign*.18,.14],[-4.6,sign*1.02,-.29],.036)
        member(f'brace_{sign}',[-4.06,sign*.74,-.25],[-4.6,sign*2.63,-.29],.032)
    old_arms=prof['arms'];old_cams=prof['cameras'];prof['arms']=[];prof['cameras']={}
    sourcebody=copy.deepcopy(ch.find('body[@name="arm_2_yaw"]'))
    sourcecam=copy.deepcopy(ch.find('camera[@name="gen3_2"]'))
    motors=[copy.deepcopy(act.find(f'*[@name="arm_2_{q}"]')) for q in ('yaw','pitch')]
    for e in list(ch):
        if e.tag=='camera' or e.get('name','').startswith('arm_'):ch.remove(e)
    for e in list(act):
        if e.get('name','').startswith('arm_'):act.remove(e)
    prof['initial_controls']={};prof['initial_joint_positions']={}
    def visual(parent,part,n,**kwargs):
        ET.SubElement(parent,'geom',name=n,mesh=part,type='mesh',rgba='.39 .43 .44 1',group='2',
                      contype='0',conaffinity='0',mass='0',**kwargs)
    for i,y in enumerate(LATERAL,1):
        name=f'arm_{i}';cam=f'gen3_{i}';px=[MOUNT_X,y,.42-HEIGHT];cx=[MOUNT_X+.16532,y,.50999-HEIGHT]
        arm=copy.deepcopy(old_arms[1]);arm.update(id=name,camera=cam,yaw_joint=name+'_yaw',pitch_joint=name+'_pitch',
                tool_site=name+'_pitch_tip',position_chassis_m=px,motor_to_joint_sign=[-1,1],motor_limits_rad=[[-.57,.57],[-.1,1.5]])
        prof['arms'].append(arm)
        camera=copy.deepcopy(sourcecam);camera.attrib.update(name=cam,pos=vector(cx));ch.append(camera)
        prof['cameras'][cam]=dict(old_cams['gen3_2'],position_m=cx)
        member(f'drop_{i}',[MOUNT_X+.045,y,-.29],[MOUNT_X+.045,y,-.57],.022)
        member(f'camera_stay_{i}',[MOUNT_X+.045,y,-.45],[cx[0],y,-.45],.012)
        ET.SubElement(ch,'geom',name=cam+'_housing',type='box',pos=vector([cx[0],y,cx[2]+.021]),size='.022 .041 .013',rgba='.18 .2 .2 1')
        yawbody=copy.deepcopy(sourcebody);ch.append(yawbody)
        for e in yawbody.iter():
            if 'name' in e.attrib:e.set('name',e.get('name').replace('arm_2',name))
        yawbody.set('pos',vector(px));yawbody.find('joint').set('range','-.57 .57')
        yawbody.find('geom').set('group','3')
        pitchbody=yawbody.find('body')
        pitchbody.find(f'geom[@name="{name}_pitch_tool_collision"]').set('conaffinity','9')
        visual(ch,'arm_bracket',name+'_cad_bracket',pos=vector(px),quat='0 0 0 1')
        visual(yawbody,'arm_yaw_link',name+'_cad_yaw')
        visual(pitchbody,'arm_pitch_hub',name+'_cad_pitch')
        visual(pitchbody,'tool_adapter',name+'_cad_adapter',pos='.569629 0 0')
        for motor,axis in zip(motors,('yaw','pitch')):
            e=copy.deepcopy(motor);j=name+'_'+axis
            e.attrib.update(name=j,joint=j);act.append(e)
            if axis=='yaw':e.set('ctrlrange','-.57 .57')
            prof['initial_controls'][j]=prof['initial_joint_positions'][j]=0. if axis=='yaw' else .25
    prof['robot_type']='9RX_8_RAPTOR'
    prof['provenance']=dict(nominal_length_width_height_m=dims,source_landmarks_xyz_m=landmarks)
    spec=mj.MjSpec.from_string(ET.tostring(xml,encoding='unicode'),assets=files)
    spec.compile();spec.to_zip(str(out/'robot.mjz'))
    finalize_profile(out,root,prof)
    print(json.dumps(dict(path=str(out),dimensions=dims,track_m=track)),flush=True)
    return prof


def finalize_profile(out,root,p):
    """Populate native physics fields from the actual archive and check its sensors."""
    m=mj.MjSpec.from_zip(str(out/'robot.mjz')).compile()
    geom=m.geom('front_left_patch_0').id if any(m.geom(i).name=='front_left_patch_0' for i in range(m.ngeom)) else m.geom('front_left_collision').id
    p.update(chassis_mass_kg=float(m.body('chassis').mass[0]),
             chassis_diaginertia_kg_m2=m.body('chassis').inertia.tolist(),
             chassis_inertial_position_m=m.body('chassis').ipos.tolist(),
             wheel_mass_kg=float(m.body_subtreemass[m.body('front_left').id]),friction=m.geom_friction[geom].tolist(),
             velocity_gain=float(m.actuator('front_left').gainprm[0]),
             max_wheel_torque_nm=float(m.actuator('front_left').forcerange[1]),
             footprint_xy_m=[[-5.26,-3.085],[4.,3.085]])
    for a in p['arms']:
        cam=m.camera(a['camera']);yaw=m.body(a['yaw_joint']);cal=p['cameras'][a['camera']]
        cal.update(position_m=cam.pos.tolist(),quaternion_wxyz=cam.quat.tolist(),
            calibration='Proposed rear-toolbar mount. Alamin D405 optics, nominal downward RAPTOR orientation.')
        np.testing.assert_allclose(yaw.pos,a['position_chassis_m'],atol=1e-6)
        for i,axis in enumerate(('yaw_joint','pitch_joint')):
            np.testing.assert_allclose(m.joint(a[axis]).range,a['motor_limits_rad'][i],atol=1e-6)
    cad=root/'src/robot_description/viz/meshes/raptor'
    meshes={n:hashlib.sha256((cad/n).read_bytes()).hexdigest() for n in
        ('arm_bracket.bin','arm_yaw_link.bin','arm_pitch_hub.bin','tool_adapter.bin')}
    changes=('Rescaled to 8 m long, oriented front +X and converted geometry and material RGB textures '
             'to MuJoCo. Added four dynamic roller contact surrogates, rigid rear toolbar and eight RAPTOR payloads.')
    dims=p['provenance']['nominal_length_width_height_m']
    landmarks=p['provenance'].get('source_landmarks_xyz_m')
    if landmarks is None:
        _,landmarks=tractor_skin(prepare(),ET.Element('asset'),ET.Element('body'),{})
    p['provenance']=dict(geometry='John Deere 9RX visual asset on four motorized roller contact proxies; fixed rear toolbar with eight RAPTOR mechanisms.',
        tractor={**METADATA,'changes':changes},track_gauge_m=p['track_width_m'],track_belt_width_m=.70,nominal_length_width_height_m=dims,source_landmarks_xyz_m=landmarks,
        payload='Rhizome RAPTOR bracket, yaw link, pitch hub and tool adapter meshes; 0.569629 m tube, hammerhead proxy and Alamin Gen3 actuator/optical model.',
        payload_source_files_sha256=meshes,camera_lateral_centres_m=LATERAL,working_swath_m=6.096,
        beam_overall_width_m=6.17,boom_center_x_m=MOUNT_X,ground_pivot_height_m=.42,
        purpose='Low-speed multi-arm agricultural simulation with steerable differential drive',
        drive='Four driven axles with 24 unpowered tangential contact rollers each. The physical rings provide anisotropic shear using terrain contact. Displayed track belts are rigid with the tractor body.',
        side_shear_model=dict(patches_per_axle=24,patch_radius_m=.063,patch_capsule_length_m=.030,
                              lateral_hinge_damping_Nms=4.7,lateral_hinge_frictionloss_Nm=9.,longitudinal_sliding_friction=.85),
        arm_actuator='Position servo on each yaw/pitch joint, kp=100, kv=5, force limit ±12 N m.')
    p['limitations']=['Uncalibrated simulated mass, inertia, tire/soil traction and camera intrinsics.',
      'Rigid hitch and frame; track belt dynamics, articulated steering, hydraulic lift and structural loads are outside the model.',
      'Hammerhead follows the Alamin native worker test fixture. RAPTOR deployment CAD specifies a flathead.',
      '0.57 rad yaw limit on each side reserves clearance between adjacent moving tools.']
    temp=out/'robot_profile.json.tmp';temp.write_text(json.dumps(p,indent=2)+'\n');temp.replace(out/'robot_profile.json')
    (out/'tractor_LICENSE.txt').write_text(CREDIT.split('Changes:')[0]+'Changes: '+changes+'\n')
    return p


def verify(out):
    from scene_pipeline.agriculture_drive import wheel_targets
    s=mj.MjSpec.from_zip(str(out/'robot.mjz'));p=json.loads((out/'robot_profile.json').read_text())
    s.worldbody.add_geom(name='ground',type=mj.mjtGeom.mjGEOM_PLANE,size=[40,40,.05],rgba=[.32,.24,.14,1])
    s.worldbody.add_light(pos=[2,-2,8],dir=[-.3,.2,-1],type=mj.mjtLightType.mjLIGHT_DIRECTIONAL)
    s.worldbody.add_light(pos=[-4,1,6],dir=[.3,-.1,-1],type=mj.mjtLightType.mjLIGHT_DIRECTIONAL,diffuse=[.5,.5,.5])
    s.visual.global_.offwidth=1280;s.visual.global_.offheight=720
    m=s.compile();d=mj.MjData(m)
    d.qpos[2]=HEIGHT+.004
    for j,x in p['initial_controls'].items():d.ctrl[m.actuator(j).id]=x;d.joint(j).qpos[0]=x
    mj.mj_forward(m,d);mj.mj_step(m,d,nstep=350)
    body=m.body('chassis').id;start=d.xpos[body].copy()
    drives=[m.actuator(w['id']).id for w in p['wheels']]
    d.ctrl[drives]=wheel_targets(p,.20,0)[0];mj.mj_step(m,d,nstep=1500);end=d.xpos[body].copy()
    d.ctrl[drives]=0;mj.mj_step(m,d,nstep=200)
    arms=p['arms']; sites=[m.site(a['tool_site']).id for a in arms]
    before=d.site_xpos[sites].copy()
    for i,a in enumerate(arms):
        d.ctrl[m.actuator(a['yaw_joint']).id]=.24 if i%2==0 else -.24
        d.ctrl[m.actuator(a['pitch_joint']).id]=.63
    mj.mj_step(m,d,nstep=450)
    after=d.site_xpos[sites].copy();contacts=[(m.geom(c.geom1).name,m.geom(c.geom2).name) for c in d.contact if 'ground' not in (m.geom(c.geom1).name,m.geom(c.geom2).name)]
    report=dict(joints=m.njnt,actuators=m.nu,payloads=len(arms),travel_m=(end-start).tolist(),arm_displacement_m=np.linalg.norm(after-before,axis=1).tolist(),
                blade_ground_heights_m=after[:,2].tolist(),unintended_contacts_at_test_pose=contacts,warnings=d.warning.number.tolist())
    (out/'validation.json').write_text(json.dumps(report,indent=2)+'\n')
    assert end[0]-start[0]>.43 and not contacts and min(report['arm_displacement_m'])>.14 and not any(report['warnings']),report
    opt=mj.MjvOption();opt.geomgroup[3:]=0
    with mj.Renderer(m,720,1280) as r:
        for n,look,dist,az,el in [('overview',[-.7,0,1.25],13.6,36,-23),('toolbar',[-4.45,0,.54],7.7,16,-17),('arm_detail',[-4.48,-.22,.38],1.85,25,-19)]:
            c=mj.MjvCamera();c.lookat[:]=look+end-start;c.distance=dist;c.azimuth=az;c.elevation=el
            r.update_scene(d,c,scene_option=opt);Image.fromarray(r.render()).save(out/(n+'.jpg'),quality=94)
        # Label source-defined geometry in a side elevation, projected by the
        # same camera used to render the view. Model root is one metre above ground.
        c=mj.MjvCamera();c.lookat[:]=d.xpos[body]+[-.65,0,.70];c.distance=13.2;c.azimuth=90;c.elevation=-4.
        r.update_scene(d,c,scene_option=opt);im=Image.fromarray(r.render())
        camera=r.scene.camera[0];u=camera.up;f=camera.forward;right=np.cross(f,u)
        focal=im.height/(2*math.tan(math.radians(m.vis.global_.fovy)/2))
        draw=ImageDraw.Draw(im)
        try:font=ImageFont.truetype('DejaVuSans.ttf',20)
        except OSError:font=ImageFont.load_default()
        marks=p['provenance']['source_landmarks_xyz_m']
        for label,xyz in [('Toolbar',[-4.6,0,.71]),('Drawbar',marks['Drawbar']),('Engine',marks['Engine'])]:
            w=d.xpos[body]+d.xmat[body].reshape(3,3)@(np.array(xyz)-[0,0,HEIGHT])
            q=w-camera.pos;px=im.width/2+focal*(q@right)/(q@f);py=im.height/2-focal*(q@u)/(q@f)
            y0=im.height-65;draw.line((px,py,px,y0),fill='#ffd565',width=2)
            draw.ellipse((px-4,py-4,px+4,py+4),fill='#ffd565')
            draw.text((px,y0+3),label,font=font,anchor='mt',fill='white',stroke_width=2,stroke_fill='#17201a')
        im.save(out/'orientation.jpg',quality=94)
    print(json.dumps(report))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('out',type=Path);parser.add_argument('--rhizome',type=Path,required=True)
    parser.add_argument('--verify-only',action='store_true');parser.add_argument('--refresh-profile',action='store_true')
    parser.add_argument('--track-gauge-m',type=float,help='Distance between belt centrelines; stock visual asset defaults to 2.446 m')
    args=parser.parse_args()
    if args.refresh_profile:finalize_profile(args.out,args.rhizome,json.loads((args.out/'robot_profile.json').read_text()))
    elif not args.verify_only:build(args.rhizome,args.out,args.track_gauge_m)
    verify(args.out)
