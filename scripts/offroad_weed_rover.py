"""Build the optional four-payload rover and exercise native Rhizome weeding on one pass.

From the Alamin checkout with its scene and MuJoCo dependencies:
  python scripts/offroad_weed_rover.py build --output /tmp/weed-rover --rhizome ../rhizome
  python scripts/offroad_suite.py build A2 /tmp/A2-weed --seed 1 --robot-scene /tmp/weed-rover
  python scripts/offroad_weed_rover.py pilot --scene /tmp/A2-weed --robot /tmp/weed-rover \
      --rhizome ../rhizome --host ../verified-offroad/host --worker-python ../model-env/bin/python \
      --output /tmp/A2-payload-pilot --seconds 43

The controller drives one lane with four physical joint pairs. Each payload worker runs
its own native planner. Like run_legacy_agent_nav --weed, visibility comes from the payload
camera segmentation, coordinates of visible plants from the simulation, and success
from a tool centre within 40 mm horizontally and below root height + 40 mm.
"""
import argparse
import json
import math
import os
from pathlib import Path
import sys

os.environ.setdefault('MUJOCO_GL','egl')
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation
import yaml

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from offroad_suite import portability_robot
from scene_pipeline.agriculture import compose_robot
from scene_pipeline.agriculture_drive import label_tables, shadow_row_profile, wheel_targets
from scene_pipeline.gen3 import camera_layout
from scene_pipeline.rhizome import RhizomeMultiController,bind_physical_arms,visible_detections,visible_row_geometry


def make(out,root):
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    portability_robot(out)
    s=mj.MjSpec.from_zip(str(out/'robot.mjz'))
    profile=json.loads((out/'robot_profile.json').read_text())
    cad=yaml.safe_load((root/'src/robot_description/robot_cad.yml').read_text())
    config=cad['payload_configurations']['raptor_4x_30in_gen3']['payloads']
    # The current RhizomeController selects its blade and tube from this fixture.
    hardware=yaml.safe_load((root/'test/data/physics/arm_1.yml').read_text())
    tool=hardware['tool']['type'];length=hardware['tube']['length']
    catalog=yaml.safe_load((root/'src/base_control/tools.yml').read_text())
    tip=catalog['blade']['tip'][tool]
    blade=[length+tip['x'],tip['y'],tip['z']]
    ch=s.body('chassis')
    angles={};profile['initial_joint_positions']=angles;profile['initial_controls']={}
    for index in range(4):
        pid,slot=divmod(index,2)
        payload=config[pid+1]
        cam=dict(payload[f'crop_{slot}'])
        # Gen3's four camera-height overrides merge the same crop_0 anchor;
        # retain each actual lateral station from the base four-payload assembly.
        cam['y']=cad['payload_configurations']['raptor_4x_30in']['payloads'][pid+1][f'crop_{slot}']['y']
        arm=payload[f'arm_{slot}'];name=f'arm_{index+1}'
        def rotation(p):return Rotation.from_quat([p['qx'],p['qy'],p['qz'],p['qw']])
        def point(p):return np.array([p['x'],p['y'],p['z']])
        cr=rotation(cam);rot=cr*rotation(arm)
        origin=point(cam)+cr.apply(point(arm))
        # CAD uses OpenCV optical axes; MuJoCo camera looks along its -Z.
        cam_rot=cr*Rotation.from_rotvec([math.pi,0,0])
        cname=f'gen3_{index+1}'
        optics=camera_layout('URDF',None,[origin])[0]['gen3_1']['optics']
        ch.add_camera(name=cname,pos=point(cam),quat=cam_rot.as_quat(scalar_first=True),
                      fovy=math.degrees(2*math.atan(optics['sensor_height_mm']/(2*optics['lens_mm']))))
        profile['cameras'][cname]=dict(position_m=point(cam).tolist(),quaternion_wxyz=cam_rot.as_quat(scalar_first=True).tolist(),
                                       optics=optics,width=640,height=360,calibration='Rhizome nominal Gen3 mount, Alamin D405 optics')
        mount=ch.add_body(name=name+'_yaw',pos=origin,quat=rot.as_quat(scalar_first=True))
        pitch=mount.add_body(name=name+'_pitch')
        mount.add_geom(name=name+'_yaw_hub',type=mj.mjtGeom.mjGEOM_CYLINDER,size=[.04,.025,0],mass=.6,rgba=[.4,.45,.45,1],contype=0,conaffinity=0)
        pitch.add_geom(name=name+'_tube',type=mj.mjtGeom.mjGEOM_CAPSULE,size=[hardware['tube']['radius'],0,0],
                       fromto=[0,0,0,length,0,0],mass=.48,rgba=[.35,.39,.42,1])
        pitch.add_geom(name=name+'_pitch_tool_collision',type=mj.mjtGeom.mjGEOM_BOX,pos=blade,size=[.012,.038,.008],mass=.07,rgba=[.75,.76,.72,1])
        pitch.add_site(name=name+'_pitch_tip',pos=blade,size=[.004,0,0],group=4)
        limits=[]
        for label,body,axis in [('yaw',mount,[0,0,1]),('pitch',pitch,[0,1,0])]:
            joint=name+'_'+label
            ext=arm['config']['extents'][label];limit=[ext['min'],ext['max']];limits.append(limit)
            body.add_joint(name=joint,type=mj.mjtJoint.mjJNT_HINGE,axis=axis,range=limit,damping=1.,armature=.01)
            act=s.add_actuator(name=joint,trntype=mj.mjtTrn.mjTRN_JOINT,target=joint,ctrlrange=limit,forcerange=[-12,12])
            act.gainprm[0]=100;act.biastype=mj.mjtBias.mjBIAS_AFFINE;act.biasprm[1:3]=[-100,-5]
            angles[joint]=0. if label=='yaw' else .25
            profile['initial_controls'][joint]=angles[joint]
        profile['arms'].append(dict(id=name,camera=cname,yaw_joint=name+'_yaw',pitch_joint=name+'_pitch',
                tool_site=name+'_pitch_tip',position_chassis_m=origin.tolist(),motor_to_joint_sign=[1,1],
                quaternion_chassis_wxyz=rot.as_quat(scalar_first=True).tolist(),motor_limits_rad=limits,home_motor_rad=[0,.25]))
    profile['limitations']=['Fixed deck and rigid soil; suspension omitted. Arm inertias, actuator response and blade contact box are approximations.',
        'Hammerhead chosen to match the existing native worker test fixture. The Gen3 deployment CAD names a flathead.',
        'Plants are visible; the benchmark counts a close, low tool pass without deforming or removing a plant.']
    profile['provenance'].update(arms='robot_cad.yml raptor_4x_30in_gen3 nominal frame tree and joint limits; MuJoCo hinge primitives in motor coordinates',
                                 blade=tool,camera_lateral='Parent raptor_4x_30in slot y; Gen3 overrides collapse all four lateral coordinates to +0.5461 m.',stock_rig='scene_pipeline.gen3 D405 optics and 100/5 servo gains')
    s.compiler.degree=False;s.compile();s.to_zip(str(out/'robot.mjz'))
    (out/'robot_profile.json').write_text(json.dumps(profile,indent=2)+'\n')


def pilot(scene,robot,out,root,host,worker_python,seconds):
    out.mkdir(parents=True,exist_ok=False)
    load=lambda path:json.loads(path.read_text())
    task=load(scene/'task.json');manifest=load(scene/'manifest.json');p=load(robot/'robot_profile.json')
    _,m,d=compose_robot(mj.MjSpec.from_zip(str(scene/'environment.mjz')),mj.MjSpec.from_zip(str(robot/'robot.mjz')),p,
                        task['spawn'],np.asarray(task['bounds']))
    c=m.body('element/chassis').id
    arm_names=[a['id'] for a in p['arms']]
    goal=task['lanes'][0][-1]
    cfg,arms=bind_physical_arms(dict(root=str(root),host_build=str(host),python=str(worker_python),
          waypoints=[dict(xy=goal)],physical_arms=arm_names,perception='oracle_visible',
          parameters=dict(auto_speed_max_ms=.22)),p)
    labels,instances,_=label_tables(m,manifest)
    motors=[m.actuator('element/'+w['id']).id for w in p['wheels']]
    plants=list(manifest['instances']);weed_idx=np.array([i for i,k in enumerate(plants) if manifest['instances'][k]['category']=='weed'])
    xyz=np.array([manifest['instances'][k]['position_m'] for k in plants])
    targets={k:set() for k in arms};seen={k:set() for k in arms}
    hits={};first_hit=None;best=1e6;executed={k:[] for k in arms}
    option=mj.MjvOption();option.geomgroup[3:]=0
    controller=RhizomeMultiController(cfg,out,arms,timeout=240)
    try:
        with mj.Renderer(m,width=640,height=360,max_geom=5000) as renderer:
            for tick in range(int(seconds/.002)):
                t=float(d.time)
                if tick%5==0:
                    mj.mj_forward(m,d)
                    measured={k:[d.joint('element/'+a[q]).qpos[0] for q in ('yaw_joint','pitch_joint')] for k,a in arms.items()}
                    bodyvel=np.zeros(6);mj.mj_objectVelocity(m,d,mj.mjtObj.mjOBJ_BODY,c,bodyvel,1)
                    result=controller.step(t,d.xpos[c],d.xquat[c],bodyvel[3],measured)
                    v,w=result['twist']
                    d.ctrl[motors]=wheel_targets(p,v,w)[0]
                    for k,a in arms.items():
                        rr=result['arms'][k]
                        executed[k].append(measured[k])
                        for i,j in enumerate(('yaw_joint','pitch_joint')):d.ctrl[m.actuator('element/'+a[j]).id]=rr['commanded'][i]
                        if rr['target_id']>=0:targets[k].add(int(rr['target_id']))
                        blade=d.geom_xpos[m.geom('element/'+a['pitch_joint']+'_tool_collision').id]
                        near=np.where(blade[2]<xyz[:,2]+.04,np.linalg.norm(xyz[:,:2]-blade[:2],axis=1),np.inf)
                        best=min(best,float(np.min(near[weed_idx])))
                        for i in np.flatnonzero(near<.04):
                            key=plants[i]
                            if key not in hits or near[i]*1000<hits[key]['xy_mm']:hits[key]=dict(arm=k,t=t,category=manifest['instances'][key]['category'],
                                  xy_mm=float(near[i]*1000),height_over_root_mm=float((blade[2]-xyz[i,2])*1000),
                                  camera_observed_by_arm=key in seen[k],planner_target=int(rr['target_id']))
                if tick%100==0:
                    for k,a in arms.items():
                        renderer.update_scene(d,'element/'+a['camera'],scene_option=option)
                        renderer.enable_segmentation_rendering()
                        seg=renderer.render();renderer.disable_segmentation_rendering()
                        valid=(seg[:,:,1]==int(mj.mjtObj.mjOBJ_GEOM))&(seg[:,:,0]>=0)
                        visible=instances[np.where(valid,seg[:,:,0],m.ngeom)]
                        actual=set(np.unique(visible))
                        seen[k].update(key for key in plants if labels[key] in actual)
                        controller.observe(t,a['camera'],visible_detections(visible,labels,manifest),
                             shadow_row_profile(m,d,c,a['position_chassis_m'],a['quaternion_chassis_wxyz']),
                             visible_row_geometry(visible,labels,manifest))
                mj.mj_step(m,d)
                if first_hit is None and any(h['category']=='weed' and h['camera_observed_by_arm'] and h['planner_target']>=0 for h in hits.values()):
                    first_hit=t
                    from PIL import Image
                    hit=next(h for h in hits.values() if h['category']=='weed' and h['camera_observed_by_arm'] and h['planner_target']>=0)
                    renderer.update_scene(d,'element/'+arms[hit['arm']]['camera'],scene_option=option)
                    Image.fromarray(renderer.render()).save(out/'blade_camera.png')
                if first_hit is not None and t-first_hit>=.75:break
    finally:controller.close()
    report=dict(task=task['id'],seed=task['seed'],sim_s=float(d.time),camera_visible_counts={k:len(v) for k,v in seen.items()},
        targets_locked={k:len(v) for k,v in targets.items()},joint_excursion_rad={k:np.ptp(v,axis=0).tolist() for k,v in executed.items()},
        hit_instances=hits,best_low_weed_distance_m=best,chassis_travel_m=float(np.linalg.norm(d.xpos[c,:2]-task['spawn']['position_m'])),
        warnings=d.warning.number.tolist(),planner='Native Rhizome tracker, physics arm planner, commanded actuator positions with MuJoCo encoder feedback.',
        perception='MuJoCo camera segmentation with ground-truth roots for visible instances; native tracker receives only visible detections.')
    report['passed']=bool(first_hit is not None and not any(report['warnings']))
    (out/'pilot.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))
    if not report['passed']:raise SystemExit(1)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='cmd',required=True)
    build=sub.add_parser('build');build.add_argument('--output',type=Path,required=True)
    test=sub.add_parser('pilot');test.add_argument('--output',type=Path,required=True);test.add_argument('--scene',type=Path,required=True)
    test.add_argument('--robot',type=Path,required=True);test.add_argument('--host',type=Path,required=True)
    test.add_argument('--worker-python',type=Path,default=Path(sys.executable));test.add_argument('--seconds',type=float,default=28.)
    for p in (build,test):p.add_argument('--rhizome',type=Path,required=True)
    args=parser.parse_args()
    if args.cmd=='build':make(args.output,args.rhizome)
    else:pilot(args.scene,args.robot,args.output,args.rhizome,args.host,args.worker_python,args.seconds)
