"""Render a recorded tool-camera pass and run learned RGB-D inference without semantic inputs."""
import argparse
import json
import os
from pathlib import Path
import sys
import numpy as np

os.environ.setdefault('MUJOCO_GL','egl')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))


def capture(run,out,camera,start,stop):
    import mujoco as mj
    from PIL import Image
    from sim_harness.scene import _read_spec
    out.mkdir(parents=True,exist_ok=False)
    model=_read_spec(run/'scene.mjz').compile();d=mj.MjData(model)
    prof=json.loads((run/'robot_profile.json').read_text())
    arm=next(a for a in prof['arms'] if a['camera']==camera)
    body=model.body('element/chassis').id;cid=model.camera('element/'+camera).id
    history=np.load(run/'trace.npz')
    fy=240/np.tan(np.deg2rad(model.cam_fovy[cid])/2)
    K=np.array([[fy,0,424],[0,fy,240],[0,0,1.]])
    opt=mj.MjvOption();opt.geomgroup[3:]=0
    with mj.Renderer(model,height=480,width=848,max_geom=12000) as r:
        for i,t in enumerate(np.arange(start,min(stop,history['t'][-1]),.2)):
            k=int(np.abs(history['t']-t).argmin());d.qpos[:]=history['qpos'][k];mj.mj_forward(model,d)
            r.update_scene(d,'element/'+camera,scene_option=opt);rgb=r.render().copy()
            r.enable_depth_rendering();depth=r.render().copy();r.disable_depth_rendering()
            near,far=prof['cameras'][camera]['optics']['depth_range_m'];depth[(depth<near)|(depth>far)]=0
            np.savez_compressed(out/f'frame-{i:03}.npz',rgb=rgb,depth=depth,K=K,t=history['t'][k],
                camera_rotation_world=d.cam_xmat[cid].reshape(3,3),camera_position_world=d.cam_xpos[cid],
                chassis_rotation_world=d.xmat[body].reshape(3,3),chassis_position_world=d.xpos[body])
            if i%20==0:Image.fromarray(rgb).save(out/f'frame-{i:03}.jpg')
    (out/'calibration.json').write_text(json.dumps(dict(arm=arm,source_run=str(run),depth_range_m=[near,far],camera=camera),indent=2))


def infer(folder,package,geometry=False):
    from pyzome import core
    from scene_pipeline.rhizome_perception import NeuralPerception
    cal=json.loads((folder/'calibration.json').read_text());a=cal['arm'];name=a['camera']
    config=dict(package=str(package),device='cuda',crop_species='soybean',input_width=848,input_height=480,
        tube_length_m=.569629,target_positions_chassis_m={name:a['position_chassis_m']},
        target_quaternions_chassis_wxyz={name:a['quaternion_chassis_wxyz']},require_geometry=geometry)
    neural=NeuralPerception(config,core)
    records=[];images=[]
    for f in sorted(folder.glob('frame-*.npz')):
        with np.load(f) as data:
            t=float(data['t']);_,_,_,result=neural.infer(name,int((1+t)*1e9),data)
        records.append(dict(t=t,**result))
    counts={}
    for r in records:
        for det in r['prediction']['detections']:
            key=det['class_label'];counts[key]=counts.get(key,0)+1
    (folder/'predictions.jsonl').write_text(''.join(json.dumps(v)+'\n' for v in records))
    report=dict(runtime=neural.info,recorded_frames=len(records),time_range_s=[r['t'] for r in (records[0],records[-1])],
        frames_with_detections=sum(bool(v['prediction']['detections']) for v in records),
        detections_by_label=counts,geometry_available=bool(neural.info['package_config'].get('geometry')),
        avg_inference_s=float(np.mean([r['inference_wall_seconds'] for r in records])),
        execution='Offline replay of real physics states. Model sees color, metric depth, camera calibration and pose; no labels, masks or manifest geometry.')
    (folder/'neural_report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='runtime'}))


def control(run,out,package,root,host,worker,camera,start,seconds):
    """Resume the tractor's recorded pose, then close the camera/actuator loop."""
    import mujoco as mj
    from PIL import Image
    from sim_harness.scene import _read_spec
    from scene_pipeline.agriculture_drive import wheel_targets
    from scene_pipeline.rhizome import RhizomeController,bind_physical_arm
    out.mkdir(parents=True,exist_ok=False)
    profile=json.loads((run/'robot_profile.json').read_text());a=next(a for a in profile['arms'] if a['camera']==camera)
    info=json.loads((run/'run.json').read_text())
    m=_read_spec(run/'scene.mjz').compile();d=mj.MjData(m)
    history=np.load(run/'trace.npz');idx=int(np.abs(history['t']-start).argmin())
    d.qpos[:]=history['qpos'][idx];d.ctrl[:]=history['ctrl'][idx]
    for other in profile['arms']:
        for axis in ('yaw','pitch'):
            j='element/'+other[axis+'_joint'];value=.22 if axis=='pitch' else 0.
            d.joint(j).qpos[0]=value;d.ctrl[m.actuator(j).id]=value
    mj.mj_forward(m,d)
    cid=m.camera('element/'+camera).id;chassis=m.body('element/chassis').id
    initial=d.xpos[chassis].copy();goal=(initial[:2]+[5.,0.]).tolist()
    neural=dict(package=str(package.resolve()),device='cuda',crop_species='soybean',input_width=848,input_height=480,tube_length_m=.569629)
    cfg,_=bind_physical_arm(dict(root=str(root.resolve()),host_build=str(host.resolve()),python=str(worker.absolute()),
        perception='neural',physical_arm=a['id'],neural=neural,waypoints=[dict(xy=goal)],parameters=dict(auto_speed_max_ms=.2)),profile)
    wheels=[m.actuator('element/'+w['id']).id for w in profile['wheels']]
    jd=['element/'+a[k] for k in ('yaw_joint','pitch_joint')];act=[m.actuator(n).id for n in jd]
    blade=m.geom(jd[1]+'_tool_collision').id
    from collections import Counter
    manifest=json.loads((Path(info['scene'])/'manifest.json').read_text())
    # Used exclusively AFTER each physics step to score contacts, never to select commands.
    roots={}
    for i in range(m.ngeom):
        label=manifest['geom_labels'].get(m.geom(i).name,{})
        name=label.get('instance')
        if m.geom_contype[i]&8 and name in manifest['instances']:roots[i]=(name,manifest['instances'][name]['category'])
    near,far=profile['cameras'][camera]['optics']['depth_range_m'];fy=240/np.tan(np.deg2rad(m.cam_fovy[cid])/2)
    K=np.array([[fy,0,424],[0,fy,240],[0,0,1.]])
    opt=mj.MjvOption();opt.geomgroup[3:]=0
    controller=RhizomeController(cfg,out,timeout=250)
    measured=[];commands=[];targets=set();contacts={};counts=Counter();row_frames=0;frames=0;positions=[];times=[]
    try:
        with mj.Renderer(m,height=480,width=848,max_geom=20000) as r:
            for tick in range(round(seconds/.002)):
                t=float(d.time)
                if tick%5==0:
                    mj.mj_forward(m,d);vel=np.zeros(6);mj.mj_objectVelocity(m,d,mj.mjtObj.mjOBJ_BODY,chassis,vel,1)
                    q=np.array([d.joint(n).qpos[0] for n in jd]);sign=np.array([-1.,1.])
                    res=controller.step(t,d.xpos[chassis],d.xquat[chassis],float(vel[3]),q*sign)
                    outcome=res['arm'];motor=np.array(outcome['commanded'])
                    d.ctrl[act]=np.clip(motor*sign,m.actuator_ctrlrange[act,0],m.actuator_ctrlrange[act,1])
                    d.ctrl[wheels]=wheel_targets(profile,*res['twist'])[0]
                    measured.append(q);commands.append(motor);positions.append(d.xpos[chassis].copy());times.append(t)
                    if outcome['target_id']>=0:targets.add(int(outcome['target_id']))
                if tick%100==0:
                    r.update_scene(d,'element/'+camera,scene_option=opt);rgb=r.render().copy()
                    r.enable_depth_rendering();depth=r.render().copy();r.disable_depth_rendering()
                    depth[(depth<near)|(depth>far)]=0
                    obs=controller.infer(t,camera,rgb=rgb,depth=depth,K=K,camera_rotation_world=d.cam_xmat[cid].reshape(3,3),
                         camera_position_world=d.cam_xpos[cid],chassis_rotation_world=d.xmat[chassis].reshape(3,3),chassis_position_world=d.xpos[chassis])
                    frames+=1;counts.update(det['class_label'] for det in obs['prediction']['detections'])
                    row_frames+=int(bool(obs['prediction']['foliage']['rows']))
                    if frames%20==1:Image.fromarray(rgb).save(out/f'camera-{frames:03}.jpg')
                mj.mj_step(m,d)
                for ci,c in enumerate(d.contact):
                    if blade not in (c.geom1,c.geom2) or c.efc_address<0:continue
                    obj=c.geom2 if c.geom1==blade else c.geom1
                    if obj not in roots:continue
                    force=np.zeros(6);mj.mj_contactForce(m,d,ci,force)
                    if force[0]>0:
                        n,cl=roots[obj];h=contacts.setdefault(n,dict(category=cl,t_s=float(d.time),peak_N=0.))
                        h['peak_N']=max(h['peak_N'],float(force[0]))
    finally:controller.close()
    np.savez_compressed(out/'trace.npz',t=times,chassis_xyz=positions,measured_joint_rad=measured,commanded_motor_rad=commands)
    result=dict(source_run=str(run),initial_state_t_s=float(history['t'][idx]),camera=camera,arm=a['id'],seconds=float(d.time),
        traveled_m=float(np.linalg.norm(d.xpos[chassis,:2]-initial[:2])),frames=frames,detections=dict(counts),frames_with_learned_rows=row_frames,
        target_ids=sorted(targets),joint_excursion_rad=np.ptp(measured,axis=0).tolist(),physical_plant_contacts=contacts,
        warnings=d.warning.number.tolist(),feedback='Single arm using native tracker/planner and learned RGB-D; native LocalControl drives toward a fixed waypoint. Other seven arms stowed. Dynamics restart from recorded pose with zero initial velocities.')
    (out/'control.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);sub=ap.add_subparsers(dest='cmd',required=True)
    c=sub.add_parser('capture');c.add_argument('run',type=Path);c.add_argument('folder',type=Path);c.add_argument('--camera',default='gen3_4')
    c.add_argument('--start',type=float,default=30.);c.add_argument('--stop',type=float,default=42.)
    n=sub.add_parser('infer');n.add_argument('folder',type=Path);n.add_argument('package',type=Path);n.add_argument('--require-geometry',action='store_true')
    z=sub.add_parser('control');z.add_argument('run',type=Path);z.add_argument('out',type=Path);z.add_argument('package',type=Path)
    for param in ('rhizome','host','worker'):z.add_argument('--'+param,type=Path,required=True)
    z.add_argument('--camera',default='gen3_4');z.add_argument('--start',type=float,default=31.);z.add_argument('--seconds',type=float,default=15.)
    args=ap.parse_args()
    if args.cmd=='capture':capture(args.run,args.folder,args.camera,args.start,args.stop)
    elif args.cmd=='infer':infer(args.folder,args.package,args.require_geometry)
    else:control(args.run,args.out,args.package,args.rhizome,args.host,args.worker,args.camera,args.start,args.seconds)
