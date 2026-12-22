"""Drive a tractor through a surveyed pass with Rhizome LocalControl and independent native weeding planners."""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import time

os.environ.setdefault('MUJOCO_GL', 'egl')
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from scene_pipeline.agriculture import compose_robot
from scene_pipeline.agriculture_drive import label_tables, shadow_row_profile, wheel_targets
from scene_pipeline.rhizome import RhizomeMultiController, bind_physical_arms, visible_detections, visible_row_geometry


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def write_line(handle, value):
    handle.write(json.dumps(value, separators=(',', ':'), allow_nan=False)+'\n')


def rotation(q):
    return Rotation.from_quat(np.roll(q,-1)).as_matrix()


def setup_mounts(controller, model, data, profile):
    """Compare four independently transformed points per frame at the home pose."""
    chassis=model.body('element/chassis').id
    root=data.xpos[chassis]
    rot=data.xmat[chassis].reshape(3,3)
    basis=np.vstack([np.zeros(3), np.eye(3)])
    audit={}
    probe=mj.MjData(model)
    angles=[[.24,.32],[-.31,.67],[0.,1.05]]
    for arm in profile['arms']:
        name=arm['id']
        if name not in controller.workers:continue
        camera=arm['camera']
        cam=profile['cameras'][camera]
        cam_id=model.camera('element/'+camera).id
        yaw_id=model.joint('element/'+arm['yaw_joint']).id
        body=model.jnt_bodyid[yaw_id]
        cam_to_cv=np.diag([1.,-1.,-1.])
        optics=rotation(cam['quaternion_wxyz']) @ cam_to_cv
        height,width=180,320
        focal=.5*height/math.tan(math.radians(model.cam_fovy[cam_id])/2)
        intrinsics=dict(fx=focal,fy=focal,cx=width/2,cy=height/2,frame_width=width,frame_height=height,
                        cam_height=float(data.cam_xpos[cam_id,2]))
        native=controller.workers[name].request(dict(op='set_optical_mount', time=float(data.time), camera=camera,intrinsics=intrinsics,motor_angle_probes=angles,
            position_m=cam['position_m'], quaternion_wxyz=np.roll(Rotation.from_matrix(optics).as_quat(),1).tolist()))
        cam_ref=(data.cam_xpos[cam_id]-root) @ rot + basis @ (rot.T @ data.cam_xmat[cam_id].reshape(3,3) @ cam_to_cv).T
        # Undo only joint yaw to compare neutral physical arm and its native motor reference.
        angle=data.qpos[model.jnt_qposadr[yaw_id]]
        neutral=data.xmat[body].reshape(3,3) @ Rotation.from_rotvec(-model.jnt_axis[yaw_id]*angle).as_matrix()
        arm_ref=(data.xanchor[yaw_id]-root) @ rot + basis @ (rot.T @ neutral).T
        ce=float(np.max(np.linalg.norm(cam_ref-native['camera_basis'],axis=1)))
        ae=float(np.max(np.linalg.norm(arm_ref-native['arm_basis'],axis=1)))
        if max(ae,ce)>.0001:
            raise ValueError(f'{name}/{camera} physical vs native frame mismatch arm={ae:.5f}m optical={ce:.5f}m')
        blade=model.site('element/'+arm['tool_site']).id
        probes=[]
        for motor in angles:
            probe.qpos[:]=data.qpos
            for k,angle in zip(('yaw_joint','pitch_joint'),np.array(motor)*arm['motor_to_joint_sign']):
                probe.joint('element/'+arm[k]).qpos[0]=angle
            mj.mj_forward(model,probe)
            probes.append(((probe.site_xpos[blade]-data.xanchor[yaw_id]) @ neutral)[:2].tolist())
        tip_error=float(np.max(np.linalg.norm(np.asarray(probes)-native['blade_xy'],axis=1)))
        if tip_error>.0001:
            raise ValueError(f'{name} native/MuJoCo motor-angle forward kinematics disagree by {tip_error:.5f} m; check motor_to_joint_sign')
        audit[name]=dict(camera=camera,intrinsics=intrinsics,motor_angle_probes=angles,blade_xy_mujoco=probes,
                         blade_xy_native=native['blade_xy'],blade_xy_max_error_m=tip_error,native_camera_basis=native['camera_basis'],native_arm_basis=native['arm_basis'],
                         mujoco_camera_basis=cam_ref.tolist(),mujoco_arm_basis=arm_ref.tolist(),max_error_m=max(ae,ce))
    return audit


def sense(controller, renderer, option, model, data, chassis, arm, manifest, labels, indices, stamp):
    camera=arm['camera']; cam_id=model.camera('element/'+camera).id
    renderer.update_scene(data, 'element/'+camera, scene_option=option)
    seg=renderer.render()
    valid=(seg[:,:,1]==int(mj.mjtObj.mjOBJ_GEOM)) & (seg[:,:,0]>=0)
    image=indices[np.where(valid,seg[:,:,0],model.ngeom)]
    dets=visible_detections(image,labels,manifest)
    reference=[]
    cam_r=data.cam_xmat[cam_id].reshape(3,3)
    for d in dets:
        p=d['keypoint']['kp']
        xyz=np.array([p['x'],p['y'],p['z']]);reference.append(xyz)
        point=(xyz-data.cam_xpos[cam_id]) @ cam_r * [1,-1,-1]
        local=dict(x=float(point[0]),y=float(point[1]),z=float(point[2]),frame='optical_'+camera)
        d['rect']['center']=local
        d['keypoint']['kp']=local
    response=controller.workers[arm['id']].request(dict(op='observe_optical',time=stamp,camera=camera,
        detections=dets, foliage=visible_row_geometry(image,labels,manifest,near_xy=data.cam_xpos[cam_id,:2]),
        row_profile=shadow_row_profile(model,data,chassis,arm['position_chassis_m'],arm['quaternion_chassis_wxyz'])))
    actual=np.array([[p['x'],p['y'],p['z']] for p in response['transformed_roots']])
    err=float(np.max(np.linalg.norm(actual-reference,axis=1))) if reference else 0.
    if err>.0002:raise ValueError(f'{camera} native camera-to-odom error {err:.6f} m')
    present=set(np.unique(image))
    visible=[n for n,p in manifest['instances'].items() if p.get('category') in ('weed','crop') and labels[n] in present]
    tracks={}
    for track in response['tracks']['detections']:
        point=track['keypoint']['kp']
        match=[(np.linalg.norm(np.array(manifest['instances'][n]['position_m'])-[point['x'],point['y'],point['z']]),n)
               for n in visible if manifest['instances'][n]['category'].upper()==track['class_label']]
        if match and min(match)[0]<.035:
            tracks[track['track_id']]=min(match)[1]
    return dict(t=stamp, camera=camera, visible=visible, matched_tracks=tracks,
                native_tracks=len(response['tracks']['detections']), max_transform_error_m=err)


def neural_frame(controller,renderer,opt,model,data,chassis,arm,camera_profile,stamp):
    from collections import Counter
    camera=arm['camera'];cid=model.camera('element/'+camera).id
    renderer.update_scene(data,'element/'+camera,scene_option=opt)
    rgb=renderer.render().copy()
    renderer.enable_depth_rendering()
    try:depth=renderer.render().copy()
    finally:renderer.disable_depth_rendering()
    near,far=camera_profile['optics']['depth_range_m']
    depth[(depth<near)|(depth>far)]=0
    h,w=depth.shape;fy=.5*h/math.tan(math.radians(model.cam_fovy[cid])*.5)
    K=np.array([[fy,0,w/2],[0,fy,h/2],[0,0,1.]])
    response=controller.infer(stamp,camera,rgb=rgb,depth=depth,K=K,camera_rotation_world=data.cam_xmat[cid].reshape(3,3),
            camera_position_world=data.cam_xpos[cid],chassis_rotation_world=data.xmat[chassis].reshape(3,3),
            chassis_position_world=data.xpos[chassis])
    plants=Counter(det['class_label'] for det in response['prediction']['detections'])
    return dict(t=stamp,camera=camera,predictions=dict(plants),native_tracks=len(response['tracks']['detections']),
                learned_rows=len(response['prediction']['foliage']['rows']),inference_wall_s=response['inference_wall_seconds'])


def run(args, manual=None):
    scene,robot,out=args.scene.resolve(),args.robot.resolve(),args.output.resolve()
    p=read(robot/'robot_profile.json'); manifest=read(scene/'manifest.json')
    generation=read(scene/'generation.json')
    spawn=generation['spawn']
    goal=args.goal or generation.get('goal_xy') or (read(scene/'task.json').get('goal_xy') if (scene/'task.json').exists() else None)
    if goal is None:
        raise ValueError('Pass --goal X Y or supply goal_xy in generation.json')
    spawn=dict(spawn, position_m=[spawn['position_m'][0],spawn['position_m'][1]+args.pass_offset_y])
    goal=[goal[0],goal[1]+args.pass_offset_y]
    out.mkdir(parents=True,exist_ok=False)
    spec,m,d=compose_robot(mj.MjSpec.from_zip(str(scene/'environment.mjz')), mj.MjSpec.from_zip(str(robot/'robot.mjz')),
                          p,spawn,np.array(manifest['terrain']['bounds_m']))
    spec.to_zip(str(out/'scene.mjz'))
    save(out/'robot_profile.json',p)
    neural_arm=getattr(args,'neural_arm',None)
    installed=[a['id'] for a in p['arms']]
    if neural_arm is not None and neural_arm not in installed:raise ValueError(f'Unknown payload {neural_arm}: {installed}')
    mode='neural' if neural_arm else 'oracle_visible'
    cfg=dict(root=str(args.rhizome),host_build=str(args.host),python=str(args.neural_python if neural_arm else args.worker_python),
        waypoints=[dict(xy=spawn['position_m']),dict(xy=goal)],physical_arms=[neural_arm] if neural_arm else installed,
        perception=mode,parameters=dict(auto_speed_max_ms=args.speed))
    if neural_arm:
        cfg['neural']=dict(package=str(args.neural_package.resolve()),crop_species='soybean',device='cuda',
                           input_width=848,input_height=480,tube_length_m=.569629)
    config,arms=bind_physical_arms(cfg,p)
    perception_status=dict(perception=mode,active_arm=neural_arm or 'all eight')
    chassis=m.body('element/chassis').id
    wheels=[m.actuator('element/'+w['id']).id for w in p['wheels']]
    steers=[m.actuator("element/"+w["id"]+"_steer").id for w in p["wheels"] if w["id"].startswith("front")] if p.get("drive_model")=="ackermann" else []
    from boom_ackermann import targets as ackermann_targets
    names=list(arms)
    signs=np.array([a['motor_to_joint_sign'] for a in arms.values()])
    joints=np.array([[m.joint('element/'+a[k]).qposadr[0] for k in ('yaw_joint','pitch_joint')] for a in arms.values()])
    actuators=np.array([[m.actuator('element/'+a[k]).id for k in ('yaw_joint','pitch_joint')] for a in arms.values()])
    blades=[m.geom('element/'+a['pitch_joint']+'_tool_collision').id for a in arms.values()]
    blade_to_arm=dict(zip(blades,names))
    roots={}
    for i in range(m.ngeom):
        label=manifest['geom_labels'].get(m.geom(i).name,{})
        plant=label.get('instance')
        if m.geom_contype[i]&8 and plant in manifest['instances'] and manifest['instances'][plant].get('category') in ('weed','crop'):
            roots[i]=plant
    if not roots:raise ValueError('No physical blade-only plant-root collision geoms in field')
    if not neural_arm:labels,indices,_=label_tables(m,manifest)
    option=mj.MjvOption();option.geomgroup[3:]=0
    stamp=[];states=[];ctrl=[];tips=[];locks=[];seen={n:set() for n in names};targets={n:set() for n in names}
    hits={};by_arm={n:set() for n in names};last_pair=set();last_contact_forces={};maxerr=0.;wheel_trace=[]
    start=d.xpos[chassis].copy();failure=None;last_view=-1.
    match_table={n:{} for n in names}
    last_locked={n:{} for n in names}
    verified={n:set() for n in names}
    save(out/'run.json',dict(scene=str(scene),robot=str(robot),manual=manual is not None,goal_xy=goal,spawn=spawn,pass_offset_y=args.pass_offset_y,
        requested_speed_mps=args.speed,seconds_limit=args.seconds,control_hz=100,camera_hz=5,trace_hz=25,
        perception=mode,active_arms=names,detector='Learned soybean RGB-D detections and row geometry. Other arms hold home.' if neural_arm else 'Rendering gates synthetic world roots; each detection is expressed in its calibrated optical frame and transformed by its native payload transform graph. RGB classification is not exercised.'))
    controller=RhizomeMultiController(config,out,arms,timeout=max(600.,args.seconds*25))
    torque=np.zeros(6);vel=np.zeros(6);plans={};speed=0.;capture=0;pair_events=0
    try:
        save(out/'frames.json',setup_mounts(controller,m,d,p))
        if manual is not None:
            manual.view(m,d,p,{'weed_hits':0,'crop_hits':0,'speed':0.,**perception_status})
            manual.wait_for_operator()
        with mj.Renderer(m,480 if neural_arm else 180,848 if neural_arm else 320,max_geom=20000) as renderer, (out/'observations.jsonl').open('w') as obs, (out/'contacts.jsonl').open('w') as contact:
            if not neural_arm:renderer.enable_segmentation_rendering()
            wall=time.monotonic()
            for tick in range(round(args.seconds/m.opt.timestep)+1):
                t=float(d.time)
                if tick%5==0:
                    mj.mj_forward(m,d)
                    mj.mj_objectVelocity(m,d,mj.mjtObj.mjOBJ_XBODY,chassis,vel,1)
                    measured=dict(zip(names,(d.qpos[joints]*signs).tolist()))
                    result=controller.step(t,d.xpos[chassis],d.xquat[chassis],float(vel[3]),measured,yaw_rps=float(vel[2]))
                    plans=result['arms']
                    v,w=manual.command(t) if manual else result['twist']
                    speed=float(vel[3])
                    if steers:
                        drive_cmd,steer_cmd=ackermann_targets(p,v,w)
                        d.ctrl[wheels]=drive_cmd
                        d.ctrl[steers]=steer_cmd
                    else:
                        d.ctrl[wheels]=wheel_targets(p,v,w)[0]
                    d.ctrl[actuators]=np.array([plans[n]['commanded'] for n in names])*signs
                    for n in names:
                        tid=plans[n]['target_id']
                        if tid>=0:
                            targets[n].add(tid)
                            if tid in match_table[n]:
                                last_locked[n][match_table[n][tid]]=t
                    if tick%100==0:
                        for n,a in arms.items():
                            if neural_arm:
                                row=neural_frame(controller,renderer,option,m,d,chassis,a,p['cameras'][a['camera']],t)
                            else:
                                row=sense(controller,renderer,option,m,d,chassis,a,manifest,labels,indices,t)
                                match_table[n].update(row['matched_tracks'])
                                maxerr=max(maxerr,row['max_transform_error_m']);seen[n].update(row['visible'])
                            write_line(obs,row)
                        capture+=1
                    if tick%20==0:
                        stamp.append(t);states.append(d.qpos.copy());ctrl.append(d.ctrl.copy());tips.append(d.geom_xpos[blades].copy())
                        locks.append([plans[n]['target_id'] for n in names]);wheel_trace.append([v,w,speed,vel[2]])
                    if manual and t-last_view>.15:
                        manual.view(m,d,p,{'weed_hits':sum(v['category']=='weed' for v in hits.values()),'crop_hits':sum(v['category']=='crop' for v in hits.values()),'speed':speed,**perception_status})
                        last_view=t
                    if manual and (delay:=t-(time.monotonic()-wall))>0:time.sleep(delay)
                pairs=set()
                for ci,c in enumerate(d.contact):
                    a,b=c.geom
                    if a not in blade_to_arm:a,b=b,a
                    if a not in blade_to_arm or b not in roots or c.efc_address<0:continue
                    n=blade_to_arm[a];pid=roots[b];pair=(n,pid)
                    mj.mj_contactForce(m,d,ci,torque)
                    if torque[0]<=0:continue
                    pairs.add(pair);last_contact_forces[pair]=max(last_contact_forces.get(pair,0.),float(torque[0]))
                    if pair in last_pair:continue
                    event=dict(t=t,arm=n,plant=pid,category=manifest['instances'][pid]['category'],normal_force_N=float(torque[0]),
                            pos=c.pos.tolist(),distance_m=float(c.dist),target_id=plans[n]['target_id'],seen_by_arm=pid in seen[n])
                    recent=last_locked[n].get(pid)
                    event['s_since_matched_target_lock']=None if recent is None else t-recent
                    if recent is not None and t-recent<=.5 and event['category']=='weed':
                        verified[n].add(pid)
                    write_line(contact,event);hits.setdefault(pid,event);by_arm[n].add(pid);pair_events+=1
                last_pair=pairs
                if any(d.warning.number):raise RuntimeError(f'MuJoCo warnings {d.warning.number.tolist()}')
                if not manual and t>2 and np.linalg.norm(d.xpos[chassis,:2]-goal)<.27 and abs(speed)<.03:break
                if tick<round(args.seconds/m.opt.timestep):mj.mj_step(m,d)
    except (Exception,KeyboardInterrupt) as exc:
        failure=f'{type(exc).__name__}: {exc}'
    finally:
        controller.close()
        np.savez_compressed(out/'trace.npz',t=stamp,qpos=states,ctrl=ctrl,tip_xyz=tips,arm_names=names,target_id=locks,drive=wheel_trace)
        total={k:sum(manifest['instances'][n]['category']==k for n in set(roots.values())) for k in ('crop','weed')}
        counts={k:sum(h['category']==k for h in hits.values()) for k in total}
        score=dict(sim_s=float(d.time),failure=failure,displacement_m=float(np.linalg.norm(d.xpos[chassis,:2]-start[:2])),
            endpoint_error_m=float(np.linalg.norm(d.xpos[chassis,:2]-goal)),counts=total,physical_root_contacts=counts,
            tracked_weed_contacts_by_arm={n:sorted(verified[n]) for n in names},
            unique_tracked_weed_contacts=len(set.union(*verified.values())),
            contact_onsets=pair_events,contacts_by_arm={n:len(by_arm[n]) for n in names},seen_by_arm={n:len(seen[n]) for n in names},
            planner_target_counts={n:len(targets[n]) for n in names},per_payload_capture_count=capture,max_native_transform_error_m=maxerr,
            max_normal_force_N=max(last_contact_forces.values(),default=0.),warnings=d.warning.number.tolist(),final_speed_mps=speed)
        if neural_arm:
            # The learned tracker does not receive simulator instance IDs. Per-root
            # contacts still come from physics; ID-conditioned metrics are unavailable.
            for key in ('tracked_weed_contacts_by_arm','unique_tracked_weed_contacts','seen_by_arm','max_native_transform_error_m'):
                score[key]=None
            score.update(perception=mode,active_arm=neural_arm)
        save(out/'score.json',score);print(json.dumps(score),flush=True)
    if failure:raise RuntimeError(failure)
    return score


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('scene','robot','output'):ap.add_argument('--'+name,type=Path,required=True)
    base=Path.home()/'construction-sim'
    for name,var,default in [('rhizome','RHIZOME_ROOT',base/'rhizome'),('host','RHIZOME_HOST_BUILD',base/'verified-offroad/host'),
                             ('worker-python','RHIZOME_INFERENCE_PYTHON',base/'model-env/bin/python')]:
        ap.add_argument('--'+name,type=Path,default=Path(os.getenv(var,default)))
    ap.add_argument('--seconds',type=float,default=90.);ap.add_argument('--speed',type=float,default=.20)
    ap.add_argument('--pass-offset-y',type=float,default=0.,help='Lateral offset of the whole pass relative to the field centreline (metres)')
    ap.add_argument('--goal',nargs=2,type=float,metavar=('X','Y'));ap.add_argument('--manual-port',type=int)
    ap.add_argument('--neural-arm',choices=[f'arm_{i}' for i in range(1,9)],help='Use trained RGB-D perception on this arm, holding the remaining payloads at home.')
    ap.add_argument('--neural-package',type=Path,default=base/'runs/boom-tractor/neural-geometry-final')
    ap.add_argument('--neural-python',type=Path,default=Path.home()/'roy/le-wm/.venv/bin/python')
    args=ap.parse_args()
    if args.seconds<=0 or not math.isfinite(args.seconds) or not 0<args.speed<=.30:ap.error('Choose positive finite duration and speed in (0,.30] m/s')
    if args.manual_port:
        from boom_teleop import BoomDriveServer
        with BoomDriveServer(port=args.manual_port) as manual:run(args,manual)
    else:run(args)


if __name__=='__main__':main()
