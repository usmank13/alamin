"""Full three-pass fault-free A2 experiment using native Rhizome navigation and four physical payload workers."""
import argparse
import json
import math
from pathlib import Path

from offroad_weed_rover import (
    RhizomeMultiController,bind_physical_arms,compose_robot,label_tables,mj,np,
    shadow_row_profile,visible_detections,visible_row_geometry,wheel_targets,
)
from offroad_farm import score


def run(scene,robot,out,root,host,worker_python,seconds,staged):
    out.mkdir(parents=True,exist_ok=False)
    load=lambda path:json.loads(path.read_text())
    task=load(scene/'task.json');manifest=load(scene/'manifest.json');p=load(robot/'robot_profile.json')
    if task['id']!='A2' or task['fault']!='none':raise ValueError('This pilot requires the A2 fault-free control seed')
    _,m,d=compose_robot(mj.MjSpec.from_zip(str(scene/'environment.mjz')),mj.MjSpec.from_zip(str(robot/'robot.mjz')),p,task['spawn'],np.array(task['bounds']))
    chassis=m.body('element/chassis').id
    lanes=np.array(task['lanes'])
    goals=[]
    for j,lane in enumerate(lanes):
        direction=1 if j%2==0 else -1
        end=lane[1 if direction==1 else 0]
        if j==len(lanes)-1:goals.append(dict(xy=[end[0]+direction,end[1]]));break
        y2=lanes[j+1,0,1]
        goals.extend([dict(xy=[end[0]+1.65*direction,end[1]]),
                      dict(xy=[end[0]+2.4*direction,(end[1]+y2)/2],type='TURN'),
                      dict(xy=[end[0]+1.65*direction,y2],type='TURN'),
                      dict(xy=[end[0],y2])])
    if staged:
        goals=[dict(xy=lanes[0,0].tolist())]
        for j,lane in enumerate(lanes):
            sign=(-1)**j;end=lane[1 if sign==1 else 0]
            if j==len(lanes)-1:
                goals.append(dict(xy=[end[0]+sign,end[1]]));break
            edge=end[0]+sign*1.7
            goals.append(dict(xy=[edge,end[1]]))
            next_y=lanes[j+1,0,1];rad=(next_y-end[1])/2
            for phi in np.linspace(0,math.pi,7)[1:]:
                goals.append(dict(xy=[edge+sign*rad*math.sin(phi),end[1]+rad*(1-math.cos(phi))],type='TURN'))
            goals.append(dict(xy=[end[0],next_y]))
    leg=1
    cfg,arms=bind_physical_arms(dict(root=str(root),host_build=str(host),python=str(worker_python),
        waypoints=goals[:2] if staged else goals,physical_arms=[a['id'] for a in p['arms']],perception='oracle_visible',parameters=dict(auto_speed_max_ms=.23)),p)
    labels,idxmap,_=label_tables(m,manifest);names=list(task['plants']);xyz=np.array([task['plants'][n]['position_m'] for n in names])
    weeds={n for n in names if task['plants'][n]['category']=='weed'};crops=set(names)-weeds
    motors=[m.actuator('element/'+w['id']).id for w in p['wheels']]
    sides={}
    for k,a in arms.items():
        joints=[a['yaw_joint'],a['pitch_joint']]
        sides[k]=dict(q=[m.joint('element/'+j).qposadr[0] for j in joints],ctrl=[m.actuator('element/'+j).id for j in joints],
                      tool=m.geom('element/'+a['pitch_joint']+'_tool_collision').id)
    hits={};seen={k:set() for k in arms};targets={k:set() for k in arms};trace=[];events=[];best=np.full(len(names),np.inf)
    opt=mj.MjvOption();opt.geomgroup[3:]=0;turn_i=0.;controller=RhizomeMultiController(cfg,out,arms,timeout=3000)
    degrees=[];failure=None
    try:
        with mj.Renderer(m,360,640,max_geom=5000) as render:
            for i in range(round(seconds/m.opt.timestep)):
                t=d.time
                if i%5==0:
                    mj.mj_forward(m,d)
                    vel=np.zeros(6);mj.mj_objectVelocity(m,d,mj.mjtObj.mjOBJ_BODY,chassis,vel,1)
                    measured={k:d.qpos[v['q']].tolist() for k,v in sides.items()}
                    if staged and leg<len(goals)-1 and np.linalg.norm(d.xpos[chassis,:2]-goals[leg]['xy'])<.40:
                        leg+=1
                        # Present the native pure-pursuit node with its current edge;
                        # it does not consume the operator's full waypoint list.
                        points=[dict(point=dict(x=g['xy'][0],y=g['xy'][1],frame='odom'),dir='FORWARD',type=g.get('type','NORMAL')) for g in goals[leg-1:leg+1]]
                        controller.request(dict(op='set_goals',time=float(t),goals={'waypoints':points}))
                    result=controller.step(t,d.xpos[chassis],d.xquat[chassis],vel[3],measured,yaw_rps=vel[2])
                    v,w=result['twist'];e=w-vel[2];turn_i=np.clip(turn_i+2*.01*e,-1,1) if w else 0.
                    d.ctrl[motors]=wheel_targets(p,v,w+1.5*e*bool(w)+turn_i)[0]
                    for k,a in arms.items():
                        plan=result['arms'][k];cfg_a=sides[k];d.ctrl[cfg_a['ctrl']]=plan['commanded']
                        tgt=plan['target_id']
                        if tgt>=0:targets[k].add(int(tgt))
                        blade=d.geom_xpos[cfg_a['tool']]
                        closest=np.where(blade[2]<xyz[:,2]+.04,np.linalg.norm(xyz[:,:2]-blade[:2],axis=1),np.inf);best=np.minimum(best,closest)
                        for j in np.flatnonzero(closest<.040):
                            n=names[j]
                            if n not in hits:
                                events.append(dict(t=float(t),type='plant_hit',id=n))
                                hits[n]=dict(arm=k,t=float(t),visible_to_arm=n in seen[k],planner_target=int(tgt))
                    if i%50==0:
                        mat=d.xmat[chassis].reshape(3,3);xy=d.xpos[chassis,:2]
                        trace.append(dict(t=float(t),x=float(xy[0]),y=float(xy[1]),yaw=math.atan2(mat[1,0],mat[0,0]),speed=float(np.linalg.norm(vel[3:5]))))
                        degrees.append(math.degrees(math.acos(np.clip(mat[2,2],-1,1))))
                        if i%5000==0:print(f"sim={t:.0f}s xy={xy.round(2).tolist()} weeds={len(weeds.intersection(hits))}/{len(weeds)} crops={len(crops.intersection(hits))}/{len(crops)}",flush=True)
                        if len(trace)>151 and np.max(np.linalg.norm(np.array([[r['x'],r['y']] for r in trace[-151:]])-xy,axis=1))<.07:
                            failure='wheel route stalled for 15 simulated seconds';break
                        if t>75 and np.linalg.norm(xy-goals[-1]['xy'])<.30 and abs(vel[3])<.05:break
                if i%100==0:
                    for k,a in arms.items():
                        render.update_scene(d,'element/'+a['camera'],scene_option=opt)
                        render.enable_segmentation_rendering();im=render.render();render.disable_segmentation_rendering()
                        valid=(im[:,:,1]==int(mj.mjtObj.mjOBJ_GEOM))&(im[:,:,0]>=0);visible=idxmap[np.where(valid,im[:,:,0],m.ngeom)]
                        seen_ids=set(np.unique(visible));seen[k].update(n for n in names if labels[n] in seen_ids)
                        controller.observe(t,a['camera'],visible_detections(visible,labels,manifest),shadow_row_profile(m,d,chassis,a['position_chassis_m'],a['quaternion_chassis_wxyz']),
                                           visible_row_geometry(visible,labels,manifest))
                mj.mj_step(m,d)
    except Exception as err:failure=str(err);events.append(dict(t=d.time,type='failure',reason=failure))
    finally:controller.close()
    report=score(task,trace,events);dist=np.array([[p['x'],p['y']] for p in trace])
    rows=[]
    for j,lane in enumerate(lanes):
        relevant={n for n in weeds if task['plants'][n].get('lane')==j}
        on_lane=dist[abs(dist[:,1]-lane[0,1])<.34]
        p=[r for r in trace if abs(r['y']-lane[0,1])<.45 and abs(r['x'])<=7 and math.cos(r['yaw'])*(-1)**j>.75]
        bins={min(13,int(r['x']+7)) for r in p}
        rows.append(dict(lane=j,forward_one_metre_bins_covered=len(bins),planned_one_metre_bins=14,weed_hits=len(relevant&hits.keys()),weeds=len(relevant),traversed_x_span_m=float(np.ptp(on_lane[:,0])) if len(on_lane) else 0.))
    if failure:report['success']=False
    report.update(route_mode='staged_edges' if staged else 'full_polyline',last_edge=leg,weed_hits=len(weeds&hits.keys()),weed_count=len(weeds),crop_hits=len(crops&hits.keys()),crop_count=len(crops),
        crop_fraction=len(crops&hits.keys())/len(crops),lanes=rows,sim_s=d.time,physical_error=failure,tilt_peak_deg=max(degrees),warnings=d.warning.number.tolist(),
        seen_weeds=len(weeds.intersection(set.union(*seen.values()))),visible_target_hits=sum(n in weeds and v['visible_to_arm'] and v['planner_target']>=0 for n,v in hits.items()),
        native_target_counts={k:len(v) for k,v in targets.items()},min_low_blade_weed_distances_m={n:(float(best[i]) if np.isfinite(best[i]) else None) for i,n in enumerate(names) if n in weeds},
        waypoint_plan=goals,perception='Four rendered payload segmentation cameras; ground-truth roots only for visible plants. Native tracker and arm planners; fixed surveyed three-pass lane route.')
    (out/'score.json').write_text(json.dumps(report,indent=2))
    for name,rows in [('trace',trace),('eval_events',events)]:(out/(name+'.jsonl')).write_text(''.join(json.dumps(v)+'\n' for v in rows))
    print(report['success'],report['weed_hits'],report['crop_hits'],report['lanes'],failure,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for n in ('scene','robot','output','rhizome','host','worker-python'):ap.add_argument('--'+n,type=Path,required=True)
    ap.add_argument('--seconds',type=float,default=320)
    ap.add_argument('--staged',action='store_true');a=ap.parse_args();run(a.scene,a.robot,a.output,a.rhizome,a.host,a.worker_python,a.seconds,a.staged)
