"""Measure steering on the exported crop terrain through the manual console's wheel command interface."""
import argparse
import json
import math
from pathlib import Path

import mujoco as mj
import numpy as np
from scene_pipeline.agriculture import compose_robot
from scene_pipeline.agriculture_drive import wheel_targets


def check(robot,field,offset=0.):
    read=lambda x:json.loads(x.read_text())
    profile=read(robot/'robot_profile.json');manifest=read(field/'manifest.json');spawn=read(field/'generation.json')['spawn']
    spawn['position_m'][1]+=offset
    _,m,d=compose_robot(mj.MjSpec.from_zip(str(field/'environment.mjz')),mj.MjSpec.from_zip(str(robot/'robot.mjz')),
                        profile,spawn,np.array(manifest['terrain']['bounds_m']))
    body=m.body('element/chassis').id
    motors=[m.actuator('element/'+w['id']).id for w in profile['wheels']]
    steerable=profile.get("drive_model")=="ackermann"
    if steerable:
        from boom_ackermann import targets
        knuckles=[m.actuator('element/'+w['id']+'_steer').id for w in profile['wheels'] if w['id'].startswith('front')]
    mj.mj_step(m,d,nstep=500)
    def pose():
        rot=d.xmat[body].reshape(3,3)
        return [*d.xpos[body,:2],math.atan2(rot[1,0],rot[0,0])]
    records=[]
    for name,fwd,yaw,seconds in [('forward',.20,0.,10),('left',.20,.10,10),('stop_after_left',0,0,8),
                                 ('right',.20,-.10,10),('stop_after_right',0,0,8),('pivot_left',0,.10,10),
                                 ('pivot_right',0,-.10,10),('reverse',-.16,0,6),('final_stop',0,0,8)]:
        start=np.array(pose())
        if steerable:
            drive,steering=targets(profile,fwd,yaw)
            d.ctrl[motors]=drive
            d.ctrl[knuckles]=steering
        else:
            d.ctrl[motors]=wheel_targets(profile,fwd,yaw)[0]
        mj.mj_step(m,d,nstep=round(seconds/m.opt.timestep));end=np.array(pose())
        vel=np.zeros(6);mj.mj_objectVelocity(m,d,mj.mjtObj.mjOBJ_BODY,body,vel,1)
        delta=end[:2]-start[:2];h=start[2]
        records.append(dict(command=name,seconds=seconds,forward_m_s=fwd,yaw_command_rad_s=yaw,
                    displacement_m=delta.tolist(),longitudinal_m=float(delta@[math.cos(h),math.sin(h)]),
                    lateral_m=float(delta@[-math.sin(h),math.cos(h)]),
                    heading_change_deg=math.degrees(math.atan2(math.sin(end[2]-h),math.cos(end[2]-h))),
                    final_horizontal_speed_m_s=float(np.linalg.norm(vel[3:5])),final_yaw_rate_rad_s=float(vel[2])))
    by={r['command']:r for r in records}
    minimum_turn=25.
    if steerable:
        # Half the ideal no-slip rolling turn at the mechanical steering limit.
        tangent=math.tan(profile["steering_limit_rad"])
        curvature=tangent/(profile["wheelbase_m"]+profile["track_width_m"]*tangent/2)
        minimum_turn=.5*math.degrees(.20*10*curvature)
    passed=(all(by[name]['heading_change_deg']*sign>=minimum_turn for name,sign in
                   [('left',1),('right',-1)]) and
        all(by[name]['final_horizontal_speed_m_s']<.012 and abs(by[name]['final_yaw_rate_rad_s'])<.012
            for name in ['stop_after_left','stop_after_right','final_stop']) and
        by['forward']['longitudinal_m']>1.65 and abs(by['forward']['lateral_m'])<.12 and
        by['reverse']['longitudinal_m']<-.60 and not any(d.warning.number))
    centres=np.array([offset-profile['track_width_m']/2,offset+profile['track_width_m']/2]);strip=max(w['half_width_m'] for w in profile['wheels'])+.008
    swept={kind:sum(v['category']==kind and -6.5<=v['position_m'][0]<=12 and min(abs(v['position_m'][1]-centres))<=strip for v in manifest['instances'].values()) for kind in ['crop','weed']}
    pivot_usable=all(by[name]["heading_change_deg"]*sign >= 25 for name,sign in [("pivot_left",1),("pivot_right",-1)])
    report=dict(success=bool(passed),stationary_pivot_usable=pivot_usable,
                acceptance="Forward, rolling turns of both signs, reversing and stopping",records=records,warnings=list(map(int,d.warning.number)),
                terrain=str(field),track_gauge_m=profile['track_width_m'],pass_offset_y_m=offset,
                nominal_straight_track_root_overlap={k:int(v) for k,v in swept.items()},
                source='Four wheel motors and two front steering joints; measured MuJoCo body velocity/pose.' if steerable else 'Four wheel actuators and unpowered directional contact rollers; MuJoCo body velocity/pose sampled from the composed model.')
    (robot/'steering_validation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)
    if not passed:raise RuntimeError('Directional steering acceptance check failed')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('robot',type=Path);p.add_argument('field',type=Path)
    p.add_argument('--offset-y',type=float,default=0.)
    a=p.parse_args();check(a.robot,a.field,a.offset_y)
