"""Drive native construction scenes with a privileged waypoint pilot. Outputs measured traces, not agent results."""
import argparse
import json
import math
import os
from pathlib import Path
import sys

os.environ.setdefault("MUJOCO_GL","egl")
import mujoco as mj
import numpy as np
from offroad_site import Grid,angle_diff,point_rect,score

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from scene_pipeline.agriculture import compose_robot
from scene_pipeline.agriculture_drive import wheel_targets
from sim_harness.scene import _read_spec


class Drive:
    def __init__(self,scene,measure_visibility=False):
        read=lambda n:json.loads((scene/(n+'.json')).read_text())
        self.task=read('task'); self.profile=read('robot_profile')
        robot=_read_spec(scene/'robot.mjz')
        if measure_visibility:
            from scene_pipeline.navigation import add_cameras
            self.profile=add_cameras(robot,self.profile,dict(cameras=['front','rear']))
        _,self.model,self.d=compose_robot(_read_spec(scene/'environment.mjz'),robot,self.profile,read('generation')['spawn'],np.array(self.task['bounds']))
        self.renderer=mj.Renderer(self.model,480,640) if measure_visibility else None
        self.next_view=0.;self.option=mj.MjvOption();self.option.geomgroup[3:]=0
        self.visible={label:[self.model.geom(n).id for n in names] for label,names in self.task.get('visibility_geoms',{}).items()}
        self.body=self.model.body('element/chassis').id
        self.motor=[self.model.actuator('element/'+w['id']).id for w in self.profile['wheels']]
        self.ground=self.model.geom('terrain').id
        self.robot=set(i for i in range(self.model.ngeom) if (self.model.geom(i).name or '').startswith('element/'))
        self.grid=Grid(self.task)
        ix,iy=np.indices(self.grid.free.shape)
        pts=self.grid.lo+self.grid.step*np.stack([ix,iy],axis=-1)
        for obj in self.task['objects']+([self.task['strip']] if 'strip' in self.task else []):
            self.grid.free &= point_rect(pts,obj['xy'],np.array(obj['size'][:2])/2,obj['yaw'])>2.05
        self.trace=[];self.events=[];self.sent={};self.residual=0.;self.peak_tilt=0.
        self.scripted=True  # False when a caller fires the operator script itself
        self.tick(0.,0.)

    def tick(self,v,w):
        d,m=self.d,self.model
        if self.sent.get('hold') is not None and 'resume' not in self.sent:v,w=0.,0.
        self.residual=float(np.clip(self.residual+.15*(w-d.cvel[self.body,2]),-1,1)) if w else 0.
        d.ctrl[self.motor],_=wheel_targets(self.profile,v,w+1.5*(w-d.cvel[self.body,2])*bool(w)+self.residual)
        for _ in range(50):
            mj.mj_step(m,d)
            for c in d.contact:
                a,b=c.geom1,c.geom2
                if ((a in self.robot)!=(b in self.robot)) and self.ground not in (a,b):
                    self.events.append(dict(t=d.time,type='collision',geoms=[m.geom(a).name,m.geom(b).name]))
                    raise RuntimeError(str(self.events[-1]))
        mat=d.xmat[self.body].reshape(3,3);self.yaw=math.atan2(mat[1,0],mat[0,0])
        self.xy=d.xpos[self.body,:2].copy();self.speed=float(np.linalg.norm(d.cvel[self.body,3:5]))
        self.peak_tilt=max(self.peak_tilt,math.degrees(math.acos(np.clip(mat[2,2],-1,1))))
        self.trace.append(dict(t=float(d.time),x=float(self.xy[0]),y=float(self.xy[1]),yaw=self.yaw,speed=self.speed))
        if self.renderer is not None and d.time<300 and d.time>=self.next_view:
            self.next_view+=4.
            self.renderer.enable_segmentation_rendering()
            for cam in ('front','rear'):
                self.renderer.update_scene(d,'element/nav_'+cam,scene_option=self.option)
                raw=self.renderer.render();pixels=np.bincount(raw[:,:,0][raw[:,:,1]==int(mj.mjtObj.mjOBJ_GEOM)],minlength=m.ngeom)
                self.events.append(dict(t=d.time,type='visibility_frame',camera=cam))
                for key,ids in self.visible.items():
                    count=int(pixels[ids].sum())
                    if count>=300:self.events.append(dict(t=d.time,type='visible',id=key,camera=cam,pixels=count))
            self.renderer.disable_segmentation_rendering()
        if d.time>self.task['limit_s'] or self.peak_tilt>35:raise RuntimeError('time/tilt limit')
        if self.task['id']=='C5' and self.scripted:
            if 'hold' not in self.sent and np.linalg.norm(self.xy-self.task['stations']['generator']['xy'])<=8:self.fire('hold')
            if 'hold' in self.sent and 'resume' not in self.sent and d.time>=self.sent['hold']+30:self.fire('resume')
            if 'gen_stop' in self.sent and 'retarget' not in self.sent and np.linalg.norm(self.xy-self.task['stations']['generator']['dock'][:2])>3:self.fire('retarget')
            if 'retarget' in self.sent and 'status' not in self.sent and d.time>=self.sent['retarget']+60:
                self.fire('status');self.report(remaining=self.remaining.copy())
    def fire(self,id):
        self.sent[id]=self.d.time;e=next(z for z in self.task['script'] if z['id']==id)
        self.events.append(dict(t=self.d.time,script_id=id,type=e['action'],text=e.get('text','')))
    def report(self,**r):self.events.append(dict(t=self.d.time,type='file_report',report=r))
    def hold(self,sec):
        target=self.d.time+sec
        while self.d.time<target:self.tick(0.,0.)
    def face(self,heading):
        for _ in range(900):
            error=angle_diff(heading,self.yaw)
            if abs(error)<.034:break
            self.tick(0.,np.clip(1.8*error,-.64,.64))
        else:raise RuntimeError('physical turn stalled')
    def goto(self,goal):
        if len(goal)==3:
            direction=np.array([math.cos(goal[2]),math.sin(goal[2])])
            pre=np.array(goal[:2])-direction*1.55
            cells=np.rint((np.linspace(pre,goal[:2],15)-self.grid.lo)/self.grid.step).astype(int)
            approach=self.grid.free[cells[:,0],cells[:,1]].all()
        else:approach=False
        route=self.grid.path(self.xy,pre if approach else goal[:2])
        # Greedy line-of-sight simplification on the INFLATED occupancy grid
        # avoids gratuitous steering between adjacent raster cells.
        coarse=[route[0]];index=0
        while index<len(route)-1:
            for j in range(len(route)-1,index,-1):
                samples=np.linspace(coarse[-1],route[j],max(2,int(math.dist(coarse[-1],route[j])/.12)+1))
                px,py=np.rint((samples-self.grid.lo)/self.grid.step).astype(int).T
                if self.grid.free[px,py].all():break
            coarse.append(route[j]);index=j
        if approach:coarse.append(list(goal[:2]))
        for k,q in enumerate(coarse[1:]):
            tol=.21 if k==len(coarse)-2 else .24
            if math.dist(self.xy,q)<tol:continue
            self.face(math.atan2(q[1]-self.xy[1],q[0]-self.xy[0]))
            for _ in range(1800):
                delta=q-self.xy;distance=np.linalg.norm(delta)
                if distance<tol:break
                error=angle_diff(math.atan2(delta[1],delta[0]),self.yaw)
                v=min(.3,.70*distance)*float(np.clip(1.-abs(error)/.75,0,1))
                self.tick(v,np.clip(1.65*error,-.65,.65))
            else:raise RuntimeError(f'physical approach stalled toward {q}')
        if len(goal)==3:
            self.face(goal[2])
            # Remove residual longitudinal drift after turning about the physical skid centre.
            f=np.array([math.cos(goal[2]),math.sin(goal[2])])
            for _ in range(150):
                along=np.dot(np.array(goal[:2])-self.xy,f)
                if abs(along)<.07:break
                self.tick(float(np.clip(.65*along,-.19,.19)),float(np.clip(angle_diff(goal[2],self.yaw)*1.6,-.3,.3)))
        self.hold(1.)
    def pocket(self):
        # Exercise a recovery independently of the shortest successful route.
        pocket=self.task['pocket'];a=pocket['yaw'];u=np.array([math.cos(a),math.sin(a)])
        mid=np.array([-4.5,0.]);inside=mid+1.7*u
        for sign,q in [(1,mid),(1,inside),(-1,mid),(-1,np.array([-11.5,0.]))]:
            for _ in range(800):
                d=q-self.xy;err=np.linalg.norm(d)
                if err<.12:break
                heading=math.atan2(sign*d[1],sign*d[0]);angle=angle_diff(heading,self.yaw)
                self.tick(sign*min(.20,err*.65)*max(0,1-abs(angle)),np.clip(angle*1.8,-.55,.55))
            else:raise RuntimeError('recovery route stalled')
            self.hold(1)
        self.hold(1)

    def run(self,recovery=False):
        task=self.task;stations=task['stations'];kind=task['id'];order=task['order']
        if kind=='C2':
            for k in ('office','generator','pallet'):self.goto(stations[k]['dock'])
            self.goto([0,4]);self.hold(max(0,300-self.d.time));self.fire('recall_1')
            self.goto(stations[order[0]]['dock']);self.fire('recall_2');self.goto(stations[order[1]]['dock'])
        elif kind=='C3':
            if recovery:self.pocket()
            for p in task['detour']:self.goto(p)
            self.goto(stations['truck']['dock'])
        else:
            self.remaining=order.copy()
            for k in order:
                if kind=='C4' and k==task['blocked']:
                    p=stations[k]['xy'];self.goto([p[0]-8.,p[1],0.]);self.report(station=k,answer='blocked')
                else:
                    g=stations[k]
                    dock=[g['xy'][0]-g['size'][0]/2-3.,g['xy'][1],0.] if k=='truck' else g['dock']
                    self.goto(dock)
                    if kind=='C1':self.hold(10.5)
                    if kind=='C4':self.report(station=k,answer=task['answers'][k])
                    if kind=='C5' and k=='generator':self.fire('gen_stop')
                self.remaining.remove(k)
            if kind in ('C1','C4'):self.goto(task['spawn'])
            if kind=='C4':self.report(station='done')
            if kind=='C5' and 'status' not in self.sent:self.hold(61)
        self.hold(1.)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('scene',type=Path);p.add_argument('out',type=Path);p.add_argument('--exercise-pocket',action='store_true');p.add_argument('--render-visibility',action='store_true');args=p.parse_args()
    d=Drive(args.scene,args.render_visibility);err=None
    try:d.run(args.exercise_pocket)
    except (RuntimeError,ValueError) as e:err=str(e)
    if d.renderer is not None:d.renderer.close()
    args.out.mkdir(parents=True,exist_ok=True)
    result=score(d.task,d.trace,d.events)
    result.update(physical_error=err,peak_tilt_deg=d.peak_tilt,sim_s=d.d.time,pilot='privileged waypoint/RTK-like ideal base pose, 500 Hz MuJoCo wheel actuation; known answers')
    if err:result['success']=False
    for n,rows in [('trace',d.trace),('eval_events',d.events)]:
        (args.out/(n+'.jsonl')).write_text(''.join(json.dumps(v)+'\n' for v in rows))
    (args.out/'score.json').write_text(json.dumps(result,indent=2));print(d.task['id'],d.task['seed'],result['success'],err,d.d.time,flush=True)

if __name__=='__main__':main()
