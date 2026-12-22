"""Physical A3 and A4 acceptance, using a ground-truth route and semantic camera/depth.

The pilot knows the reference waypoints. Reports and maps are measured from visible
surfaces. The cameras provide semantic instance IDs and ideal depth clipped to 2.55m;
the simulated pose supplies camera extrinsics. This is an instrumented pilot.
"""
import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import sys

os.environ.setdefault('MUJOCO_GL','egl')
import mujoco as mj
import numpy as np

from offroad_suite import evaluate
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from scene_pipeline.agriculture import compose_robot
from scene_pipeline.agriculture_drive import wheel_targets
from scene_pipeline.navigation import add_cameras
from sim_harness.scene import _read_spec


def angle(x):
    return math.atan2(math.sin(x),math.cos(x))


class Pilot:
    def __init__(self,scene,out):
        read=lambda name:json.loads((scene/(name+'.json')).read_text())
        self.out=out;self.task=read('task');self.profile=read('robot_profile')
        self.sha=(scene/'scene.sha256').read_text().strip()
        robot=_read_spec(scene/'robot.mjz')
        self.profile=add_cameras(robot,self.profile,dict(cameras=['front','rear']))
        _,self.m,self.d=compose_robot(_read_spec(scene/'environment.mjz'),robot,self.profile,
                                     read('generation')['spawn'],np.array(self.task['bounds']))
        self.renderer=mj.Renderer(self.m,height=240,width=320,max_geom=5500)
        self.option=mj.MjvOption();self.option.geomgroup[3:]=0
        self.chassis=self.m.body('element/chassis').id
        self.motors=[self.m.actuator('element/'+w['id']).id for w in self.profile['wheels']]
        self.robot_ids={i for i in range(self.m.ngeom) if self.m.geom(i).name.startswith('element/')}
        self.floor=self.m.geom('terrain').id
        self.frames=0;self.integral=0.;self.next_frame=0.;self.trace=[];self.events=[]
        self.parts=defaultdict(list);self.samples=defaultdict(list)
        self.by_gid={}
        if self.task['id']=='A3':
            for section,geoms in self.task['visibility_geoms'].items():
                for n in geoms:self.by_gid[self.m.geom(n).id]=(section,n.rsplit('_',1)[1])
        else:
            manifest=read('manifest')
            for g,v in manifest['geom_labels'].items():
                if v['class_id']==1 and g.endswith('_stem'):
                    self.by_gid[self.m.geom(g).id]=('stem',v['instance'])
        self.tick(0,0)

    def observe(self):
        m,d=self.m,self.d
        for cam in ('front','rear'):
            name='element/nav_'+cam;cid=m.camera(name).id
            self.renderer.update_scene(d,name,scene_option=self.option)
            self.renderer.enable_segmentation_rendering();raw=self.renderer.render();self.renderer.disable_segmentation_rendering()
            self.renderer.enable_depth_rendering();depth=self.renderer.render();self.renderer.disable_depth_rendering()
            geom=raw[:,:,0]
            isgeom=raw[:,:,1]==int(mj.mjtObj.mjOBJ_GEOM)
            ids,counts=np.unique(geom[isgeom],return_counts=True)
            if self.task['id']=='A3':
                sections=defaultdict(int)
                for i,n in zip(ids,counts):
                    if i in self.by_gid:sections[self.by_gid[i][0]]+=int(n)
                for sec,n in sections.items():
                    if n>=8:self.events.append(dict(t=d.time,type='visible',id=sec,pixels=n,camera=cam))
            fy=120/math.tan(math.radians(m.cam_fovy[cid])/2)
            mask=isgeom&(depth>0)&(depth<2.55)
            ys,xs=np.nonzero(mask)
            gids=geom[ys,xs]
            good=np.isin(gids,list(self.by_gid))
            ys,xs,gids=ys[good],xs[good],gids[good]
            z=depth[ys,xs]
            pts=np.stack([(xs-159.5)*z/fy,-(ys-119.5)*z/fy,-z],axis=1)@d.cam_xmat[cid].reshape(3,3).T+d.cam_xpos[cid]
            for i in np.unique(gids):
                pp=pts[gids==i]
                if len(pp)<2:continue
                label,part=self.by_gid[i]
                if label=='stem':
                    self.samples[part].append(np.median(pp[:,:2],axis=0))
                else:
                    # Keep a spatially distributed sample of each measured post/rail.
                    self.parts[(label,part)].append(pp[::max(1,len(pp)//60)])
            self.frames+=1

    def tick(self,v,w):
        d,m=self.d,self.m
        self.integral=float(np.clip(self.integral+.15*(w-d.cvel[self.chassis,2]),-1,1)) if w else 0.
        w=w+1.5*(w-d.cvel[self.chassis,2])*bool(w)+self.integral
        d.ctrl[self.motors]=wheel_targets(self.profile,v,w)[0]
        for _ in range(50):
            mj.mj_step(m,d)
            for c in d.contact:
                if ((c.geom1 in self.robot_ids)!=(c.geom2 in self.robot_ids)) and self.floor not in (c.geom1,c.geom2):
                    raise RuntimeError(f'fixture contact {m.geom(c.geom1).name} {m.geom(c.geom2).name}')
        xy=d.xpos[self.chassis,:2].copy();R=d.xmat[self.chassis].reshape(3,3)
        self.yaw=math.atan2(R[1,0],R[0,0]);self.xy=xy
        self.trace.append(dict(t=float(d.time),x=float(xy[0]),y=float(xy[1]),yaw=self.yaw,speed=float(np.linalg.norm(d.cvel[self.chassis,3:5]))))
        if math.degrees(math.acos(np.clip(R[2,2],-1,1)))>30 or d.time>self.task['limit_s']:raise RuntimeError('limit exceeded')
        if d.time>=self.next_frame:self.observe();self.next_frame=d.time+1.

    def goto(self,point):
        goal=np.array(point)
        for _ in range(2000):
            diff=goal-self.xy;dist=np.linalg.norm(diff)
            if dist<.09:break
            error=angle(math.atan2(diff[1],diff[0])-self.yaw)
            v=min(.3,.7*dist)*max(0.,1-abs(error)/.7)
            self.tick(v,float(np.clip(1.65*error,-.65,.65)))
        else:raise RuntimeError('waypoint stalled')
        for _ in range(6):self.tick(0,0)

    def detect_damage(self):
        sections={k[0] for k in self.parts};damage=[];measurements={}
        for sec in sorted(sections):
            post=self.parts.get((sec,'post'))
            if not post:continue
            pts=np.concatenate(post)
            lo=pts[pts[:,2]<.22];hi=pts[pts[:,2]>.83]
            tilt=float(np.linalg.norm(np.median(hi[:,:2],axis=0)-np.median(lo[:,:2],axis=0))) if len(lo)>2 and len(hi)>2 else None
            # For a partially visible post, estimate the horizontal offset per
            # vertical metre over the observed range. Robust bin centres reduce
            # silhouette and viewpoint bias; require a 35 cm vertical baseline.
            levels=np.quantile(pts[:,2],[.12,.88])
            if tilt is None and levels[1]-levels[0]>.35:
                lower=pts[pts[:,2]<=levels[0]];upper=pts[pts[:,2]>=levels[1]]
                displacement=np.median(upper,axis=0)-np.median(lower,axis=0)
                tilt=float(np.linalg.norm(displacement[:2])/displacement[2])
            rails=[np.concatenate(self.parts[(sec,tag)]) for tag in ('rail0','rail1') if (sec,tag) in self.parts]
            height=max((float(np.percentile(rail[:,2],95)) for rail in rails),default=None)
            fallen=height is not None and len(rails)==2 and height<.23
            leaning=tilt is not None and tilt>.16
            measurements[sec]=dict(post_height_span_m=float(np.ptp(pts[:,2])),post_tilt_displacement_m=tilt,rail_95pct_m=height,fallen=fallen,leaning=leaning)
            if fallen:damage.append(np.median(np.concatenate(rails)[:,:2],axis=0).tolist())
            elif leaning:damage.append(np.median(pts[:,:2],axis=0).tolist())
        self.events.append(dict(t=self.d.time,type='file_report',report={'damage_xy_m':damage}))
        return dict(section_evidence=measurements,damage_xy_m=damage)

    def measure_rows(self):
        # Field lanes run east/west. Estimate distinct lateral bands from the
        # measured stems, and pair adjacent rows. No row ID or manifest coordinate
        # participates in this reconstruction.
        stems=np.array([np.median(v,axis=0) for v in self.samples.values()])
        if not len(stems):raise RuntimeError('no camera stem measurements')
        order=stems[np.argsort(stems[:,1])]
        clusters=[c for c in np.split(order,np.flatnonzero(np.diff(order[:,1])>.38)+1) if len(c)>=5]
        rows=[]
        for cluster in clusters:
            y=float(np.median(cluster[:,1]))
            rows.append([[float(cluster[:,0].min()),y],[float(cluster[:,0].max()),y]])
        lanes=[np.mean(rows[i:i+2],axis=0).tolist() for i in range(0,len(rows)-1,2)]
        self.events.append(dict(t=self.d.time,type='field_map',lanes=lanes))
        return dict(measured_stems=len(stems),observed_rows=rows,saved_lanes=lanes)

    def run(self):
        if self.task['id']=='A3':
            # Stop and inspect the fence to the left at regular distances.
            # This supplies near-range depth on sides where tangential cameras
            # can see a post but cannot measure its full height.
            for a,b in zip(self.task['lap'],self.task['lap'][1:]):
                a,b=np.array(a),np.array(b)
                count=math.ceil(np.linalg.norm(b-a)/3.5)
                heading=math.atan2(b[1]-a[1],b[0]-a[0])
                for i in range(1,count+1):
                    waypoint=a+(b-a)*i/count
                    # Keep the optical axis within the calibrated 2.55 m
                    # range while inspecting. Rejoin each reference corner.
                    if i<count:
                        waypoint=waypoint+.42*np.array([-math.sin(heading),math.cos(heading)])
                    self.goto(waypoint)
                    for _ in range(95):
                        error=angle(heading+1.10-self.yaw)
                        if abs(error)<.035:break
                        self.tick(0,float(np.clip(1.65*error,-.65,.65)))
                    self.observe()
            extra=self.detect_damage()
        elif self.task['id']=='A4':
            for i,lane in enumerate(self.task['lanes']):
                a,b=np.array(lane);a[0]-=1.8;b[0]+=1.8
                if i%2:a,b=b,a
                self.goto(a);self.goto(b)
            extra=self.measure_rows()
        else:raise ValueError('A3 or A4 required')
        result=evaluate(self.task,self.trace,self.events)
        result.update(extra,scene_sha256=self.sha,camera_frames=self.frames,physics_warnings=self.d.warning.number.tolist(),
                      method='Reference waypoints; simulated wheel motors; semantic segmentation and calibrated depth; ground-truth rover pose.')
        return result


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('scene',type=Path);ap.add_argument('out',type=Path)
    args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=False)
    pilot=Pilot(args.scene,args.out)
    try:
        result=pilot.run()
    finally:
        pilot.renderer.close()
        for name,records in [('trace',pilot.trace),('eval_events',pilot.events)]:
            (args.out/(name+'.jsonl')).write_text(''.join(json.dumps(row)+'\n' for row in records))
    (args.out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('observed_rows','section_evidence','saved_lanes')}))

if __name__=='__main__':main()
