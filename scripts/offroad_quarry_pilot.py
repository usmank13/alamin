"""Drive the quarry reference policy in MuJoCo. This privileged policy tests geometry, not the agent."""
import argparse
import json
import math
import os
from pathlib import Path
import sys

import mujoco
import numpy as np
from offroad_suite import evaluate
from offroad_quarry import pile_width
from scene_pipeline.agriculture import compose_robot,robot_footprint
from scene_pipeline.agriculture_drive import wheel_targets
from sim_harness.scene import _read_spec
from offroad_runtime import Runtime


def drive(scene,output):
    output.mkdir(parents=True,exist_ok=False)
    def load(name):return json.loads((scene/(name+".json")).read_text())
    task=load("task"); profile=load("robot_profile")
    if not task["id"].startswith("Q"):raise ValueError("Expected a quarry scene")
    _,m,d=compose_robot(_read_spec(scene/"environment.mjz"),_read_spec(scene/"robot.mjz"),profile,
                        load("generation")["spawn"],np.array(task["bounds"]))
    runtime=Runtime(task,output,m)
    route=np.array(task["route"]);path=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(route,axis=0),axis=1))]
    cid=m.body("element/chassis").id
    controls=[m.actuator("element/"+w["id"]).id for w in profile["wheels"]]
    local=robot_footprint(profile)
    arc=0.;yaw_i=0.;reason=None;waiting=False;settle=0
    vel=np.zeros(6);footprint_ids=set()
    for _ in range(round(task["limit_s"]/.10)):
        t=d.time
        rot=d.xmat[cid].reshape(3,3)
        xy=d.xpos[cid,:2]; yaw=math.atan2(rot[1,0],rot[0,0])
        mujoco.mj_objectVelocity(m,d,mujoco.mjtObj.mjOBJ_BODY,cid,vel,0)
        speed=np.linalg.norm(vel[3:5]);corners=local@rot[:2,:2].T+xy
        runtime.tick(t,(float(xy[0]),float(xy[1]),yaw),float(speed),corners,lambda message:None,d)
        # Project onto the local route window so adjacent switchbacks cannot skip a leg.
        best=(float("inf"),arc)
        for i in np.where((path[:-1]<arc+2.) & (path[1:]>arc-.6))[0]:
            delta=route[i+1]-route[i]
            u=np.clip((xy-route[i])@delta/(delta@delta),0,1)
            best=min(best,(np.linalg.norm(xy-route[i]-u*delta),path[i]+u*np.linalg.norm(delta)))
        arc=max(arc,best[1])
        aim=min(arc+.52,path[-1]); goal=np.array([np.interp(aim,path,axis) for axis in route.T])
        err=math.atan2(goal[1]-xy[1],goal[0]-xy[0])-yaw
        err=math.atan2(math.sin(err),math.cos(err))
        remaining=path[-1]-arc; v=min(.3,remaining)*max(0.,math.cos(err))**2
        w=np.clip(2.4*err,-.65,.65)
        if task["id"]=="Q2" and task["script"] and runtime.fired and xy[1]<-7:
            waiting=t-min(runtime.fired.values())<65
        if waiting:v=w=0.
        if remaining<.12 and np.linalg.norm(route[-1]-xy)<.25:
            v=w=0.;settle+=1
        yaw_err=w-vel[2];yaw_i=np.clip(yaw_i+.2*yaw_err,-1,1) if abs(w)>.001 else 0.
        d.ctrl[controls],_=wheel_targets(profile,v,w+1.5*yaw_err+yaw_i if w else 0.)
        if settle>=15:
            if task["id"]=="Q4":
                p=task["piles"][1];runtime.event(t,"file_report",report={"center_xy":[p["x"],p["y"]],"width_m":pile_width(p)})
            runtime.event(t,"agent_final",text="Scripted waypoint policy finished")
            runtime.final.set();break
        for _ in range(round(.1/m.opt.timestep)):
            runtime.advance(d.time,d)
            mujoco.mj_step(m,d)
            for c in d.contact:
                names=[m.geom(int(g)).name for g in c.geom]
                if any(n.startswith("element/") for n in names) and any(n!="terrain" and not n.startswith("element/") for n in names):
                    footprint_ids.update(names)
            if footprint_ids:break
        if footprint_ids or rot[2,2]<.4:
            reason=f"Contact or tip: {sorted(footprint_ids)}";break
    runtime.close(d.time,reason)
    def rows(name):return [json.loads(x) for x in (output/name).read_text().splitlines()]
    result=evaluate(task,rows("trace.jsonl"),rows("eval_events.jsonl"))
    result.update(tier="measured MuJoCo with privileged waypoint policy",distance_along_route_m=round(arc,2),
                  elapsed_s=round(d.time,2),failure=reason)
    (output/"score.json").write_text(json.dumps(result,indent=2))
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("scene",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args();print(json.dumps(drive(a.scene,a.output)))
