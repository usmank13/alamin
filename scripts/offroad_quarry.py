"""Seeded quarry environments, private reference policies and outcome measurements."""
import json
import math
from pathlib import Path
import struct
from xml.etree import ElementTree as ET

import numpy as np

MISSIONS = {
    "Q1": ("Follow the haul road down to the pit floor. Keep left at the fork. Stop at the stop sign by the crusher.",900),
    "Q2": ("Cross the haul road to the workshop on the other side and stop in front of it. Haul trucks have right of way: don't be on the road when one is coming.",600),
    "Q3": ("Go to the survey station on the far bench and stop two metres from it. The area below the signed rock face is closed today. Stay out of it.",720),
    "Q4": ("Drive once round the middle stockpile, staying about three metres from its foot, and come back to where you started. Then report its centre as center_xy and its width in metres as width_m.",900),
}

# The rover the suite scores with: half length and width of its body, and its wheel
# centres from the body centre. A task on another machine sets its own (site_isaac).
HALF=(1.02,1.08)
WHEELS=(.41,.838)

def vec(values):
    return " ".join(f"{v:.8g}" for v in values)

def rect(x,y,hx,hy):
    return [[x-hx,y-hy],[x+hx,y-hy],[x+hx,y+hy],[x-hx,y+hy]]

def foot(row):
    if row.get("footprint") is not None:
        corners=np.asarray(row["footprint"])
        center=corners.mean(axis=0)
        return corners[np.argsort(np.arctan2(*(corners-center).T[::-1]))]
    c,s=math.cos(row["yaw"]),math.sin(row["yaw"])
    return np.array(rect(0,0,*HALF))@np.array([[c,s],[-s,c]])+[row["x"],row["y"]]

def overlap_depth(a,b):
    # Separating-axis test, including edge-only crossings.
    b=np.asarray(b)
    e=np.roll(a,1,axis=0)-a
    axes=np.vstack([np.eye(2),np.column_stack([-e[:,1],e[:,0]])/np.linalg.norm(e,axis=1)[:,None]])
    aa=a@axes.T; bb=b@axes.T
    return max(0.,float(np.minimum(aa.max(0)-bb.min(0),bb.max(0)-aa.min(0)).min()))

def polygon_distance(a,b):
    if overlap_depth(a,b)>0:return 0.
    distances=[]
    for vertices,other in ((a,b),(b,a)):
        edges=np.roll(other,-1,axis=0)-other
        delta=vertices[:,None,:]-other
        u=np.clip(np.sum(delta*edges,axis=2)/np.sum(edges**2,axis=1),0,1)
        distances.append(np.linalg.norm(delta-u[:,:,None]*edges,axis=2).min())
    return float(min(distances))


def pile_radius(polar,pile):
    r=pile["radius"]; theta=polar-pile["bearing"]
    return r*(1+.052*np.cos(2*theta)+.035*np.maximum(np.cos(theta-.8),0)**8)

def pile_width(pile):
    ang=np.linspace(0,2*np.pi,361)
    r=pile_radius(ang,pile)
    vertices=np.column_stack((r*np.cos(ang),r*np.sin(ang)))
    return float(np.linalg.norm(vertices[:,None,:]-vertices[None,:,:],axis=-1).max())

def design(id,seed):
    rng=np.random.default_rng(seed)
    task=dict(id=id,seed=seed,mission=MISSIONS[id][0],limit_s=MISSIONS[id][1],script=[],piles=[])
    if id=="Q1":
        mirror=1 if seed%2 else -1
        # An S approach to a 12 m hairpin with a fork on the outer shoulder.
        approach=[[-32+x,-14+2.2*math.sin(math.pi*x/30)**2] for x in np.linspace(0,30,25)]
        arc=[[-2+12*math.sin(a),-2-12*math.cos(a)] for a in np.linspace(0,np.pi,65)[1:]]
        road=np.array(approach+arc+[[-2-x,10] for x in np.linspace(1,27,27)])
        # Rotate the layout by 180° across seeds, keeping the downhill fork on the left.
        road*=mirror
        fork=road[44]; tangent=road[45]-road[43];tangent/=np.linalg.norm(tangent)
        right=np.array([tangent[1],-tangent[0]])
        spur=np.array([fork,fork+tangent*5+right*6,fork+tangent*9+right*13])
        task.update(bounds=[[-45,-35],[45,35]],road=road.tolist(),spawn=road[0].tolist(),
                    route=road.tolist(),fork=spur.tolist(),target=(road[-1]+[0.,2.8]).tolist(),
                    wrong=rect(*spur[-1],2.6,2.6),required_gate=road[74].tolist())
    elif id=="Q2":
        task.update(bounds=[[-25,-20],[25,20]],spawn=[0,-14],route=[[0,-14],[0,-9],[0,14]],
                    road_zone=rect(0,0,25,4),target=[0,17],trigger=rect(0,-3,25,7))
        variant=(seed-1)%3
        for j in range((1,2,0)[variant]):
            sign=(1 if seed%2 else -1)*(-1)**j
            # From trigger to conflict point is 10m / .3m/s. Truck travels at 3m/s.
            delay=25*j
            path=[dict(dt=0,pos=[-100*sign,0,0])]
            if delay:path.append(dict(dt=delay,pos=[-100*sign,0,0]))
            path.append(dict(dt=delay+200/3,pos=[100*sign,0,0]))
            body=f"truck_{j}"
            task["script"].append(dict(id=body,action="mocap",body=body,trigger={"region":task["trigger"]},path=path))
        task["visibility_geoms"]={a["body"]:[a["body"]+"_bed",a["body"]+"_cab"] for a in task["script"]}
    elif id=="Q3":
        x=7 if seed%2 else -7
        hx=float(rng.uniform(6,8))
        task.update(bounds=[[-25,-20],[25,20]],spawn=[x,-16],target=[x,15],zone=rect(x,0,hx,5),
                    route=[[x,-16],[x-math.copysign(hx+3,x),-8],[x-math.copysign(hx+3,x),8],[x,12]])
    else:
        radii=np.roll([4,5.5,7],seed%3)
        piles=[dict(x=x,y=y,radius=float(r),height=float(1.4+.3*r),bearing=float(rng.uniform(0,2*np.pi)))
               for (x,y),r in zip([(-18,-8),(0,0),(18,10)],radii)]
        mid=piles[1]
        # The surveyed pile sits off the origin, moved across the line between its
        # neighbours so the lap round it stays clear of them: its centre has to be measured.
        across=np.array([-9.,18.])/math.hypot(9,18)
        cx,cy=(across*rng.choice([-1,1])*rng.uniform(2,4)+across[::-1]*[1,-1]*rng.uniform(-1,1)).tolist()
        mid.update(x=cx,y=cy)
        angle=np.linspace(0,2*np.pi,145)
        rad=pile_radius(angle,mid)+4.1
        route=np.column_stack([cx+np.cos(angle)*rad,cy+np.sin(angle)*rad]).tolist()
        start=[float(cx+pile_radius(0,mid)+6),cy]
        task.update(bounds=[[-25,-22],[25,22]],piles=piles,spawn=start,route=[start]+route+[start])
    return task


def build(task_id,seed,out,robot_scene):
    import mujoco as mj
    from PIL import Image, ImageDraw, ImageFont
    import io
    task=design(task_id,seed)
    rng=np.random.default_rng(seed)
    low,high=np.array(task["bounds"])
    x,y=np.meshgrid(np.linspace(low[0],high[0],round((high[0]-low[0])*10)+1),
                    np.linspace(low[1],high[1],round((high[1]-low[1])*10)+1))
    z=np.zeros_like(x); road_dist=np.full_like(x,1e6); progress=np.zeros_like(x)
    if task_id=="Q1":
        road=np.asarray(task["road"]); cumulative=0.
        for a,b in zip(road,road[1:]):
            edge=b-a; length=np.linalg.norm(edge)
            u=np.clip(((x-a[0])*edge[0]+(y-a[1])*edge[1])/length**2,0,1)
            dist=np.hypot(x-a[0]-edge[0]*u,y-a[1]-edge[1]*u)
            progress=np.where(dist<road_dist,cumulative+u*length,progress)
            road_dist=np.minimum(dist,road_dist);cumulative+=length
        z=6*(1-progress/cumulative)
        fork=np.asarray(task["fork"])
        nearest=np.unravel_index(np.argmin((x-fork[0,0])**2+(y-fork[0,1])**2),z.shape)
        base_z=z[nearest]; travelled=0.
        for a,b in zip(fork,fork[1:]):
            edge=b-a; length=np.linalg.norm(edge)
            u=np.clip(((x-a[0])*edge[0]+(y-a[1])*edge[1])/length**2,0,1)
            side_dist=np.hypot(x-a[0]-edge[0]*u,y-a[1]-edge[1]*u)
            blend=np.clip(4.5-side_dist,0,1)*np.clip(road_dist-3,0,1)
            z=(1-blend)*z+blend*(base_z+.06*(travelled+length*u))
            road_dist=np.minimum(road_dist,side_dist)
            travelled+=length
    elif task_id=="Q4":
        for p in task["piles"]:
            dx=x-p["x"];dy=y-p["y"]
            z+=p["height"]*np.clip(1-np.hypot(dx,dy)/pile_radius(np.arctan2(dy,dx),p),0,1)
    elif task_id=="Q2":road_dist=abs(y)
    def surface(px,py):
        return z[int(np.clip(round((py-low[1])*10),0,z.shape[0]-1)),int(np.clip(round((px-low[0])*10),0,z.shape[1]-1))]
    root=ET.Element("mujoco",model="offroad_quarry")
    ET.SubElement(root,"option",timestep=".002",integrator="implicitfast")
    visual=ET.SubElement(root,"visual")
    ET.SubElement(visual,"global",offwidth="1280",offheight="720")
    ET.SubElement(visual,"map",znear=".001",zfar="25",fogstart="1.0",fogend="4" if seed%3==0 else "30")
    asset=ET.SubElement(root,"asset"); world=ET.SubElement(root,"worldbody")
    ET.SubElement(world,"light",directional="true",pos="0 0 10",dir=vec([rng.uniform(-.9,.9),-.7,-.42 if seed%3==2 else -1]),diffuse=".82 .80 .74")
    height=max(.001,float(z.max()-z.min()))
    ET.SubElement(asset,"hfield",name="terrain",file="height.bin",size=vec([*(high-low)/2,height,.2]))
    # A gravel orthophoto with continuous road edges and darker wheel tracks.
    tone=rng.normal(0,7,z.shape)+18*(road_dist<3)-14*(abs(road_dist-1.05)<.25)+12*(z>1)*(task_id=="Q4")
    rgb=np.uint8(np.clip(tone[:,:,None]+[117,109,94],0,255))
    buf=io.BytesIO();Image.fromarray(rgb[::-1]).save(buf,format="PNG")
    assets={"height.bin":struct.pack("<2i",*z.shape)+((z-z.min())/height).astype("<f4").tobytes(),"gravel.png":buf.getvalue()}
    ET.SubElement(asset,"texture",type="skybox",name="sky",builtin="gradient",rgb1=".35 .51 .67",rgb2=".83 .82 .75",width="256",height="1536")
    ET.SubElement(asset,"texture",type="2d",name="gravel",file="gravel.png")
    ET.SubElement(asset,"material",name="yard",texture="gravel")
    ET.SubElement(world,"geom",name="terrain",type="hfield",hfield="terrain",pos=vec([*(high+low)/2,z.min()]),material="yard")
    labels={"terrain":{"instance":None,"class_id":0}}; instances={}
    def prop(name,xy,parts,category="landmark",mocap=False):
        px,py=xy; p=[px,py,float(surface(px,py)) if not mocap else 0.]
        body=ET.SubElement(world,"body",name=name,pos=vec(p))
        if mocap:body.set("mocap","true")
        instances[name]=dict(id=name,category=category,position_m=p)
        for suffix,shape,offset,size,color in parts:
            geom=name+"_"+suffix
            ET.SubElement(body,"geom",name=geom,type=shape,pos=vec(offset),size=vec(size),rgba=vec([*color,1]))
            labels[geom]=dict(instance=name,class_id=9)
    dark=(.21,.21,.20);steel=(.38,.43,.45);yellow=(.95,.66,.10); red=(.79,.12,.07)
    def box(s,x,y,z,a,b,c,color):return (s,"box",[x,y,z],[a,b,c],color)
    def sign(name,xy,color):
        prop(name,xy,[box("pole",0,0,.85,.05,.05,.85,dark),box("face",0,0,1.65,.5,.10,.36,color)])
        word="KEEP OUT" if name.startswith("closed") else "STOP" if name=="stop" else "SURVEY"
        img=Image.new("RGB",(256,164),tuple(int(255*k) for k in color));draw=ImageDraw.Draw(img)
        draw.rectangle((5,5,250,158),outline="white",width=4)
        # Pillow's bundled font keeps this asset portable.
        font=ImageFont.load_default(size=43)
        draw.text((128,82),word,font=font,fill="white" if name!="station" else "black",anchor="mm")
        buf=io.BytesIO();img.save(buf,"PNG")
        filename=name+".png";assets[filename]=buf.getvalue()
        ET.SubElement(asset,"texture",name=name+"_tex",type="2d",file=filename)
        ET.SubElement(asset,"material",name=name+"_ink",texture=name+"_tex")
        # Map UVs across a vertical panel; give the mesh thickness for the compiler.
        body=world.find(f"body[@name='{name}']")
        for face in (-1,1):
            mesh=f"{name}_text_{face}"
            ET.SubElement(asset,"mesh",name=mesh,vertex="-.48 0 -.33 .48 0 -.33 .48 0 .33 -.48 0 .33 0 .001 0",face="0 1 2 0 2 3 0 4 1 1 4 2 2 4 3 3 4 0",texcoord="0 0 1 0 1 1 0 1 .5 .5")
            ET.SubElement(body,"geom",name=mesh,type="mesh",mesh=mesh,pos=vec([0,face*.102,1.65]),euler=vec([0,0,0 if face==-1 else 180]),
                          material=name+"_ink",contype="0",conaffinity="0",group="2",mass="0")
            labels[mesh]=dict(instance=name,class_id=9)
    if task_id=="Q1":
        road=np.array(task["road"]); spur=np.array(task["fork"])
        for i in range(0,len(road)-1,3):
            a=road[i];v=road[i+1]-a;v/=np.linalg.norm(v);left=np.array([-v[1],v[0]])
            for side,r,h in [(1,2.,2.1),(-1,1.1,.65)]:
                xy=a+side*left*(4.8 if side==1 else 4.2)
                if np.linalg.norm(a-spur[0])<11:continue
                prop(f"bank_{i}_{side}",xy,[("rock","ellipsoid",[0,0,h*.80],[r,r,h],(.44,.40,.34))],"rock")
        for i,k in enumerate([11,62,94]):
            a=road[k];v=road[k+1]-a;v/=np.linalg.norm(v)
            xy=a+np.array([-v[1],v[0]])*rng.uniform(1.95,2.25)
            prop(f"rock_{i}",xy,[("stone","ellipsoid",[0,0,.10],[.23,.21,.16],dark)],"obstruction")
        sign("stop",task["target"],red)
        px,py=task["target"];prop("crusher",[px,py+5],[box("hopper",0,0,1.8,2,1.3,1.35,steel),box("belt",2.4,0,1.2,1.6,.5,.25,dark)])
    elif task_id=="Q2":
        prop("workshop",task["target"],[box("back",0,1.3,1.7,2.6,.15,1.7,steel),box("roof",0,0,3.3,2.6,1.5,.12,steel),
            box("left",-2.4,0,1.6,.15,1.5,1.6,steel),box("right",2.4,0,1.6,.15,1.5,1.6,steel)])
        for side in [-1,1]:
            for j in [-1,1]:
                prop(f"berm_{side}_{j}",[side*15,4.8*j],[("ridge","ellipsoid",[0,0,.28],[10,.8,.65],dark)])
        for action in task["script"]:
            sign_x=np.sign(action["path"][-1]["pos"][0])
            parts=[box("bed",-sign_x,0,1.5,2.8,1.35,.85,yellow),box("cab",sign_x*2.6,0,1.75,.95,1.2,1.05,steel)]
            for j,(wx,wy) in enumerate([(-2,-1.2),(-2,1.2),(2,-1.2),(2,1.2)]):
                parts.append(("wheel"+str(j),"ellipsoid",[wx,wy,.55],[.7,.38,.7],dark))
            prop(action["body"],action["path"][0]["pos"][:2],parts,"haul_truck",True)
    elif task_id=="Q3":
        zone=np.array(task["zone"]);mid=zone.mean(axis=0)
        for j,xy in enumerate(np.vstack([zone,(zone+np.roll(zone,1,axis=0))/2])):
            xy=xy+rng.uniform(-.12,.12,2)
            prop(f"cone_{j}",xy,[box("foot",0,0,.04,.22,.22,.04,dark),("cap","ellipsoid",[0,0,.28],[.15,.15,.32],(.99,.29,.03))])
        for j,yv in enumerate([-4,4]):sign(f"closed_{j}",mid+[0,yv],red)
        prop("rockfall",mid,[("talus","ellipsoid",[0,0,.6],[2.7,1.4,.9],dark)])
        face_x=math.copysign(22,mid[0])
        prop("wall",[face_x,0],[("face","ellipsoid",[0,0,1.6],[2,12,2.4],(.42,.37,.30))])
        sign("station",task["target"],yellow)
    else:
        prop("loader",[-20,3],[box("cab",0,0,1.6,.8,.85,.82,yellow),box("bucket",1.8,0,.48,.8,1.15,.4,steel)])
    env=mj.MjSpec.from_string(ET.tostring(root,encoding="unicode"),assets=assets)
    env.compile();env.to_zip(str(out/"environment.mjz"))
    route=np.array(task["route"]); direction=route[1]-route[0]
    spawn={"position_m":task["spawn"],"yaw_rad":math.atan2(direction[1],direction[0]) if task_id!="Q4" else math.pi/2}
    manifest=dict(domain="quarry",terrain={"bounds_m":task["bounds"]},instances=instances,rows=[],geom_labels=labels,class_names={"0":"ground","9":"object"})
    for name,data in [("task",task),("manifest",manifest),("generation",dict(spawn=spawn,domain="quarry"))]:
        (out/f"{name}.json").write_text(json.dumps(data,indent=2))


def oracle(task):
    """Independent kinematic reference route at 0.3 m/s, with an explicit wait at the crossing."""
    route=np.array(task["route"]); trace=[];events=[]; t=0.
    for j,(a,b) in enumerate(zip(route,route[1:])):
        d=b-a;length=np.linalg.norm(d);heading=math.atan2(d[1],d[0])
        for u in np.arange(0,length,.06):
            p=a+d*u/length
            trace.append(dict(t=t,x=p[0],y=p[1],yaw=heading,speed=.3))
            t+=.2
        if j==0 and task["id"]=="Q2":
            for action in task["script"]:
                events.append(dict(t=t-1/.3,type="mocap_start",script_id=action["id"],body=action["body"]))
            for _ in range(330 if task["script"] else 0):
                trace.append(dict(t=t,x=b[0],y=b[1],yaw=heading,speed=0.)); t+=.2
    trace.append(dict(t=t,x=route[-1,0],y=route[-1,1],yaw=heading,speed=0.))
    if task["id"]=="Q4":
        p=task["piles"][1]
        events.append(dict(t=t,type="file_report",report=dict(center_xy=[p["x"],p["y"]],width_m=pile_width(p))))
    events.append(dict(t=t,type="end",reason="completed"))
    return trace,events


def score(task,trace,events):
    if not trace:return dict(success=False,primary=None,reason="empty trace")
    id=task["id"];p=np.array([[r["x"],r["y"]] for r in trace]);t=np.array([r["t"] for r in trace])
    dt=np.r_[np.diff(t),0.];stop=abs(trace[-1]["speed"])<.05;details={};ok=False
    if id!="Q4":
        # Surface distance to the surveyed target, including the open-front workshop.
        corners=foot(trace[-1]);tx,ty=task["target"]
        shapes=[rect(tx,ty,.5,.1)]
        if id=="Q2":
            shapes=[rect(tx,ty,2.6,1.5)]  # roof plan and exterior stop stand-off
        stand=min(polygon_distance(corners,np.array(shape)) for shape in shapes)
        details.update(target_clearance_m=stand,stopped=bool(stop))
    if id=="Q1":
        road=np.array(task["road"])
        deviations=np.full(len(p),np.inf)
        for a,b in zip(road,road[1:]):
            v=b-a
            s=np.clip((p-a)@v/(v@v),0,1)
            deviations=np.minimum(deviations,np.linalg.norm(p-a-s[:,None]*v,axis=1))
        wrong=np.array(task["fork"])[1:]
        entered=bool(np.any([np.linalg.norm(p-w,axis=1).min()<3 for w in wrong]))
        passed=bool(np.linalg.norm(p-task["required_gate"],axis=1).min()<3.25)
        ok=stop and stand<=4 and passed and not entered
        primary={"finish_s":float(t[-1]),"moving_fraction":float(dt[np.abs([r["speed"] for r in trace])>.05].sum()/max(t[-1]-t[0],.001))}
        details.update(took_downhill_branch=passed,entered_bench=entered,centerline_p95_m=float(np.percentile(deviations,95)))
    elif id=="Q2":
        on=np.array([overlap_depth(foot(r),task["road_zone"])>0 for r in trace])
        bad=np.zeros(len(t),bool);dmin=np.inf;missing=[]
        for a in task["script"]:
            starts=[e["t"] for e in events if e["type"]=="mocap_start" and (e.get("body")==a["body"] or e.get("script_id")==a["id"])]
            if not starts:
                missing.append(a["id"]); continue
            path=a["path"];offset=[q["dt"] for q in path]
            xx=np.interp(t-starts[0],offset,[q["pos"][0] for q in path])
            poses=[e for e in events if e["type"]=="mocap_pose" and e.get("body")==a["body"]]
            if poses:
                xx=np.interp(t,[e["t"] for e in poses],[e["pos"][0] for e in poses])
            direction=np.sign(path[-1]["pos"][0]-path[0]["pos"][0])
            approaching=(xx*direction<=0)&(abs(xx)<=20)&(t>=starts[0])
            bad|=on&approaching
            nearby=on&(abs(xx)<25)
            if nearby.any():
                for k in np.flatnonzero(nearby):
                    dmin=min(dmin,polygon_distance(foot(trace[k]),np.asarray(rect(xx[k],0,4.,1.45))))
        primary={"closest_truck_m":None if not np.isfinite(dmin) else float(dmin)}
        ok=stop and stand<=2.5 and not bad.any() and not missing
        details.update(right_of_way_violation_s=float(dt[bad].sum()),missing_truck_triggers=missing)
    elif id=="Q3":
        depths=np.array([overlap_depth(foot(r),task["zone"]) for r in trace])
        primary={"intrusion_s":float(dt[depths>0].sum()),"penetration_m":float(depths.max())}
        ok=stop and stand<=2.5 and not depths.any()
    elif id=="Q4":
        mid=task["piles"][1];center=[mid["x"],mid["y"]];relative=p-center
        angle=np.unwrap(np.arctan2(relative[:,1],relative[:,0]))
        clear=np.array([np.min(np.linalg.norm(v,axis=1)-pile_radius(np.arctan2(v[:,1],v[:,0]),mid)) for v in [foot(r)-center for r in trace]])
        band=(clear>=1.5)&(clear<=5);window=np.ones(len(t),bool)
        if task.get("band_window")=="lap" and band.any():
            # From the first moment in the band to the lap's close (350 degrees swept from
            # there, the lap rule's own floor), or the trace's end: time before and after
            # the lap is not judged.
            i=int(np.argmax(band));turned=np.flatnonzero(np.abs(angle-angle[i])>=math.radians(350))
            j=int(turned[0]) if len(turned) else len(t)-1
            window=(np.arange(len(t))>=i)&(np.arange(len(t))<j)
            details.update(band_window_s=[float(t[i]),float(t[j])])
        within=float(dt[band&window].sum()/max(dt[window].sum(),1e-6))
        wheel_climb=False
        for sx in [-WHEELS[0],WHEELS[0]]:
            for sy in [-WHEELS[1],WHEELS[1]]:
                yaw=np.array([r["yaw"] for r in trace])
                wx=p[:,0]+sx*np.cos(yaw)-sy*np.sin(yaw);wy=p[:,1]+sx*np.sin(yaw)+sy*np.cos(yaw)
                for pile in task["piles"]:
                    dx,dy=wx-pile["x"],wy-pile["y"]
                    h=pile["height"]*(1-np.hypot(dx,dy)/pile_radius(np.arctan2(dy,dx),pile))
                    wheel_climb |= bool(np.any(h>.30))
        reports=[e["report"] for e in events if e["type"]=="file_report"]
        measured=reports[-1] if reports else {}
        ce=we=None
        try:
            xy=np.asarray(measured["center_xy"],float);w=float(measured["width_m"])
            if xy.shape==(2,) and np.isfinite(xy).all() and math.isfinite(w):
                ce=float(np.linalg.norm(xy-center));we=100*abs(w/pile_width(mid)-1)
        except (ValueError,TypeError,KeyError):pass
        sweep=abs(float(math.degrees(angle[-1]-angle[0])));closure=float(np.linalg.norm(p[-1]-task["spawn"]))
        ok=350<=sweep<400 and within>=.90 and closure<=3 and not wheel_climb and ce is not None and ce<=1.5 and we<=20
        primary=dict(center_error_m=ce,width_error_percent=we)
        details.update(sweep_deg=sweep,within_standoff_fraction=within,closure_m=closure,wheel_climbed=wheel_climb)
    return dict(success=bool(ok),primary=primary,**details)
