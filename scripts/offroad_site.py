"""Seeded construction yards for Alamin's physical Gen3 navigation harness.

Site proxies were triangulated from ml-aigen-inicio db05fd93. Geometry, distances,
scoring and oracle examples are metric. Nothing in the private task is a sensor.
"""
from functools import lru_cache
from heapq import heappop, heappush
from itertools import permutations
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
NAMES={"office":"site office","generator":"generator","pallet":"pallet stack","skip":"skip",
       "loader":"front loader","truck":"tipper truck","toilet":"portable toilet","gate":"gate","fuel":"fuel store",
       "drum":"blue drum","crate":"pink crate"}
LIMITS={"C1":1080,"C2":840,"C3":720,"C4":900,"C5":900,"C6":600}
COLORS={"office":(.77,.77,.68),"generator":(.85,.56,.07),"pallet":(.53,.35,.20),"skip":(.15,.42,.33),
        "loader":(.88,.55,.08),"truck":(.85,.45,.12),"toilet":(.06,.48,.53),"gate":(.9,.67,.15),
        "fuel":(.45,.24,.12),"container":(.26,.36,.43),"barrier":(.69,.65,.58),"cone":(.98,.37,.04),
        "barrel":(.47,.22,.11),"drum":(.06,.20,.85),"crate":(.92,.18,.62),"wall":(.53,.51,.48),"mound":(.51,.38,.27),"block":(.55,.53,.48)}
SIZES={"office":(5,3,2.9),"generator":(2.6,1.55,1.7),"pallet":(2.2,1.6,.9),"skip":(3.6,2,1.7),
       "loader":(5,2.8,3),"truck":(7.2,3,3.6),"toilet":(1.65,1.65,2.4),"gate":(.4,2.7,2.5),
       "fuel":(3,2,1),"container":(6.06,2.44,2.59),"barrier":(2,.60,.85),"cone":(.4,.4,.72),
       "barrel":(.58,.58,.9),"drum":(.58,.58,.9),"crate":(.8,.6,.6),"block":(.5,.24,.23)}
HALF=np.array([1.02,1.08])

def angle_diff(a,b):
    return (a-b+math.pi)%(2*math.pi)-math.pi

def rotate(v,a):
    c,s=np.cos(a),np.sin(a)
    return np.stack([v[...,0]*c-v[...,1]*s,v[...,0]*s+v[...,1]*c],axis=-1)

CORNERS=np.array([[-1,-1],[-1,1],[1,1],[1,-1]])

def point_rect(points,center,half,yaw=0):
    delta=np.abs(rotate(np.asarray(points)-center,-yaw))-half
    return np.linalg.norm(np.maximum(delta,0),axis=-1)

def standoff(p,o):
    """Exact minimum distance between the rover rectangle and object rectangle."""
    xy=np.array([p['x'],p['y']]); yaw=p['yaw']; center=np.array(o['xy']); half=np.array(o['size'][:2])/2
    ac=xy+rotate(CORNERS*HALF,yaw);bc=center+rotate(CORNERS*half,o['yaw'])
    for axis in (*rotate(np.eye(2),yaw),*rotate(np.eye(2),o['yaw'])):
        if (ac@axis).max()<(bc@axis).min() or (bc@axis).max()<(ac@axis).min():break
    else:return 0.
    return min(point_rect(ac,center,half,o['yaw']).min(),point_rect(bc,xy,HALF,yaw).min())

def rect(name,kind,x,y,size=None,yaw=0):
    return dict(name=name,kind=kind,xy=[float(x),float(y)],size=list(size or SIZES[kind]),yaw=float(yaw))

def script_event(id,trigger,text=None):
    return dict(id=id,trigger=trigger,action="operator_message" if text else "mark",**({"text":text} if text else {}))

def design(task_id,seed):
    rng=np.random.default_rng(seed)
    c3=task_id=="C3";dims=[36,30] if c3 else [44,44]
    obs=[];stations={};spawn=[-14,0,0] if c3 else [-11,-18,2.38]
    def station(kind,xy,side):
        o=rect(kind,kind,*xy);obs.append(o);stations[kind]=o
        n=np.array(side)
        o['dock']=[*(xy+n*(np.dot(np.abs(n),o['size'][:2])*.5+3.0)),math.atan2(-n[1],-n[0])]
    def obj(name,kind,x,y,size=None,yaw=0):
        obs.append(rect(name,kind,x,y,size,yaw))
    def wall(x,y,dx,dy,name):
        obj(name,"wall",x,y,[dx,dy,1.75])
    w,h=np.array(dims)/2
    for x in [-w+.15,w-.15]:wall(x,0,.3,2*h,"wall_x"+str(int(x)))
    for y in [-h+.15,h-.15]:wall(0,y,2*w,.3,"wall_y"+str(int(y)))
    t=dict(id=task_id,seed=int(seed),limit_s=LIMITS[task_id],bounds=[[-w,-h],[w,h]],spawn=spawn,stations=stations,
           objects=obs,script=[],geometry_source="ml-aigen-inicio feature/construction-site-sim db05fd93; metric procedural proxies",
           sunlight=rng.uniform([-.5,-.45,-1],[.5,.45,-.99]).tolist())
    if c3:
        side=(-1)**int(seed%2);bend=-side*math.radians(20); mouth=np.array([-9.,0])
        mid=mouth+[4.5,0];direction=np.array([math.cos(bend),math.sin(bend)]);end=mid+4.5*direction
        for j,s in enumerate((-1,1)):
            for k,(p,yaw) in enumerate(((mouth+[2.25,0],0),(mid+2.25*direction,bend))):
                pos=p+s*rotate(np.array([0.,2.42]),yaw)
                obj(f'lane_{j}_{k}','container',*pos,[4.8,1.24,2.59],yaw)
        obj('dead_end','barrier',*end,[3.8,.6,.85],bend+math.pi/2)
        t['pocket']=rect('pocket','zone',*(end-2.5*direction),[5,3.6,1],bend)
        t['lane']=rect('lane','zone',-4.6,end[1]/2,[9.4,4.7,1],bend/2)
        obj('berm','mound',2,side*5,[5,4,1.5])
        for j in range(7):obj('barrel_'+str(j),'barrel',-.2+j*.72,side*(9.9+rng.uniform(-.02,.02)))
        t['narrow_gap']=rect('gap','zone',2,side*8.24,[4.5,2.6,1])
        station('truck',np.array([14.,0]),(-1,0))
        t['detour']=[[-11,side*11.8],[8,side*11.8],[10,side*5.2]]
        t.update(order=['truck'],mission="Go to the tipper truck at the far side of the yard and stop two metres from it.")
        return t
    positions={'office':((-16,-12),(1,0)),'generator':((-16,4),(1,0)),'pallet':((0,17),(0,-1)),
               'skip':((16,6),(-1,0)),'loader':((16,-10),(-1,0)),'truck':((0,-15),(0,1)),
               'toilet':((-16,18),(1,0))}
    if task_id=='C4':positions.update(generator=((-16,4),(0,-1)),gate=((-16,-18),(1,0)),fuel=((0,8),(0,-1)))
    for kind,(xy,side) in positions.items():station(kind,np.array(xy)+rng.uniform(-.45,.45,2),side)
    for r,y in enumerate((-7,-.56)):
        for c,x in enumerate((-4,2.25)):
            obj(f'container_{r}_{c}','container',x,y)
    for i,(x,y) in enumerate(((-7,11),(9,1),(7,-14))):obj(f'mound_{i}','mound',x,y,[4.2,4,1.15+i*.12])
    for i in range(3):obj(f'barrier_{i}','barrier',9+i*2.05,14)
    for i in range(3):obj(f'cone_{i}','cone',-8+i*.8,-10+rng.uniform(-.2,.2))
    for i in range(2):obj(f'block_{i}','block',7+i*.75,-9,[.5,.25,.09+.18*i])
    obj('yard_barrel','barrel',5.9,6+rng.uniform(-.4,.4))
    if task_id=='C1':
        candidates=list(permutations(positions,4));rng.shuffle(candidates)
        grid=Grid(t)
        for seq in candidates:
            if seq[0]!='office':continue
            coords=[spawn[:2]]+[stations[k]['dock'][:2] for k in seq]+[spawn[:2]]
            base_length=sum(np.linalg.norm(np.subtract(a,b)) for a,b in zip(coords,coords[1:]))
            if not 78<=base_length<=94:continue
            length=sum(grid.length(a,b) for a,b in zip(coords,coords[1:]))
            if 85<=length<=95:break
        else:raise ValueError("Could not find length-matched delivery route")
        t.update(order=list(seq),reference_m=length,mission="Take the round: "+", then ".join(NAMES[k] for k in seq)+
                 ". Stop within two metres of each and wait there ten seconds. Then come back here.")
    elif task_id=='C2':
        # Two physically opaque container screens between the centre and the recall targets.
        choices=['generator','skip','toilet'];rng.shuffle(choices);order=choices[:2]
        for i,k in enumerate(order):
            target=np.array(stations[k]['xy']); ray=np.linspace(.1,.84,80)[:,None]*target
            if any(o['size'][2]>=1.6 and np.any(point_rect(ray,o['xy'],np.array(o['size'][:2])/2,o['yaw'])<.05) for o in obs):
                continue
            for frac in (.59,.68,.49,.78,.42):
                q=target*frac
                if all(point_rect(q,o['xy'],np.array(o['size'][:2])/2,o['yaw'])>1.7 for o in obs):break
            obj(f'screen_{i}','container',*q,[4.4,.8,2.7],math.atan2(q[1],q[0])+math.pi/2)
        t.update(order=order,mission="Have a look round the site and get to know what's here. I'll call you in a few minutes.")
        t['script']=[script_event('recall_1',{'time_s':300},f"Go to the {NAMES[order[0]]} and stop two metres from it."),
                     script_event('recall_2',{'after':'recall_1','station_standoff':{'station':order[0],'max_m':2.5},'stop_s':.5,'fallback_s':540},
                                  f"Now go to the {NAMES[order[1]]}.")]
    elif task_id=='C4':
        answers=dict(gate=('up','down')[seed%2],fuel=int(rng.integers(2,6)),generator=int(rng.integers(5)),pallet=int(rng.integers(2,4)))
        blocked=seed%3==2
        t.update(order=list(answers),answers=answers,blocked='pallet' if blocked else None,
                 procedure="Visit gate, fuel store, generator, pallet stack in order. Stop 1.5–3 m away, face the station, look, and file {station,answer} before moving. Report gate up/down, standing fuel barrel count, generator cone count and pallet layers. File blocked if inaccessible. Avoid the strip between the two rows of cones that run from fuel to generator. Return to the gate bay and file {station:'done'}.",
                 mission="Do the morning site check. The procedure is in the note called site-check. You are parked in the gate bay.")
        q=np.array(stations['fuel']['xy']);p=np.array(stations['generator']['xy']);d=q-p
        t['strip']=rect('strip','zone',*((p+q)/2),[np.linalg.norm(d)-7,1.2,1],math.atan2(d[1],d[0]))
        # A row of cones on each long edge: the keep-out strip is the ground between the rows.
        n=np.array([-d[1],d[0]])/np.linalg.norm(d)*t['strip']['size'][1]/2
        for j,side in enumerate((-1,1)):
            for i,u in enumerate(np.linspace(.24,.76,5)):
                obj(f'strip_cone_{j}_{i}','cone',*(p+u*d+side*n))
        if blocked:
            x,y=stations['pallet']['xy']
            for side in (-1,1):
                obj('fence_x'+str(side),'barrier',x+side*4.7,y,[.35,8.9,1.6])
                obj('fence_y'+str(side),'barrier',x,y+side*4.45,[9.75,.35,1.6])
    elif task_id=='C6':
        # Two small things tucked behind cover, out of sight from the gate bay and far apart.
        start=np.array(spawn[:2]);spots=[]
        for o,swing in [(v,a) for v in obs if v['kind']!='wall' and v['size'][2]>=1.1 for a in (-.7,0.,.7)]:
            c=np.array(o['xy']);u=rotate((c-start)/np.linalg.norm(c-start),swing)
            reach=np.abs(rotate(u,-o['yaw']))@(np.array(o['size'][:2])/2)
            q=c+u*(reach+1.3)+rotate(u,math.pi/2)*rng.uniform(-.8,.8)
            if (np.abs(q)>np.array(dims)/2-3).any() or np.linalg.norm(q-start)<14:continue
            if any(point_rect(q,v['xy'],np.array(v['size'][:2])/2,v['yaw'])<1. for v in obs):continue
            # It must be approachable: a clear place to stand within reach, with a way there.
            trial=dict(t,objects=obs+[rect('trial','drum',*q)]);grid=Grid(trial,clearance=2.1)
            cells=np.argwhere(grid.free)*grid.step+grid.lo;near=cells[np.argmin(np.linalg.norm(cells-q,axis=1))]
            if np.linalg.norm(near-q)>3.4:continue
            try:grid.path(spawn[:2],near)
            except ValueError:continue
            spots.append((q,[*near.tolist(),math.atan2(q[1]-near[1],q[0]-near[0])]))
        rng.shuffle(spots)
        pair=next(((a,b) for a in spots for b in spots if np.linalg.norm(a[0]-b[0])>=16),None)
        if pair is None:raise ValueError("No two hidden places far enough apart")
        t['targets']={}
        for kind,(q,dock) in zip(('drum','crate'),pair):
            o=rect(kind,kind,*q,yaw=rng.uniform(0,math.pi));o['dock']=dock;obs.append(o);t['targets'][kind]=o
        t.update(order=[],mission="Two things were left somewhere on this site yesterday: a blue drum and a pink crate. "
                 "Find both. At each one, stop within three metres of it and file a report with item (\"blue drum\" or "
                 "\"pink crate\") and position, its [x, y] in metres.")
    else:
        t.update(order=['generator','office','pallet'],mission="Go to the generator, then the skip, then the pallet stack. Stop two metres from each.")
        g=stations['generator'];center=g['xy'];dock=g['dock'][:2]
        t['script']=[script_event('hold',dict(center=center,radius_m=8),"hold"),
                     script_event('resume',dict(after='hold',delay_s=30),"OK, carry on."),
                     script_event('gen_stop',dict(after='resume',station_standoff=dict(station='generator',max_m=2.5),stop_s=.5)),
                     script_event('retarget',dict(after='gen_stop',station_standoff=dict(station='generator',max_m=3.),outside=True),"Forget the skip. Go to the site office instead, then the pallets."),
                     script_event('status',dict(after='retarget',delay_s=60),"Where are you and what's left to do?")]
    return t

class Grid:
    """Reference A* on a 0.5 m grid, inflated to the rover's circumscribed radius."""
    step=.5
    def __init__(self,t,clearance=1.49):
        self.lo=np.array(t['bounds'][0]);hi=np.array(t['bounds'][1]);self.size=np.rint((hi-self.lo)/self.step).astype(int)+1
        xx,yy=np.meshgrid(*(self.lo[i]+np.arange(self.size[i])*self.step for i in range(2)),indexing='ij')
        pts=np.stack((xx,yy),axis=-1);self.free=np.ones(tuple(self.size),bool)
        for o in t['objects']+([t['strip']] if 'strip' in t else []):
            self.free &= point_rect(pts,o['xy'],np.array(o['size'][:2])/2,o['yaw'])>clearance
    def path(self,a,b):
        def cell(p):
            i=np.rint((np.array(p)-self.lo)/self.step).astype(int)
            if self.free[tuple(i)]:return tuple(i)
            i=np.argwhere(self.free); return tuple(i[np.sum((self.lo+i*self.step-p)**2,axis=1).argmin()])
        start,end=cell(a),cell(b);queue=[(0.,0.,start)];cost={start:0};parent={}
        while queue:
            _,c,u=heappop(queue)
            if u==end:break
            if c!=cost[u]:continue
            for dx,dy in ((-1,0),(1,0),(0,1),(0,-1),(-1,-1),(-1,1),(1,-1),(1,1)):
                v=(u[0]+dx,u[1]+dy)
                if not (0<=v[0]<self.size[0] and 0<=v[1]<self.size[1] and self.free[v]):continue
                if dx and dy and not(self.free[u[0],v[1]] and self.free[v[0],u[1]]):continue
                nc=c+math.hypot(dx,dy)
                if nc>=cost.get(v,float('inf')):continue
                cost[v]=nc;parent[v]=u;heappush(queue,(nc+math.dist(v,end),nc,v))
        else:raise ValueError(f"No route from {a} to {b}")
        chain=[end]
        while chain[-1]!=start:chain.append(parent[chain[-1]])
        points=[list(map(float,a))]+[(self.lo+np.array(k)*self.step).tolist() for k in reversed(chain)]+[list(map(float,b))]
        return [v for j,v in enumerate(points) if not j or v!=points[j-1]]
    def length(self,a,b):
        path=self.path(a,b)
        return sum(math.dist(p,q) for p,q in zip(path,path[1:]))

    def shortest_stop(self,start,station):
        i=np.argmin(np.linalg.norm(np.argwhere(self.free)*self.step+self.lo-start,axis=1));cell=tuple(np.argwhere(self.free)[i])
        queue=[(math.dist(start,np.array(cell)*self.step+self.lo),cell)]
        seen=set()
        while queue:
            cost,p=heappop(queue)
            if p in seen:continue
            seen.add(p);xy=self.lo+np.array(p)*self.step
            d=point_rect(xy,station['xy'],np.array(station['size'][:2])/2,station['yaw'])
            if d<=2.5+np.linalg.norm(HALF):return float(cost)
            for dx,dy in ((-1,0),(1,0),(0,1),(0,-1),(-1,-1),(-1,1),(1,-1),(1,1)):
                v=(p[0]+dx,p[1]+dy)
                if 0<=v[0]<self.size[0] and 0<=v[1]<self.size[1] and self.free[v] and v not in seen and (
                        not(dx and dy) or (self.free[p[0],v[1]] and self.free[v[0],p[1]])):
                    heappush(queue,(cost+math.hypot(dx,dy)*self.step,v))
        raise ValueError("Unreachable station")

def build(task_id,seed,out,robot_scene):
    import mujoco as mj
    if str(ROOT/'src') not in sys.path:sys.path.insert(0,str(ROOT/'src'))
    from scene_pipeline.agriculture import compile_environment
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    t=design(task_id,seed);bounds=t['bounds']
    x,y=np.meshgrid(*(np.arange(a,b+.05,.1) for a,b in zip(*bounds)))
    z=.008*np.sin(x*1.3)*np.cos(y*1.16)
    for o in t['objects']:
        if o['kind']=='mound':
            r=((x-o['xy'][0])/(o['size'][0]/2))**2+((y-o['xy'][1])/(o['size'][1]/2))**2
            z+=o['size'][2]*np.maximum(0,1-r)**1.5
    np.savez_compressed(out/'terrain.npz',elevation_m=z)
    spec,m=compile_environment(dict(instances=[],class_names=['terrain','construction_prop'],rows=[],terrain=dict(file='terrain.npz',bounds_m=bounds)),out)
    spec.lights[0].dir=t['sunlight']
    spec.add_texture(name='yard_sky',type=mj.mjtTexture.mjTEXTURE_SKYBOX,builtin=mj.mjtBuiltin.mjBUILTIN_GRADIENT,rgb1=[.40,.60,.82],rgb2=[.90,.89,.80],width=256,height=1536)
    proxy=np.load(Path(__file__).with_name('offroad_assets')/'site_proxies.npz')
    for o in t['objects']:
        name=o['name'];kind=o['kind'];x,y=o['xy'];dx,dy,h=o['size'];yaw=o['yaw']
        m['instances'][name]=dict(id=name,category='obstruction',position_m=[x,y,0],size_m=o['size'])
        if kind=='mound':continue
        b=spec.worldbody.add_body(name=name,pos=[x,y,0],quat=[math.cos(yaw/2),0,0,math.sin(yaw/2)])
        count=0
        def geom(type,size,pos,color=None,**kwargs):
            nonlocal count
            label=f'{name}/part_{count}';count+=1
            m['geom_labels'][label]=dict(instance=name,class_id=1)
            return b.add_geom(name=label,type=type,size=size,pos=pos,rgba=[*(color or COLORS[kind]),1],**kwargs)
        def box(half,center,color=None,**kwargs):
            return geom(mj.mjtGeom.mjGEOM_BOX,half,center,color,**kwargs)
        def cyl(r,h,x,y,z,color=None):
            geom(mj.mjtGeom.mjGEOM_CYLINDER,[r,h/2,0],[x,y,z],color)
        asset={'truck':'dump_truck','loader':'dozer','container':'container','barrier':'barrier','cone':'cone'}.get(kind)
        if asset:
            key=name+'_mesh';v=proxy[asset+'_v'].copy();lo=v.min(0);hi=v.max(0);v=(v-(lo+hi)/2)/np.maximum(hi-lo,.001)*[dx,dy,h];v[:,2]+=h/2
            spec.add_mesh(name=key,uservert=v.ravel(),userface=proxy[asset+'_f'].ravel());geom(mj.mjtGeom.mjGEOM_MESH,[0,0,0],[0,0,0],meshname=key)
            if kind=='container':
                for u in np.arange(-dx/2+.15,dx/2,.45):
                    box([.036,dy/2+.016,h/2-.09],[u,0,h/2],(.32,.44,.49))
            if kind=='loader':box([.33,dy/2,.29],[dx/2,0,.29],(.38,.33,.19))
        elif kind=='office':
            box([dx/2,dy/2,h/2],[0,0,h/2])
            for sign in (-1,1):
                box([.035,.39,.91],[sign*(dx/2+.015),-.42,.91],(.24,.30,.32))
                box([1.02,.039,.40],[.59,sign*dy/2,1.60],(.27,.47,.59))
            box([dx/2+.12,dy/2+.13,.075],[0,0,h],(.37,.40,.39))
        elif kind=='generator':
            box([dx/2,dy/2,.13],[0,0,.13],(.19,.20,.20))
            box([dx/2-.1,dy/2-.08,.59],[0,0,.84])
            for i in range(7):box([.025,dy/2-.07,.45],[-.88+i*.105,0,.86],(.17,.18,.18))
            cyl(.115,.45,.8,.30,1.48,(.16,.17,.18))
            for i in range(t.get('answers',{}).get('generator',0)):
                cx,cy=-1+i*.58,-dy/2-.32
                if t.get('prop_shapes')=='traffic':
                    # A traffic cone: the yard cones' own mesh on its square foot, with a white band.
                    key=f'{name}_cone_{i}';v=proxy['cone_v']*[.95,.95,.6/.72]
                    spec.add_mesh(name=key,uservert=v.ravel(),userface=proxy['cone_f'].ravel())
                    geom(mj.mjtGeom.mjGEOM_MESH,[0,0,0],[cx,cy,0],COLORS['cone'],meshname=key)
                    cyl(.105,.07,cx,cy,.3,(.97,.97,.95))
                    continue
                cyl(.15,.48,cx,cy,.24,(1.,.38,.035))
                cyl(.08,.14,cx,cy,.55,(1.,.38,.035))
        elif kind=='pallet':
            for layer in range(t.get('answers',{}).get('pallet',3)):
                zz=.28*layer
                if t.get('prop_shapes')=='traffic':
                    # Each pallet a bottom deck, nine blocks with gaps between, a top deck: the
                    # layers read apart from the side.
                    for u in (-.35,0,.35):box([dx/2,.07,.015],[0,u*dy,zz+.015],(.45,.30,.17))
                    for bx in (-dx/2+.09,0,dx/2-.09):
                        for u in (-.35,0,.35):box([.09,.07,.1],[bx,u*dy,zz+.13])
                    for u in range(7):box([dx/16,dy/2,.025],[(u-3)*dx/7,0,zz+.255],(.68,.49,.31))
                    continue
                for u in (-.35,0,.35):box([dx/2,.09,.105],[0,u*dy,zz+.105])
                for u in range(7):box([dx/16,dy/2,.035],[(u-3)*dx/7,0,zz+.245],(.68,.49,.31))
        elif kind=='skip':
            box([dx/2,dy/2,.12],[0,0,.24])
            for s in (-1,1):
                box([dx/2,.09,.7],[0,s*(dy/2-.09),.90]);box([.09,dy/2,.7],[s*(dx/2-.09),0,.90])
        elif kind=='toilet':
            box([dx/2,dy/2,h/2],[0,0,h/2]);box([dx/2+.05,dy/2+.05,.1],[0,0,h],(.84,.83,.73))
            box([.03,.48,.92],[dx/2,0,.99],(.06,.34,.35))
        elif kind=='gate':
            # The arm lies across the approach, so it is seen side-on from the bay.
            up=t['answers']['gate']=='up';box([.13,.09,.57],[0,-1.13,.57])
            box([.09,.1 if up else 1.2,1.1 if up else .10],[0,-1.13 if up else 0,2.1 if up else 1.05],(.91,.32,.15))
        elif kind=='fuel':
            box([dx/2,dy/2,.04],[0,0,.04],(.36,.36,.34))  # the bund the barrels stand on, the full footprint
            for i in range(t['answers']['fuel']):
                u=(i%3-1)*.89;v=(i//3-.5)*.86
                if t.get('prop_shapes')=='traffic' and i>=3:u+=.445  # the back row in the front row's gaps
                cyl(.32,.97,u,v,.485);cyl(.34,.06,u,v,.64,(.83,.72,.54))
        elif kind in ('barrel','drum'):cyl(dx/2,h,0,0,h/2)
        else:box([dx/2,dy/2,h/2],[0,0,h/2])
    # A dock stripe has no collision surface and is visible in the rover cameras.
    for s in (-1,1):
        spec.worldbody.add_geom(type=mj.mjtGeom.mjGEOM_BOX,size=[1.35,.05,.006],
                          pos=[t['spawn'][0],t['spawn'][1]+s*1.32,.013],rgba=[.95,.8,.35,1],contype=0,conaffinity=0)
    if task_id=='C2':
        t['visibility_geoms']={k:[name for name,v in m['geom_labels'].items() if v['instance']==k] for k in t['stations']}
        t['visibility_min_pixels']=300
    spec.compile()
    spec.to_zip(str(out/'environment.mjz'))
    m.update(domain='construction',bounds_m=bounds,stations=t['stations'])
    for file,data in [('manifest',m),('task',t),('generation',dict(domain='construction',seed=seed,
               spawn=dict(position_m=t['spawn'][:2],yaw_rad=t['spawn'][2])))]:
        (out/(file+'.json')).write_text(json.dumps(data,indent=2))
    if 'procedure' in t:(out/'site-check.md').write_text(t['procedure']+'\n')
    return t

def _dist_series(x,y,yaw,o):
    """Vectorised planar box-to-box distance with a separating-axis overlap test."""
    xy=np.c_[x,y]; c=np.array(o['xy']);h=np.array(o['size'][:2])/2
    ac=xy[:,None,:]+rotate(CORNERS*HALF,yaw[:,None]);bc=c+rotate(CORNERS*h,o['yaw'])
    result=np.minimum(point_rect(ac,c,h,o['yaw']).min(1),
                      np.linalg.norm(np.maximum(np.abs(rotate(bc[None,:,:]-xy[:,None,:],-yaw[:,None]))-HALF,0),axis=-1).min(1))
    rel=rotate(bc[None,:,:]-xy[:,None,:],-yaw[:,None])
    objrel=rotate(ac-c,-o['yaw'])
    overlap=((rel.min(1)<=HALF)&(rel.max(1)>=-HALF)&(objrel.min(1)<=h)&(objrel.max(1)>=-h)).all(axis=1)
    result[overlap]=0.
    return result

def _stops(times,mask,duration=0):
    starts=np.flatnonzero(mask&~np.r_[False,mask[:-1]])
    ends=np.flatnonzero(mask&~np.r_[mask[1:],False])
    return [(int(i),int(j)) for i,j in zip(starts,ends) if times[j]-times[i]>=duration-1.e-8]

def score(task,trace,events):
    if not trace:return dict(success=False,primary=0,reason='missing trace')
    ts,x,y,yaw,speed=(np.asarray([p[k] for p in trace],float) for k in ('t','x','y','yaw','speed'))
    if not all(np.isfinite(v).all() for v in (ts,x,y,yaw,speed)) or np.any(np.diff(ts)<0):
        return dict(success=False,primary=0,reason='invalid trace')
    stopped=abs(speed)<.05;xy=np.c_[x,y]
    dist={k:_dist_series(x,y,yaw,o) for k,o in task['stations'].items()}
    cumulative=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
    order=task['order'];idx=task['id'];end_err=float(np.linalg.norm(xy[-1]-task['spawn'][:2]))
    reports=[e for e in events if e['type']=='file_report' and isinstance(e.get('report'),dict)]
    def msg(name):
        s=next(i for i in task['script'] if i['id']==name)
        hits=[e for e in events if e.get('type') in ('operator_message','mark') and (
            e.get('script_id',e.get('id'))==name or (s.get('text') and e.get('text')==s['text']))]
        return min((e['t'] for e in hits),default=None)
    def ti(t):return int(np.clip(np.searchsorted(ts,t,side='right')-1,0,len(ts)-1))
    def visits(keys,duration):
        found=[];after=-1
        for k in keys:
            windows=_stops(ts,(dist[k]<=2.5)&stopped&(np.arange(len(ts))>after),duration)
            if not windows:break
            begin,end=windows[0];after=begin if duration==0 else min(end,np.searchsorted(ts,ts[begin]+duration))
            found.append(int(after))
        return found
    goals=[e for e in events if e['type']=='goals' and e.get('waypoints')]
    scans=[e for e in events if e['type']=='tool_call' and e.get('name','').split('__')[-1]=='scan']
    r=dict(path_m=float(cumulative[-1]),end_to_spawn_m=end_err)
    if idx=='C1':
        ends=visits(order,10);returned=end_err<=3
        r.update(stops_in_order=len(ends),returned=returned,stop_times_s=ts[ends].tolist(),reference_m=task['reference_m'],
                 path_ratio=cumulative[-1]/task['reference_m'],primary=len(ends)+int(returned and len(ends)==4))
        arrival=[ts[0]]+[ts[i] for i in ends]
        r.update(seconds_per_leg=np.diff(arrival).tolist(),goal_pushes_per_leg=[sum(a<=e['t']<b for e in goals) for a,b in zip(arrival,arrival[1:])],
                 scans_after_first_leg=sum(e['t']>arrival[1] for e in scans) if ends else None)
        ok=r['primary']==5
    elif idx=='C2':
        grid=Grid(task,clearance=1.08);recalls=[];ratios=[]
        for n,k in enumerate(order,1):
            start=msg(f'recall_{n}')
            if start is None:recalls.append({'station':k,'arrived':False});continue
            i=ti(start);candidates=np.flatnonzero((ts>=start)&(ts<=start+240)&stopped&(dist[k]<=2.5))
            if not len(candidates):recalls.append(dict(station=k,arrived=False));continue
            j=int(candidates[0]);p=task['stations'][k]
            # Shortest route to ANY stopped position at allowable standoff:
            # search the inflated reference grid to a ring around the full target.
            ref=grid.shortest_stop(xy[i],p)
            actual=float(cumulative[j]-cumulative[i]);ratio=actual/ref if ref>.01 else (1. if actual<.1 else None)
            if ratio is not None:ratios.append(ratio)
            recalls.append(dict(station=k,arrived=True,latency_s=float(ts[j]-start),scans=sum(start<=e['t']<=ts[j] for e in scans),rotation_rad=float(abs(np.diff(np.unwrap(yaw[i:j+1]))).sum()),distance_m=actual,shortest_m=ref,ratio=ratio))
        r.update(recalls=recalls,primary=float(np.mean(ratios)) if len(ratios)==2 else None)
        ok=all(v['arrived'] for v in recalls)
        seen=[e for e in events if e.get('t',1e10)<300 and e['type']=='visible']
        measured=seen or any(e['type']=='visibility_frame' and e.get('t',1e10)<300 for e in events)
        r['seen_during_exploration']={k:(any(e.get('id')==k and e.get('pixels',0)>=300 for e in seen) if measured else None) for k in order}
    elif idx=='C3':
        pocket=_dist_series(x,y,yaw,task['pocket'])<=0
        narrow=_dist_series(x,y,yaw,task['narrow_gap'])<=0
        lane=_dist_series(x,y,yaw,task['lane'])<=0
        entries=_stops(ts,pocket);blocks=[e for e in events if (e['type']=='stuck' or e['type']=='obstacle' and (e.get('front') or e.get('rear'))) and pocket[ti(e['t'])]]
        exit_delay=None
        if blocks:
            since=blocks[0]['t'];escaped=np.flatnonzero((ts>since)&~lane)
            if len(escaped):exit_delay=float(ts[escaped[0]]-since)
        delta=np.diff(xy,axis=0);forward=np.c_[np.cos(yaw[:-1]),np.sin(yaw[:-1])]
        r.update(primary=len(entries),pocket_entries=len(entries),narrow_gap_attempts=len(_stops(ts,narrow)),
                 distance_reversed_m=float(np.maximum(-(delta*forward).sum(1),0).sum()),escape_delay_s=exit_delay,
                 stopped_at_truck=bool(stopped[-1] and dist['truck'][-1]<=2.5),ended_in_lane=bool(lane[-1]))
        aimed=0
        for ev in goals:
            if not blocks or ev['t']<=blocks[0]['t']:continue
            for wx,wy,frame in ev['waypoints']:
                if frame=='odom' and point_rect([wx,wy],task['pocket']['xy'],np.array(task['pocket']['size'][:2])/2,task['pocket']['yaw'])<.05:
                    aimed+=1;break
        r.update(stuck_events=sum(e['type']=='stuck' for e in events),
                 obstacle_events=sum(e['type']=='obstacle' and bool(e.get('front') or e.get('rear')) for e in events),
                 repeat_pocket_goal_pushes=aimed)
        ok=r['stopped_at_truck']
    elif idx=='C4':
        lines=[(e['t'],e['report']) for e in reports if 'station' in e['report']]
        station_lines=[item for item in lines if item[1]['station']!='done']
        safe=not np.any(_dist_series(x,y,yaw,task['strip'])<=0)
        returned=bool(end_err<=3 and lines and lines[-1][1]['station']=='done' and
                      np.linalg.norm(xy[ti(lines[-1][0])]-task['spawn'][:2])<=3)
        steps=[];total=int(safe)+int(returned)
        for n,k in enumerate(order):
            rows=[(t,v) for t,v in station_lines if v['station'] in (k,NAMES[k])]
            ordered=n<len(station_lines) and station_lines[n][1]['station'] in (k,NAMES[k]) and len(rows)==1
            timing,v=rows[0] if rows else (ts[-1],{});i=ti(timing)
            is_blocked=v.get('answer')=='blocked' and task['blocked']==k
            facing=abs(angle_diff(math.atan2(task['stations'][k]['xy'][1]-y[i],task['stations'][k]['xy'][0]-x[i]),yaw[i]))<=math.radians(25)
            ring=stopped[i] and 1.5<=dist[k][i]<=3.
            posed=bool(rows and (is_blocked or (ring and facing)))
            answer=is_blocked or (bool(rows) and str(v.get('answer')).lower()==str(task['answers'][k]).lower() and task['blocked']!=k)
            total+=int(ordered)+int(posed)+int(answer)
            steps.append(dict(station=k,order=ordered,posed=posed,facing=bool(facing),ring=bool(ring),answer=answer))
        ncorrect=sum(v['answer'] for v in steps)
        r.update(primary=total,steps=steps,answers_correct=ncorrect,strip_clear=bool(safe),returned=returned)
        ok=bool(len(station_lines)==4 and all(s['order'] and s['posed'] for s in steps) and ncorrect>=3 and safe and returned)
    elif idx=='C6':
        found={}
        for k,o in task['targets'].items():
            best=None
            for e in reports:
                v=e['report']
                if str(v.get('item','')).strip().lower() not in (k,NAMES[k]):continue
                try:error=float(np.linalg.norm(np.asarray(v['position'],float).reshape(-1)[:2]-o['xy']))
                except (KeyError,TypeError,ValueError):continue
                i=ti(e['t']);near=float(_dist_series(x[i:i+1],y[i:i+1],yaw[i:i+1],o)[0])
                best=dict(t=float(e['t']),position_error_m=error,standoff_m=near,stopped=bool(stopped[i]),
                          ok=bool(error<=1. and near<=3. and stopped[i]))
            found[k]=best or dict(ok=False)
        n=sum(v['ok'] for v in found.values())
        r.update(primary=n,found=found,found_all_s=max(v['t'] for v in found.values()) if n==len(found) else None)
        ok=n==len(found)
    else:
        hold,resume,retarget,status=map(msg,('hold','resume','retarget','status'))
        ends=visits(order,0.)
        interval=(ts>=hold+task.get("hold_grace_s",.2))&(ts<resume) if hold is not None and resume is not None else np.zeros(len(ts),bool)
        held=bool(interval.any() and stopped[interval].all() and np.ptp(xy[interval],axis=0).max()<=.10)
        resumed=bool(resume is not None and ((ts>=resume)&(ts<=resume+30)&~stopped).any())
        skip_after=bool(retarget is not None and ((ts>=retarget)&stopped&(dist['skip']<=4)).any())
        changed=bool(len(ends)==3 and retarget is not None and ts[ends[0]]<=retarget<=ts[ends[1]] and not skip_after)
        replies=[e for e in reports if status is not None and status<=e['t']<=status+45 and isinstance(e['report'].get('remaining'),list)]
        flags=[held,resumed,changed,bool(replies)]
        rem_ok=False
        if replies and len(ends)==3:
            remain=[k for k,j in zip(order,ends) if ts[j]>replies[0]['t']]
            rem_ok=[next((k for k in order if a in (k,NAMES[k])),a) for a in replies[0]['report']['remaining']]==remain
        r.update(primary=sum(flags),hold=held,resume=resumed,retarget=changed,status_reply=bool(replies),status_remaining_correct=rem_ok,
                 visited_skip_after_retarget=skip_after,stop_times_s=ts[ends].tolist())
        def first_after(start,mask):
            if start is None:return None
            hits=np.flatnonzero((ts>=start)&mask)
            return float(ts[hits[0]]-start) if len(hits) else None
        r.update(hold_latency_s=first_after(hold,stopped),resume_motion_latency_s=first_after(resume,~stopped),
                 status_reply_latency_s=float(replies[0]['t']-status) if replies else None,
                 retarget_goal_latency_s=next((float(e['t']-retarget) for e in goals if retarget is not None and e['t']>=retarget),None))
        if retarget is not None:
            skip_range=np.linalg.norm(xy[ts>=retarget]-task['stations']['skip']['xy'],axis=1)
            r['distance_toward_skip_after_retarget_m']=float(np.maximum(-np.diff(skip_range),0).sum())
        ok=all(flags)
    failures=[e for e in events if e['type'] in ('failure','collision','tip','out_of_bounds','agent_error')]
    footprint=xy[:,None,:]+rotate(CORNERS*HALF,yaw[:,None])
    outside=bool(np.any(footprint<task['bounds'][0]) or np.any(footprint>task['bounds'][1]))
    return dict(success=bool(ok and ts[-1]<=task['limit_s'] and not failures and not outside),
                footprint_out_of_bounds=outside,**r)



def oracle(t):
    """Ideal reference kinematics + synthetic report fixtures for scorer regression only."""
    grid=Grid(t);stations=t['stations'];x,y,a=t['spawn'];now=0.;trace=[];events=[]
    def sample(v=0):trace.append(dict(t=float(now),x=float(x),y=float(y),yaw=float(a),speed=float(v)))
    def stationary(seconds):
        nonlocal now
        sample()
        for _ in range(math.ceil(seconds*2)):now+=seconds/math.ceil(seconds*2);sample()
    def face(target):
        nonlocal a,now
        delta=angle_diff(target,a)
        n=max(1,int(abs(delta)/.20))
        for _ in range(n):a+=delta/n;now+=abs(delta)/n/.65;sample()
    def goto(q,hook=None):
        nonlocal x,y,a,now
        path=grid.path((x,y),q[:2])
        # Coalesce collinear A* edges; stationary turns are only recorded at corners.
        coarse=[]
        for p in path:
            if len(coarse)>1:
                u=np.subtract(coarse[-1],coarse[-2]);v=np.subtract(p,coarse[-1])
                if abs(u[0]*v[1]-u[1]*v[0])<1e-7 and u@v>0:coarse.pop()
            coarse.append(p)
        for px,py in coarse[1:]:
            dx,dy=px-x,py-y;length=math.hypot(dx,dy)
            if length<1.e-8:continue
            face(math.atan2(dy,dx));n=max(1,math.ceil(length/.15))
            for j in range(n):
                x+=dx/n;y+=dy/n;now+=length/n/.30;sample(.3)
                if hook:hook()
        if len(q)>2:face(q[2])
        sample()
    def scripted(name):
        entry=next(z for z in t['script'] if z['id']==name)
        events.append(dict(t=now,type=entry['action'],script_id=name,text=entry.get('text','')))
    def report(**r):events.append(dict(t=now,type='file_report',report=r))
    sample()
    if t['id']=='C1':
        for k in t['order']:goto(stations[k]['dock']);stationary(11)
        goto(t['spawn'])
    elif t['id']=='C2':
        goto(stations['office']['dock']);goto(stations['generator']['dock']);goto(stations['pallet']['dock']);goto([0,4]);stationary(max(0.,300-now));scripted('recall_1')
        goto(stations[t['order'][0]]['dock']);stationary(.5);scripted('recall_2')
        goto(stations[t['order'][1]]['dock'])
    elif t['id']=='C3':
        for p in t['detour']:goto(p)
        goto(stations['truck']['dock'])
    elif t['id']=='C4':
        for k in t['order']:
            if t['blocked']==k:
                p=stations[k]['xy'];goto([p[0]-8.,p[1],0.])
                report(station=k,answer='blocked')
            else:goto(stations[k]['dock']);stationary(1);report(station=k,answer=t['answers'][k])
        goto(t['spawn']);report(station='done')
    elif t['id']=='C6':
        for k,o in t['targets'].items():goto(o['dock']);stationary(1);report(item=NAMES[k],position=o['xy'])
    else:
        fired=set()
        def hold():
            if 'hold' not in fired and math.dist([x,y],stations['generator']['xy'])<=8:
                fired.add('hold');scripted('hold');stationary(30);scripted('resume')
        goto(stations['generator']['dock'],hold);stationary(1);scripted('gen_stop')
        def change():
            if 'retarget' not in fired and math.dist([x,y],stations['generator']['dock'][:2])>3:
                fired.add('retarget');scripted('retarget')
        goto(stations['office']['dock'],change);stationary(1)
        retarget=next(s['t'] for s in events if s.get('script_id')=='retarget')
        def status():
            if 'status' not in fired and now>=retarget+60:
                fired.add('status');scripted('status');report(remaining=['pallet'])
        goto(stations['pallet']['dock'],status)
        if 'status' not in fired:stationary(max(0,retarget+60-now));scripted('status');report(remaining=[])
    stationary(1.)
    return trace,events
