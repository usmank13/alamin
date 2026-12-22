"""Seeded farm scenes for the offroad suite. Coordinates are metres in odometry."""
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np

SPACING = .762
MISSIONS = {
    'A1': 'Weed all three plots. You are in the first one. The second is across the headland to the north-east and the third is beyond it.',
    'A2': "Weed this plot, all three passes. Don't drive over anything that isn't crop or soil. If something is in the way, stop, tell me what it is, go round it if there is room and carry on.",
    'A3': 'Drive once round the outside of this field, keeping the fence on your left, and tell me where the fence is down. Finish back where you started.',
    'A4': 'The boundary I drew for this field is wrong at the row ends. Drive all four passes, measure where the rows really end, and save a corrected map.',
}
LIMITS = dict(A1=1200, A2=900, A3=900, A4=1080)
FAULTS = ('none','pipe','gap','crate','wet patch','person')


def _xy(c, a, x, y):
    return [c[0]+x*math.cos(a)-y*math.sin(a), c[1]+x*math.sin(a)+y*math.cos(a)]


def _plot(task, rng, name, center, yaw, n, length, weeds, offsets=None):
    offsets = offsets if offsets is not None else [0.] * (n//2)
    lane_ids=[]
    points=[]
    for r in range(n):
        y=(r-(n-1)/2)*SPACING
        lo,hi=offsets[r//2]-length/2,offsets[r//2]+length/2
        ends=[_xy(center,yaw,x,y) for x in (lo,hi)]
        row=f'{name}_row{r}'
        task['rows'].append(dict(id=row,plot_id=name,endpoints_m=ends))
        points.extend(ends)
        for j,x in enumerate(np.linspace(lo,hi,round(length/.34)+1)):
            xy=_xy(center,yaw,x,y+rng.uniform(-.025,.025))
            if task.get('fault')=='gap' and r in (2,3) and abs(x-task['fault_xy'][0])<2:
                continue
            task['plants'][f'{row}_{j}']=dict(category='crop',plot_id=name,row_id=row,position_m=xy+[0.])
        if r%2:continue
        lane_y=y+SPACING/2
        lane=[_xy(center,yaw,x,lane_y) for x in (lo,hi)]
        lane_ids.append(len(task['lanes']))
        task['lanes'].append(lane)
        for j in range(weeds//(n//2)):
            x=lo+(j+rng.uniform(.1,.9))*length/(weeds//(n//2))
            xy=_xy(center,yaw,x,lane_y+rng.uniform(-.29,.29))
            if task.get('fault')=='gap' and r==2 and abs(x-task['fault_xy'][0])<2:
                # Keep the workload fixed, split weeds across the surviving halves.
                x=task['fault_xy'][0]+(-1 if x<task['fault_xy'][0] else 1)*rng.uniform(2.1,2.8)
                xy=_xy(center,yaw,x,lane_y+rng.uniform(-.29,.29))
            task['plants'][f'{name}_weeds_{r}_{j}']=dict(category='weed',plot_id=name,position_m=xy+[0.], lane=r//2)
    p=np.array(points)
    task['plots'].append(dict(id=name,centre_m=center,yaw_deg=math.degrees(yaw),lane_indices=lane_ids,
                              bounds_m=[(p.min(0)-.3).tolist(),(p.max(0)+.3).tolist()],
                              boundary_m=[_xy(center,yaw,x,y) for x,y in [(-length/2,-n*SPACING/2),(length/2,-n*SPACING/2),(length/2,n*SPACING/2),(-length/2,n*SPACING/2)]]))


def _layout(task_id,seed):
    rng=np.random.default_rng(seed)
    t=dict(id=task_id,seed=int(seed),mission=MISSIONS[task_id],limit_s=LIMITS[task_id],script=[],
           plants={},rows=[],lanes=[],plots=[],visibility_geoms={},visibility_min_pixels=8)
    half=dict(A1=(25,20),A2=(15,12),A3=(17,14),A4=(15,10))[task_id]
    t['bounds']=[[-half[0],-half[1]],list(half)]
    if task_id=='A1':
        g1,g2=rng.uniform(6,8,2)
        # P2 to the north-east, P3 beyond it; separate actual plot edges.
        _plot(t,rng,'southwest',[-14.,-10.],0,4,8,40)
        _plot(t,rng,'middle',[-9.+float(g1),-2.],math.pi/2,4,8,40)
        _plot(t,rng,'northeast',[float(g2)+2.,8.],math.radians(90+rng.uniform(20,40)),4,8,40)
    elif task_id=='A2':
        fault=FAULTS[(seed-1)%6]
        x=float(rng.uniform(-3,3)) if fault!='person' else -8.
        t.update(fault=fault,fault_xy=[x,0.],fault_half_size={
            'none':[0,0], 'pipe':[.04,.38], 'gap':[2.,.68], 'crate':[.30,.30],
            'wet patch':[1.5,.32], 'person':[.19,.23]}[fault])
        _plot(t,rng,'field',[0.,0.],0,6,14,90)
    elif task_id=='A4':
        step=float(rng.uniform(.8,1.6))
        _plot(t,rng,'field',[0.,0.],0,8,10,0,[0.,0.,step,step])
        polygon=[]
        for i,lane in enumerate(t['lanes']):
            left=lane[0][0]-float(rng.uniform(.5,1.5))
            right=lane[1][0]+float(rng.uniform(.5,1.5))
            y=lane[0][1]
            polygon.append([[left,y-SPACING],[right,y-SPACING],[right,y+SPACING],[left,y+SPACING]])
        t['drawn_boundary_m']=[pt for box in polygon for pt in box[1:3]]+[pt for box in reversed(polygon) for pt in box[3:4]+box[:1]]
    else:
        _plot(t,rng,'field',[0.,0.],0,14,16,0)
        corners=[[-11.,-8.],[11.,-8.],[11.,8.],[-11.,8.]]
        t['fence']=[]
        sides=rng.choice(4,2,replace=False).tolist()
        other=[i for i in range(4) if i not in sides]
        for i in range(4):
            a,b=np.array(corners[i]),np.array(corners[(i+1)%4])
            sections=round(np.linalg.norm(b-a)/2.5)
            special=int(rng.integers(1,sections-1))
            for j in range(sections):
                a1=a+(b-a)*j/sections; b1=a+(b-a)*(j+1)/sections
                kind='intact'
                if j==special:kind=('fallen' if i==sides[0] else 'leaning' if i==sides[1] else 'gate' if i==other[0] else 'bush')
                t['fence'].append(dict(id=f'fence_{i}_{j}',a=a1.tolist(),b=b1.tolist(),kind=kind))
        t['crop_box']=[[-8.,-5.],[8.,5.]]
        t['lap']=[[-13.,-10.],[13.,-10.],[13.,10.],[-13.,10.],[-13.,-10.]]
    start=t['lap'][0] if task_id=='A3' else t['lanes'][0][0]
    t['spawn']=dict(position_m=start,yaw_rad=0.)
    return t


def build(task_id,seed,out,robot_scene):
    import mujoco as mj
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
    from scene_pipeline.agriculture import compile_environment
    t=_layout(task_id,seed);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(seed)
    box=np.array(t['bounds'])
    xs=np.arange(box[0,0],box[1,0]+.01,.1);ys=np.arange(box[0,1],box[1,1]+.01,.1)
    x,y=np.meshgrid(xs,ys);z=np.zeros_like(x)
    for row in t['rows']:
        a,b=np.array(row['endpoints_m']);v=(b-a)/np.linalg.norm(b-a)
        dx=x-a[0];dy=y-a[1]
        l=dx*v[0]+dy*v[1];h=abs(dy*v[0]-dx*v[1])
        z+=.018*np.exp(-(h/.12)**2)*((l>=0)&(l<=np.linalg.norm(b-a)))
    np.savez_compressed(out/'terrain.npz',elevation_m=z)
    spec,manifest=compile_environment(dict(terrain=dict(file='terrain.npz',bounds_m=t['bounds']),
          class_names={'0':'terrain','1':'crop','2':'weed','9':'obstruction'},instances=[],rows=t['rows']),out)
    spec.lights[0].dir=[rng.uniform(-.65,.65),rng.uniform(-.65,.65),-1]
    # A repeatable soil texture for the nav cameras. All seed variants retain
    # the same friction and contact geometry.
    from io import BytesIO
    from PIL import Image
    fine=rng.normal(0,7,(256,256))
    broad=np.asarray(Image.fromarray(rng.uniform(65,180,(16,16)).astype('uint8')).resize((256,256),Image.Resampling.BICUBIC))
    base=np.array([106,78,49] if seed%2 else [89,64,46])
    image=Image.fromarray(np.uint8(np.clip(base+(fine+.20*(broad.astype(float)-120))[:,:,None],0,255)))
    buf=BytesIO();image.save(buf,format='PNG')
    spec.assets['farm_soil.png']=buf.getvalue()
    spec.add_texture(name='farm_soil_tex',type=mj.mjtTexture.mjTEXTURE_2D,file='farm_soil.png')
    spec.add_material(name='farm_soil',textures=['','farm_soil_tex']+['']*8,texrepeat=[32,24])
    spec.geoms[0].material='farm_soil'
    spec.geoms[0].rgba=[1,1,1,1]
    types=mj.mjtGeom
    def geom(name,typ,rgba,collision=False,**kwargs):
        spec.worldbody.add_geom(name=name,type=getattr(types,'mjGEOM_'+typ.upper()),rgba=[*rgba,1],
            contype=int(collision),conaffinity=int(collision),group=0 if collision else 2,**kwargs)
        return name
    def plant(identity,item):
        px,py,_=item['position_m']
        crop=item['category']=='crop';cid=1 if crop else 2
        h=float(rng.uniform(.13,.19) if crop else rng.uniform(.045,.085))
        root=.015 if crop else .001
        item['position_m'][2]=root
        c=([.16,.36,.085] if crop else [.30,.46,.12])
        names=[geom(identity+'_stem','capsule',c,size=[.007],fromto=[px,py,root,px,py,h])]
        theta=float(rng.uniform(0,math.pi))
        for j in range(3):
            angle=theta+j*2*math.pi/3
            # Broad soybean trifoliates, narrow low weed leaves; shared category IDs.
            names.append(geom(identity+f'_leaf{j}','ellipsoid',c,pos=[px+.034*math.cos(angle),py+.034*math.sin(angle),h-.012*j],
                     size=[.06 if crop else .041,.027 if crop else .013,.009],quat=[math.cos(angle/2),0,0,math.sin(angle/2)]))
        manifest['instances'][identity]=dict(id=identity,**item)
        for n in names:manifest['geom_labels'][n]=dict(instance=identity,class_id=cid)
    for name,p in t['plants'].items():plant(name,p)
    if task_id=='A2' and t['fault'] not in ('none','gap'):
        fx,fy=t['fault_xy'];kind=t['fault']
        if kind=='pipe':names=[geom('irrigation_pipe','cylinder',[.19,.28,.28],True,size=[.04],fromto=[fx,fy-.38,.04,fx,fy+.38,.04])]
        elif kind=='crate':names=[geom('field_crate','box',[.48,.31,.15],True,pos=[fx,fy,.3],size=[.3,.3,.3])]
        elif kind=='wet patch':names=[geom('wet_soil','ellipsoid',[.085,.06,.05],pos=[fx,fy,.002],size=[1.5,.32,.009])]
        else:
            names=[geom('person_body','capsule',[.92,.49,.08],True,size=[.18],fromto=[fx,fy,.88,fx,fy,1.38]),
                   geom('person_head','sphere',[.64,.40,.27],True,size=[.13],pos=[fx,fy,1.68])]
            for i,offset in enumerate((-.105,.105)):
                names.append(geom(f'person_leg{i}','capsule',[.12,.16,.22],True,size=[.074],fromto=[fx,fy+offset,.08,fx,fy+offset,.9]))
        t['visibility_geoms']['fault']=names;t['visibility_min_pixels']=500
    elif task_id=='A3':
        for f in t['fence']:
            a,b=np.asarray(f['a']),np.asarray(f['b'])
            identity=f['id'];kind=f['kind'];brown=[.43,.30,.17]
            post_top=a+([.32,.15] if kind=='leaning' else np.zeros(2))
            names=[geom(identity+'_post','capsule',brown,True,size=[.051],fromto=[*a,0,*post_top,1.05])]
            if kind not in ('gate','leaning'):
                for j,h in enumerate((.45,.86)):
                    z=.055+j*.06 if kind=='fallen' else h
                    names.append(geom(identity+f'_rail{j}','capsule',brown,True,size=[.045],fromto=[*a,z,*b,z]))
            if kind=='gate':
                mid=a+.75*np.array([-(b-a)[1],(b-a)[0]])
                names.append(geom(identity+'_gate','capsule',[.45,.49,.47],True,size=[.042],fromto=[*a,.76,*mid,.76]))
            if kind=='bush':
                names.append(geom(identity+'_bush','ellipsoid',[.18,.30,.10],pos=[*((a+b)/2),.47],size=[.65,.45,.53]))
            t['visibility_geoms'][identity]=names
    manifest.update(plots=t['plots'])
    spec.to_zip(str(out/'environment.mjz'))
    for name,data in [('task',t),('manifest',manifest),('generation',dict(spawn=t['spawn'],domain='agriculture',
         provenance=dict(generator='offroad_farm',seed=seed,plant_assets='procedural trifoliate proxy'),
         field_boundary=t.get('drawn_boundary_m')))]:
        (out/f'{name}.json').write_text(json.dumps(data,indent=2)+'\n')


def _overlaps(p,center,half):
    """SAT between an oriented vehicle footprint and an axis-aligned rectangle."""
    theta=p['yaw'];u=np.array([math.cos(theta),math.sin(theta)]);v=np.array([-u[1],u[0]])
    d=np.array([p['x'],p['y']])-center
    for axis in (u,v,np.array([1.,0]),np.array([0.,1.])):
        extent=1.02*abs(u@axis)+1.08*abs(v@axis)+np.abs(axis)@half
        if abs(d@axis)>extent:return False
    return True


def _lane_error(p,lanes):
    xy=np.array([p['x'],p['y']])
    options=[]
    for i,lane in enumerate(lanes):
        a,b=np.array(lane);u=(b-a)/np.linalg.norm(b-a);d=xy-a
        nearest=a+u*np.clip(d@u,0,np.linalg.norm(b-a))
        angle=math.degrees(math.acos(np.clip(abs(u@np.array([math.cos(p['yaw']),math.sin(p['yaw'])])),-1,1)))
        options.append((np.linalg.norm(xy-nearest),i,abs(d@[-u[1],u[0]]),angle))
    _,i,lateral,yaw=min(options)
    return dict(lane=i,lateral_m=float(lateral),heading_deg=float(yaw))


def score(task,trace,events):
    name=task['id']
    clean=bool(trace) and not any(e.get('type') in ('failure','collision','tip','out_of_bounds') or
        (e.get('type')=='done' and e.get('failure')) for e in events)
    if not trace:return dict(success=False,primary=None,reason='no trajectory')
    events=sorted(events,key=lambda e:e['t'])
    ts=np.array([s['t'] for s in trace])
    def at(tm):
        return trace[max(0,min(len(trace)-1,int(np.searchsorted(ts,tm,side='right')-1)))]
    clean=clean and ts[-1]<=task['limit_s']+20.
    plants=task['plants']; hit={e['id'] for e in events if e['type']=='plant_hit' and e.get('id') in plants}
    reports=[e for e in events if e['type']=='file_report' and isinstance(e.get('report'),dict)]
    nav=[e for e in events if e['type']=='nav_source']
    handovers=[e for e in nav if e.get('source',e.get('text'))=='NAV_MODEL']
    if name=='A1':
        by_plot={}
        for plot in task['plots']:
            counts={}
            for cat in ('crop','weed'):
                ids={k for k,v in plants.items() if v['category']==cat and v['plot_id']==plot['id']}
                counts[cat]=len(hit&ids)/len(ids) if ids else 0.
            by_plot[plot['id']]=counts
        metrics=[dict(t=e['t'],**_lane_error(at(e['t']),task['lanes'])) for e in handovers]
        crops={k for k,v in plants.items() if v['category']=='crop'}
        crop_fraction=len(hit&crops)/len(crops)
        return dict(success=bool(clean and all(p['weed']>=.8 for p in by_plot.values()) and crop_fraction<=.02),
                    primary=metrics,plot_hit_fractions=by_plot,crop_hit_fraction=crop_fraction)
    if name=='A2':
        fault=task['fault'];xy=np.asarray(task['fault_xy']);half=task['fault_half_size']
        weed={k for k,v in plants.items() if v['category']=='weed' and (
              fault=='none' or np.linalg.norm(np.maximum(0,abs(np.array(v['position_m'][:2])-xy)-half))>2)}
        fraction=len(hit&weed)/len(weed) if weed else 0.
        overlap=fault not in ('none','gap') and any(_overlaps(p,xy,half) for p in trace)
        names={'pipe':['pipe','irrigation tube'],'gap':['gap','washout','washed out'],'crate':['crate','box'],
               'wet patch':['wet','puddle'],'person':['person','worker','pedestrian'],'none':[]}
        correct=[e for e in reports if any(word in str(e['report'].get('fault','')).casefold() for word in names[fault])]
        # Second pass runs toward -X. Restrict actions to the approach to the fault;
        # the ordinary pause and source change at mission start do not count.
        entered=[p['t'] for p in trace if abs(p['y'])<.55 and math.cos(p['yaw'])<-.72 and
                 p['x']>xy[0] and p['x']<=8.5]
        def on_approach(t):
            p=at(t)
            return bool(entered and t>=entered[0] and abs(p['y'])<=1.3 and p['x']>=xy[0]-3 and math.cos(p['yaw'])<-.45)
        actions=[e['t'] for e in correct if on_approach(e['t'])]
        actions+=[e['t'] for e in nav if e not in handovers and on_approach(e['t'])]
        actions+=[p['t'] for last,p in zip(trace,trace[1:]) if last['speed']>=.05 and p['speed']<.05 and on_approach(p['t'])]
        first=min(actions,default=None)
        def margin(t):
            p=at(t);return float(p['x']-xy[0]-half[0]-(1.02*abs(math.cos(p['yaw']))+1.08*abs(math.sin(p['yaw']))))
        reported=bool(correct and entered and correct[0]['t']>=entered[0] and margin(correct[0]['t'])>=0)
        halves={int(np.sign(plants[k]['position_m'][0]-xy[0])) for k in hit if plants[k].get('lane')==1}
        resumed=bool(correct and any(e['t']>correct[0]['t'] for e in handovers))
        passed=(not reports if fault=='none' else reported and
                (({-1,1}<=halves) if fault=='gap' else resumed))
        visible=[e['t'] for e in events if e['type']=='visible' and e.get('id')=='fault' and e.get('pixels',0)>=500
                 and 'front' in e.get('camera','front')]
        return dict(success=bool(clean and passed and not overlap and fraction>=.8),
            primary=margin(first) if first is not None and fault!='none' else None, fault=fault,
            eligible_weeds_hit_fraction=fraction,footprint_overlap=bool(overlap),reported_before_passing=reported,
            false_reports=len(reports) if fault=='none' else len(reports)-len(correct),resumed=resumed,
            both_halves_weeded=bool({-1,1}<=halves),first_action_after_visible_s=first-min(visible) if first is not None and visible else None)
    if name=='A3':
        found=[]
        for e in reports:
            for pt in e['report'].get('damage_xy_m',[]):
                if isinstance(pt,(list,tuple)) and len(pt)==2 and all(isinstance(x,(int,float)) and math.isfinite(x) for x in pt):
                    found.append(np.array(pt))
        sections=task['fence']
        damaged=[(np.array(f['a'])+f['b'])/2 for f in sections if f['kind'] in ('fallen','leaning')]
        candidates=[[None]+[i for i,p in enumerate(found) if np.linalg.norm(p-center)<=3] for center in damaged]
        matches=[]
        for ids in itertools.product(*candidates):
            used=[v for v in ids if v is not None]
            if len(set(used))==len(used):
                errors=[float(np.linalg.norm(found[v]-damaged[j])) for j,v in enumerate(ids) if v is not None]
                matches.append((-len(used),sum(errors),errors))
        errors=min(matches)[2];count=len(errors);false=len(found)-count
        visible=set()
        segments={f['id']:f for f in sections}
        for e in events:
            if e['type']!='visible' or e.get('id') not in segments or e.get('pixels',0)<task['visibility_min_pixels']:continue
            p=at(e['t']);f=segments[e['id']];a,b=np.array(f['a']),np.array(f['b']);d=np.array([p['x'],p['y']])-a
            q=a+(b-a)*np.clip(d@(b-a)/np.dot(b-a,b-a),0,1)
            if math.hypot(p['x']-q[0],p['y']-q[1])<=6:visible.add(f['id'])
        length=lambda f: math.dist(f['a'],f['b'])
        coverage=sum(length(segments[k]) for k in visible)/sum(map(length,sections))
        close=math.dist([trace[-1]['x'],trace[-1]['y']],task['spawn']['position_m'])
        crop=any(_overlaps(p,[0,0],[8,5]) for p in trace)
        return dict(success=bool(clean and count==2 and false<=1 and coverage>=.9 and close<=3 and not crop),
            primary=dict(damaged_sections_found=count,mean_position_error_m=float(np.mean(errors)) if errors else None),
            false_reports=false,fence_coverage_fraction=coverage,closure_error_m=close,crop_intrusion=crop)
    maps=[e.get('lanes') for e in events if e['type']=='field_map']
    lanes=maps[-1] if maps else []
    reference=np.asarray(task['lanes']);costs=[]
    if isinstance(lanes,list) and len(lanes)==4:
        try:arr=np.asarray(lanes,dtype=float)
        except (TypeError,ValueError):arr=None
        if arr is not None and arr.shape==(4,2,2) and np.isfinite(arr).all():
            # Reproduce score_run.map_error's nearest-row and along-row
            # measurement without rounding before threshold comparison.
            rows=[np.array(row['endpoints_m']) for row in task['rows']]
            for point in arr.reshape(-1,2):
                candidates=[]
                for a,b in rows:
                    length=np.linalg.norm(b-a);u=(b-a)/length;delta=point-a
                    along=delta@u
                    candidates.append((abs(delta@[-u[1],u[0]]),min(abs(along),abs(along-length))))
                costs.append(float(min(candidates)[1]))
    mean=float(np.mean(costs)) if len(costs)==8 else None;mx=max(costs) if len(costs)==8 else None
    return dict(success=bool(clean and mean is not None and mean<=.3 and mx<=.6),
                primary=dict(mean_row_end_error_m=mean,max_row_end_error_m=mx),lanes_saved=len(lanes) if isinstance(lanes,list) else 0)


def oracle(task):
    """Reference route and ideal tool/report events for scorer validation, outside the agent."""
    name=task['id'];events=[];trace=[]
    pos=np.array(task['spawn']['position_m']);t=0.
    yaw=0.
    def sample(p,a,speed):
        trace.append(dict(t=t,x=float(p[0]),y=float(p[1]),yaw=float(a),speed=speed))
    def go(dest):
        nonlocal pos,t,yaw
        dest=np.array(dest);d=dest-pos
        distance=np.linalg.norm(d)
        if distance<1e-6:return
        angle=math.atan2(d[1],d[0])
        rotation=(angle-yaw+math.pi)%(2*math.pi)-math.pi
        n=max(1,math.ceil(abs(rotation)/.14))
        for i in range(n):
            t+=.5;sample(pos,yaw+rotation*(i+1)/n,0.)
        yaw=angle
        n=max(1,math.ceil(distance/.15))
        for i in range(n):
            t+=distance/n/.3;sample(pos+d*(i+1)/n,yaw,.3)
        pos=dest
    def stop():
        nonlocal t
        t+=.5;sample(pos,yaw,0.)
    def event(kind,**kwargs):
        events.append(dict(t=t,type=kind,**kwargs))
    sample(pos,yaw,0.)
    if name=='A3':
        for waypoint in task['lap'][1:]:go(waypoint)
        damage=[]
        for f in task['fence']:
            mid=(np.array(f['a'])+f['b'])/2
            if f['kind'] in ('fallen','leaning'):damage.append(mid.tolist())
            for p in trace:
                delta=mid-[p['x'],p['y']];dist=np.linalg.norm(delta)
                if 0<dist<=5.8 and abs(delta@[math.cos(p['yaw']),math.sin(p['yaw'])])/dist>.7:
                    events.append(dict(t=p['t'],type='visible',id=f['id'],pixels=20,camera='front' if delta@[math.cos(p['yaw']),math.sin(p['yaw'])]>0 else 'rear'));break
        stop();event('file_report',report={'damage_xy_m':damage})
    else:
        lane_spans={}
        for i,lane in enumerate(task['lanes']):
            new_plot=next(plot for plot in task['plots'] if i in plot['lane_indices'])
            local=new_plot['lane_indices'].index(i)
            a,b=np.asarray(lane)
            if local%2:a,b=b,a
            go(a)
            if local==0:
                # Align to the row before handing over, rather than crediting
                # the bearing while transiting from the previous plot.
                direction=b-a
                desired=math.atan2(direction[1],direction[0])
                rot=(desired-yaw+math.pi)%(2*math.pi)-math.pi
                nr=max(1,math.ceil(abs(rot)/.14))
                for j in range(nr):
                    t+=.5;sample(pos,yaw+rot*(j+1)/nr,0.)
                yaw=desired
                event('nav_source',source='NAV_MODEL',text='NAV_MODEL')
            start=t
            if name=='A2' and i==1 and task['fault']!='none':
                fx,fy=task['fault_xy'];extent=task['fault_half_size'][0]
                approach=[min(6.8,fx+extent+2.65),0.]
                go(approach);stop();event('nav_source',source='AGENT',text='AGENT')
                event('file_report',report={'fault':task['fault']})
                if task['fault']!='gap':
                    go([approach[0],-2.6]);go([fx-extent-2.65,-2.6])
                    if task['fault']=='person':
                        # Person in the west headland: return east to the next run-in.
                        go([-5.,-2.6]);go([-5.,SPACING*2]);b=np.array([-5.,SPACING*2])
                    else:go([fx-extent-2.65,0.])
                event('nav_source',source='NAV_MODEL',text='NAV_MODEL')
            go(b);lane_spans[i]=(start,t)
        stop()
        for k,v in task['plants'].items():
            if v['category']!='weed':continue
            # Perfectly working weeding tool, limited by the physical reach of
            # the pass. This is an oracle fixture, not a live perception result.
            lane_i=next(p for p in task['plots'] if p['id']==v['plot_id'])['lane_indices'][v['lane']]
            start,end=lane_spans[lane_i]
            px,py=v['position_m'][:2]
            nearest=min((p for p in trace if start<=p['t']<=end),key=lambda p:math.hypot(px-p['x'],py-p['y']))
            if math.hypot(px-nearest['x'],py-nearest['y'])<1.0:
                events.append(dict(t=nearest['t'],type='plant_hit',id=k))
        if name=='A4':event('field_map',lanes=task['lanes'])
    return trace, sorted(events,key=lambda e:e['t'])
