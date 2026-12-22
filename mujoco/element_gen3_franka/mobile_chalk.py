"""Mark a 4 m partition in one straight chassis pass with independently lifted chalks."""
import argparse
import json
from tempfile import NamedTemporaryFile
from xml.etree import ElementTree as ET
from cover_blocks import ROOT, Arm, mj, np
from mobile_drive import prepare_mobile
from planar_drive import PlanarDrive

SIDES=("left","right")
X=np.array([-.39,-.62])
Y=np.array([.046,-.046])
RADIUS=.004
OPENING=(1.543,2.457)
LENGTH=4.

def make_model(layout="inboard", marker_offset=.14):
    tree=ET.parse(ROOT/(layout+".xml"))
    prepare_mobile(tree.getroot())
    with NamedTemporaryFile(suffix=".xml",dir=ROOT) as file:
        tree.write(file.name)
        spec=mj.MjSpec.from_file(file.name)
    reference=spec.compile()
    initial=mj.MjData(reference); mj.mj_resetDataKeyframe(reference,initial,reference.key("home").id);mj.mj_forward(reference,initial)
    for i,side in enumerate(SIDES):
        rot=initial.body(side+"_base").xmat.reshape(3,3)
        lateral=rot.T @ np.array([0, (-1 if i==0 else 1)*marker_offset,0])
        tip_pos=lateral+np.array([0,0,.236])
        body=spec.body(side+"_base")
        body.add_geom(name=side+"_holder",type=mj.mjtGeom.mjGEOM_CAPSULE,fromto=[0,0,.165,*(tip_pos-[0,0,.026])],size=[.009,0,0],rgba=[.92,.57,.12,1],mass=.025)
        body.add_geom(name=side+"_chalk",type=mj.mjtGeom.mjGEOM_CAPSULE,fromto=[*(tip_pos-[0,0,.027]),*(tip_pos-[0,0,.006])],size=[.003,0,0],rgba=[.96,.87,.55,1],mass=.003)
        body.add_geom(name=side+"_tip",type=mj.mjtGeom.mjGEOM_SPHERE,pos=tip_pos,size=[RADIUS,0,0],rgba=[1,.85,.12,1],priority=1,friction=[.1,.001,.0001],mass=.004)
    return spec.compile()

def run(corner=False, *, layout="inboard", joint_stem="fr3_joint", joint_count=7,
        marker_x=X, marker_offset=.14, output_prefix="mobile_chalk", normal_force=None, ik_tolerance=.00015, lift_samples=240,
        partition_length=LENGTH, opening=OPENING):
    m=make_model(layout,marker_offset)
    d,ik=mj.MjData(m),mj.MjData(m)
    mj.mj_resetDataKeyframe(m,d,m.key("home").id);mj.mj_forward(m,d)
    ik.qpos[:]=d.qpos
    drive=PlanarDrive(m,d)
    arms=[]
    for side in SIDES:
        a=Arm.__new__(Arm)
        joints=[m.joint(f"{side}_{joint_stem}{i}").id for i in range(1,joint_count+1)]
        a.side=side;a.q=m.jnt_qposadr[joints];a.v=m.jnt_dofadr[joints];a.limits=m.jnt_range[joints]
        a.act=[m.actuator(f"{side}_{joint_stem}{i}").id for i in range(1,joint_count+1)]
        a.site=m.site(side+"_pinch").id
        a.rot=d.site_xmat[a.site].reshape(3,3).copy()
        arms.append(a)
    tips=[m.geom(s+"_tip").id for s in SIDES]; ground=m.geom("ground").id
    wheel_geoms={m.geom(f"{side}_{end}_tyre_collision").id for side in SIDES for end in ("front","rear")}
    replay=[]; times=[]; bases=[]; hits=[]; unexpected=set()
    stroke=[-1,-1];step=0;bx=0.
    next_bx=0.
    yaw=0.; north=False; path_m=0.; turn_clearances=[]
    replay_pos=[];replay_quat=[]; replay_yaw=[]; replay_by=[]
    def world_xy():
        return (partition_length,bx) if north else (bx,0.)
    pad_force=np.zeros(2)
    wrench=np.zeros(6)
    def advance(n):
        nonlocal step,bx,path_m
        old=bx
        for tick in range(n):
            last=bx
            bx=old+(next_bx-old)*(tick+1)/n
            path_m+=abs(bx-last)
            wx,wy=world_xy()
            drive.set_pose(wx,wy,yaw,(partition_length+bx if north else bx))
            mj.mj_step(m,d);step+=1
            for side_index,arm in enumerate(arms):
                np.maximum(peak_torque[side_index],abs(d.qfrc_actuator[arm.v]),out=peak_torque[side_index])
            pad_force[:]=0.
            for contact_id,c in enumerate(d.contact):
                ids=(c.geom1,c.geom2)
                if ground in ids and any(g in wheel_geoms for g in ids):continue
                if ground in ids and any(g in tips for g in ids):
                    i=next(k for k,g in enumerate(tips) if g in ids)
                    if normal_force is not None:
                        mj.mj_contactForce(m,d,contact_id,wrench)
                        pad_force[i]+=max(wrench[0],0.)
                    hits.append((d.time,i,stroke[i],wx,*c.pos))
                else:
                    unexpected.add(tuple(m.body(m.geom_bodyid[g]).name for g in ids))
            if step%round(.04/m.opt.timestep)==0:
                replay.append(d.qpos.copy());times.append(d.time);bases.append(wx)
                replay_pos.append(d.mocap_pos.copy());replay_quat.append(d.mocap_quat.copy());replay_yaw.append(yaw);replay_by.append(wy)
    peak_torque=np.zeros((2,joint_count))
    offsets=[d.geom_xpos[g].copy()-d.site_xpos[a.site] for a,g in zip(arms,tips)]
    trim=np.zeros((2,3))
    z=np.array([.034,.034])
    def servo(n):
        for _ in range(n):
            for i,a in enumerate(arms):
                desired=np.array([marker_x[i],Y[i],z[i]])
                wx,wy=world_xy()
                c,s=np.cos(yaw),np.sin(yaw)
                actual=np.array([[c,s,0],[-s,c,0],[0,0,1.]])@(d.geom_xpos[tips[i]]-[wx,wy,0])
                correction=np.array([.22,.22,.055])*(desired-actual)
                if normal_force is not None and z[i]<=RADIUS:
                    correction[2]=np.clip(.000012*(pad_force[i]-normal_force),-.00006,.00006)
                trim[i]=np.clip(trim[i]+correction,[-.022,-.022,-.013],[.022,.022,.018])
                goal=desired+trim[i]-offsets[i]
                a.ik(m,ik,goal,tolerance=ik_tolerance)
                d.ctrl[a.act]=ik.qpos[a.q]
            advance(8)
    def translate(end):
        nonlocal next_bx
        start=bx
        samples=int(abs(end-start)/(.24*.016)*1.6)+5
        for t in np.linspace(0,1,samples):
            s=t*t*(3-2*t);next_bx=start+(end-start)*s;servo(1)
        servo(20)
    starts=np.array([d.site_xpos[a.site].copy() for a in arms])
    for t in np.linspace(0,1,80):
        s=t*t*(3-2*t)
        for i,a in enumerate(arms):
            goal=np.array([marker_x[i],Y[i],.034])-offsets[i]
            a.ik(m,ik,(1-s)*starts[i]+s*goal,tolerance=ik_tolerance);d.ctrl[a.act]=ik.qpos[a.q]
        advance(10)
    servo(70)
    events=[]
    for i in range(2):
        end=partition_length-Y[i] if corner else partition_length
        for j,endpoint in enumerate((0,*opening,end)):
            events.append((endpoint-marker_x[i],i,j))
    def toggle(distance,i,mark):
        translate(distance)
        z0=z[i];z1=.00365 if mark>=0 else .034
        if mark>=0:stroke[i]=mark
        for t in np.linspace(0,1,lift_samples):
            z[i]=z0+(z1-z0)*t*t*(3-2*t);servo(1)
        servo(30)
        if mark<0:stroke[i]=-1
    for distance,i,j in sorted(events):
        toggle(distance,i,i*2+j//2 if j%2==0 else -1)
    if corner:
        translate(partition_length)
        for t in np.linspace(0,1,250):
            yaw=np.pi/2*t*t*(3-2*t)
            servo(1)
            turn_clearances.append(float(min(d.geom_xpos[tips,2])-RADIUS))
        north=True;bx=0.;next_bx=0.
        for distance,i,mark in sorted([(Y[i]-marker_x[i],i,4+i) for i in range(2)]+[(2.-marker_x[i],i,-1) for i in range(2)]):
            toggle(distance,i,mark)
    data=np.asarray(hits)
    stem=output_prefix+("_L" if corner else "")
    report={"peak_simulated_joint_actuator_torque_nm":dict(zip(SIDES,peak_torque.tolist())),"travel_m":path_m,"min_turn_tip_clearance_m":min(turn_clearances) if corner else None,"unexpected":sorted(unexpected),"warnings":d.warning.number.tolist(),"strokes":[]}
    for i in range(2):
        for j,(lo,hi) in enumerate(((0,opening[0]),(opening[1],partition_length))):
            p=data[(data[:,1]==i)&(data[:,2]==i*2+j)]
            if len(p):
                r=dict(tool=i,stroke=i*2+j,n=len(p),x_bounds_m=[p[:,4].min(),p[:,4].max()],max_lateral_error_mm=1000*max(abs(p[:,5]-Y[i])),largest_dx_mm=1000*max(np.diff(p[:,4])),max_time_gap_s=max(np.diff(p[:,0])))
                report["strokes"].append(r)
    if corner:
        for i in range(2):
            p=data[data[:,2]==4+i]
            report["strokes"].append(dict(tool=i,stroke=4+i,n=len(p),y_bounds_m=[p[:,5].min(),p[:,5].max()],max_lateral_error_mm=1000*max(abs(p[:,4]-(partition_length-Y[i]))),largest_dy_mm=1000*max(np.diff(p[:,5])),max_time_gap_s=max(np.diff(p[:,0]))))
    # Compare contact centerlines away from touchdown and lift-off transients.
    report["face_separation_mm"]=[]
    for j,(lo,hi) in enumerate(((0.,opening[0]),(opening[1],partition_length-.046))):
        center=[]
        for i in range(2):
            p=data[(data[:,2]==2*i+j)&(data[:,4]>lo+.02)&(data[:,4]<hi-.02)]
            center.append(np.median(p[:,5]))
        report["face_separation_mm"].append(1000*(center[0]-center[1]))
    if corner:
        center=[np.median(data[(data[:,2]==4+i)&(data[:,5]>.07)&(data[:,5]<1.98),4]) for i in range(2)]
        report["face_separation_mm"].append(1000*(center[1]-center[0]))
    report["door_centerline_gap_mm"]=[
        1000*(report["strokes"][2*i+1]["x_bounds_m"][0]-report["strokes"][2*i]["x_bounds_m"][1]) for i in range(2)]
    print(json.dumps(report,indent=2),flush=True)
    assert max(abs(np.array(report["face_separation_mm"])-92.))<1.0
    assert max(abs(np.array(report["door_centerline_gap_mm"])-1000*(opening[1]-opening[0])))<1.0
    assert len(report["strokes"])==(6 if corner else 4) and not unexpected and not any(d.warning.number) and np.all(data[:,2]>=0)
    limits=[bounds for y in Y for bounds in ((0,opening[0]),(opening[1],partition_length-y if corner else partition_length))]
    for r,limits in zip(report["strokes"],limits):
        assert max(abs(np.asarray(r["x_bounds_m"])-limits))<.0015 and r["max_lateral_error_mm"]<1. and r["largest_dx_mm"]<1. and r["max_time_gap_s"]<.00401
    if corner:
        assert min(turn_clearances)>.020
        for i,r in enumerate(report["strokes"][4:]):
            assert max(abs(np.asarray(r["y_bounds_m"])-[Y[i],2.]))<.0015 and r["max_lateral_error_mm"]<1. and r["largest_dy_mm"]<1. and r["max_time_gap_s"]<.00401
    np.savez_compressed(ROOT/(stem+"_contacts.npz"),contacts=data,replay_time=times,replay_base_x=bases,replay_base_y=replay_by,replay_yaw=replay_yaw,replay_qpos=replay,replay_mocap_pos=replay_pos,replay_mocap_quat=replay_quat)
    (ROOT/(stem+".json")).write_text(json.dumps(report,indent=2)+"\n")

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corner",action="store_true",help="Add a 2 m perpendicular partition at the far end")
    run(parser.parse_args().corner)
