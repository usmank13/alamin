"""Steerable Element shuttle between separate surveyed pickup and side receiving docks."""
from itertools import permutations
import json
import math
from xml.etree import ElementTree as ET

from gripper_shuttle import GripperShuttle,CARRY,configure_gripper_scene
from mobile_sensed_rebar_physics import make_mobile_scene,WHEELS,WHEEL_RADIUS,mj,np
from sensed_rebar_physics import RebarWorld
from laydown_shuttle import TARGET_HEIGHT,vec

PICKUP=(0.,0.,0.)
CORNER=(1.8,0.)
DOCKS=[(1.8,y,90.) for y in (2.05,2.30,2.55)]
INITIAL=(1.8,0.,90.)
TRACK=1.6764


def configure_side(world,chassis):
    configure_gripper_scene(world,chassis)
    # Effective sliding friction for dusty hardstanding. Give the tyre material
    # priority over the generic floor so the skid-steer wheels can scrub sideways.
    for wheel in WHEELS:
        tyre=chassis.find(f".//geom[@name='{wheel}_tyre_collision']")
        tyre.attrib.update(friction=".50 .003 .0001",priority="2")
    ET.SubElement(chassis,"joint",name="lateral_slide",type="slide",axis="0 1 0",damping=".5")
    ET.SubElement(chassis,"joint",name="heading",type="hinge",axis="0 0 1",damping=".6")
    for j,y in enumerate((-.96905,.96905)):
        ET.SubElement(chassis,"site",name=f"rtk_antenna_{j}",pos=vec([.4625,y,.96978]),group="5",size=".002")
    # Rotate the entire receiving fixture +90 degrees and translate it to the side work lane.
    for g in world.findall("geom"):
        if not g.get("name","").startswith(("strip_rail_","chair_","gauge_")):continue
        attr="fromto" if "fromto" in g.attrib else "pos"
        p=np.fromstring(g.get(attr),sep=" ").reshape(-1,3)
        p[:,:2]=np.c_[CORNER[0]-p[:,1],.55+p[:,0]]
        g.set(attr,vec(p.ravel()))
        if attr=="pos":g.set("quat",".7071067812 0 0 .7071067812")


def make_side_scene(seed):
    model=make_mobile_scene(seed,configure_side)
    for name,val in zip(("forward_slide","lateral_slide","heading"),(INITIAL[0],INITIAL[1],math.radians(INITIAL[2]))):
        model.key_qpos[0,model.jnt_qposadr[model.joint(name).id]]=val
    return model


def wrap(rad):
    return math.atan2(math.sin(rad),math.cos(rad))


class SideLaydownWorld(GripperShuttle):
    _make_scene=staticmethod(make_side_scene)

    def __init__(self,seed,video_path=None):
        self._legs=[]
        super().__init__(seed,video_path)
        self._wheel_ref=self._d.qpos[self._axles].copy()
        self._v=self._w=0.

    def _encoder_fk(self):
        for data in (self._fk,self._ik):
            for joint in ("forward_slide","lateral_slide","vertical_slide","heading"):
                data.qpos[self._m.jnt_qposadr[self._m.joint(joint).id]]=0.
        result=super()._encoder_fk()
        mj.mj_camlight(self._m,self._fk)
        return result

    def _fix(self):
        # Two simulated surveyed RTK antenna fixes under open sky. Quantize
        # coordinates to 2 mm and apply bounded, correlated millimetric bias.
        t=self._d.time;antennae=[]
        for j in range(2):
            p=self._d.site(f"rtk_antenna_{j}").xpos[:2]
            bias=.0015*np.array([math.sin(.31*t+.6*j),math.cos(.19*t+.5*j)])
            antennae.append(.002*np.round((p+bias)/.002))
        delta=antennae[1]-antennae[0]
        yaw=math.atan2(-delta[0],delta[1])
        center=np.mean(antennae,0)-.4625*np.array([math.cos(yaw),math.sin(yaw)])
        return float(center[0]),float(center[1]),yaw

    def state(self):
        result=super().state()
        x,y,yaw=self._fix()
        result["localization"]=dict(x_m=x,y_m=y,yaw_deg=math.degrees(yaw),source="simulated dual RTK antenna fixes")
        return result

    def observe(self):
        self._encoder_fk()
        frame=RebarWorld.observe(self)
        x,y,a=self._fix();c,s=math.cos(a),math.sin(a)
        T=np.array([[c,-s,0,x],[s,c,0,y],[0,0,1,0],[0,0,0,1.]])
        frame.update(T_base_camera=frame["T_world_camera"].copy(),T_world_base=T)
        frame["T_world_camera"]=T@frame["T_base_camera"]
        return frame

    def _hold(self,seconds):
        if hasattr(self,"_zero"):
            x,y,a=self._fix()
            self._overview.lookat[:]=[x-.35*math.cos(a),y-.35*math.sin(a),.31]
            self._overview.azimuth=27+math.degrees(a)
        return RebarWorld._hold(self,seconds)

    def _command(self,v,w):
        dt=.04
        self._v+=np.clip(v-self._v,-.48*dt,.48*dt)
        self._w+=np.clip(w-self._w,-2.6*dt,2.6*dt)
        speed=(self._v+self._w*TRACK/2*np.array([-1,1,-1,1]))/WHEEL_RADIUS
        measured=self._d.qpos[self._axles]
        self._wheel_ref=np.clip(self._wheel_ref+speed*dt,measured-.34,measured+.34)
        self._d.ctrl[self._motors]=self._wheel_ref
        self._hold(dt)

    def _brake(self):
        for _ in range(20):self._command(0.,0.)
        self._wheel_ref=self._d.qpos[self._axles].copy()
        self._d.ctrl[self._motors]=self._wheel_ref
        self._hold(.24)

    def _turn(self,heading):
        for _ in range(1600):
            angle=wrap(heading-self._fix()[2])
            if abs(angle)<math.radians(.32) :break
            self._command(0.,np.sign(angle)*np.clip(9*abs(angle),.16,2.8))
        else:raise RuntimeError(f"Wheel turn failed to converge: {self._fix()}")
        self._brake()

    def _line(self,goal,heading):
        self._turn(heading)
        f=np.array([math.cos(heading),math.sin(heading)])
        l=np.array([-f[1],f[0]])
        for _ in range(520):
            x,y,yaw=self._fix();rem=np.asarray(goal)-[x,y]
            along=float(rem@f);cross=float(rem@l)
            if abs(along)<.004 and abs(self._v)<.035:break
            speed=float(np.clip(1.4*along,-.50,.50))
            correction=np.clip(2.*cross,-.18,.18)*np.sign(along)
            self._command(speed,np.clip(2.8*wrap(heading+correction-yaw),-.48,.48))
        else:raise RuntimeError(f"Wheel translation failed to converge: {self._fix()}")
        self._brake()

    def navigate_pose(self,x_m,y_m,yaw_deg):
        self._require_active()
        goal=np.asarray([x_m,y_m,yaw_deg],float)
        if not np.isfinite(goal).all():raise ValueError("Expected finite dock coordinates")
        gx,gy,deg=goal
        source=abs(gx)<.18 and abs(gy)<.15 and abs(deg)<12
        receiver=abs(gx-CORNER[0])<.15 and 1.85<=gy<=2.72 and abs(deg-90)<12
        if not(source or receiver):raise ValueError("Requested pose outside the pickup and side delivery docking corridors")
        loaded=bool(self._d.ctrl[self._grip]>128)
        if loaded:
            self.carrying=True
            self._check_drive_pose()
        else:
            self.carrying=False
            if self._encoder_fk()[0][2]<.225:self.move(CARRY,0.)
        begin=float(self._d.time)
        x,y,a=self._fix()
        if source:
            if y>.10:self._line((CORNER[0],0.),math.pi/2)
            self._line((gx,gy),0.)
        else:
            if x<CORNER[0]-.14:self._line((CORNER[0],0.),0.)
            self._line((gx,gy),math.pi/2)
        self._turn(math.radians(deg))
        x,y,a=self._fix()
        self._legs.append(dict(begin_s=begin,end_s=self._d.time,commanded_pose=goal.tolist(),loaded=loaded))
        if math.hypot(gx-x,gy-y)>.030 or abs(wrap(math.radians(deg)-a))>math.radians(1.3):
            raise RuntimeError(f"Dock outside tolerance: {self.state()['localization']}")
        return self.state()

    def finish(self):
        self._hold(1.2);self._record()
        try:
            if self._trace_file:
                q,v,u=map(np.stack,zip(*self._history))
                np.savez_compressed(self._trace_file,time_s=self._times,qpos=q,qvel=v,ctrl=u,seed=self._seed,
                                    nav_legs_json=json.dumps(self._legs))
            return score_side(self._m,self._history,self._times,self._legs,self._d.warning.number)
        finally:self.shutdown()


def score_side(m,history,times,legs,warnings):
    """Reconstruct the trial after the controller disconnects, including all grip checkpoints."""
    d=mj.MjData(m)
    rods=[m.geom(f"stock_{i}_steel").id for i in range(3)]
    bodies=m.geom_bodyid[rods]
    pads={m.body(name).id for name in ("left_left_pad","left_right_pad")}
    wheels={m.geom(n+"_tyre_collision").id for n in WHEELS}
    ground=m.geom("ground").id
    motors=[m.actuator(n+"_motor").id for n in WHEELS]
    tcp=m.site("left_pinch").id
    base=m.body("chassis").id
    path=[]
    peak=np.full(3,-np.inf)
    peak_torque=np.zeros(4)
    grounded=0
    sample_legs=[[] for _ in legs]
    held=[set() for _ in rods]
    for index,(t,(q,v,u)) in enumerate(zip(times,history)):
        d.qpos[:],d.qvel[:],d.ctrl[:]=q,v,u
        mj.mj_forward(m,d)
        xpos=d.geom_xpos[rods].copy()
        if index==0:initial=xpos.copy()
        peak=np.maximum(peak,xpos[:,2]-initial[:,2])
        R=d.xmat[base].reshape(3,3)
        path.append([*d.xpos[base,:2],math.atan2(R[1,0],R[0,0])])
        contacts=[set() for _ in rods];tyres=set()
        for c in d.contact:
            a,b=int(c.geom1),int(c.geom2)
            if ground in (a,b):tyres.update(wheels.intersection((a,b)))
            for i,r in enumerate(rods):
                if r in (a,b):contacts[i].add(b if a==r else a)
        held=[set(m.geom_bodyid[list(items)]) for items in contacts]
        grounded+=int(len(tyres)==4)
        peak_torque=np.maximum(peak_torque,abs(d.actuator_force[motors]))
        for j,leg in enumerate(legs):
            if leg["begin_s"]<=t<=leg["end_s"]:
                relative=(xpos-d.site_xpos[tcp])@d.site_xmat[tcp].reshape(3,3)
                sample_legs[j].append((index,[pads<=h for h in held],[bool(h-pads) for h in held],relative))
    path=np.array(path)
    docks=[];carries=[]
    for leg,samples in zip(legs,sample_legs):
        if not samples:continue
        ix,grip,external,relative=map(np.asarray,zip(*samples))
        goal=np.array(leg["commanded_pose"])
        a=path[ix[-1]]
        result=dict(**leg,true_end_pose=[*a[:2],math.degrees(a[2])],
                    end_error_mm=float(1000*np.linalg.norm(a[:2]-goal[:2])),
                    end_heading_error_deg=abs(math.degrees(wrap(a[2]-math.radians(goal[2])))),
                    path_m=float(np.linalg.norm(np.diff(path[ix,:2],axis=0),axis=1).sum()),
                    turn_travel_deg=float(np.abs(np.diff(np.unwrap(path[ix,2]))).sum()*180/math.pi))
        docks.append(result)
        if leg["loaded"]:
            i=int(np.argmax(grip.mean(axis=0)))
            carries.append(dict(stock=i,bilateral_fraction=float(grip[:,i].mean()),
                                external_contact_fraction=float(external[:,i].mean()),
                                peak_center_slip_mm=float(np.linalg.norm(relative[:,i]-relative[0,i],axis=1).max()*1000),
                                path_m=result["path_m"],turn_travel_deg=result["turn_travel_deg"]))
    goals=np.array([d.geom_xpos[[m.geom(f"gauge_{i}_{j}").id for j in (0,1)]].mean(axis=0) for i in range(3)])
    goals[:,2]=TARGET_HEIGHT
    allocation=min(permutations(range(3)),key=lambda order:np.linalg.norm(xpos[:,:2]-goals[list(order),:2],axis=1).sum())
    stations=[]
    for i,bay in enumerate(allocation):
        g=rods[i];target=goals[bay]
        loads={f"strip_rail_{j}":0. for j in (0,1)}
        for ci,c in enumerate(d.contact):
            if g not in (c.geom1,c.geom2):continue
            name=m.geom(c.geom2 if c.geom1==g else c.geom1).name
            if name in loads:
                force=np.zeros(6);mj.mj_contactForce(m,d,ci,force);loads[name]+=float(max(0.,force[0]))
        idx=m.jnt_dofadr[m.joint(f"stock_{i}_joint").id]
        speed=float(np.linalg.norm(d.qvel[idx:idx+3]));spin=float(np.linalg.norm(d.qvel[idx+3:idx+6]))
        xy=float(1000*np.linalg.norm(xpos[i,:2]-target[:2]))
        axis=math.degrees(math.acos(np.clip(abs(d.xmat[bodies[i]].reshape(3,3)[0,1]),0,1)))
        carried=any(c["stock"]==i and c["bilateral_fraction"]==1 and c["external_contact_fraction"]==0
                    and c["path_m"]>3 and c["turn_travel_deg"]>85 for c in carries)
        released=not bool(held[i]&pads)
        passed=bool(carried and xy<=10 and axis<=5 and min(loads.values())>.1 and released and
                    peak[i]>=.075 and speed<.01 and spin<.2)
        stations.append(dict(stock=i,bay=int(bay)+1,success=passed,uninterrupted_loaded_turn=carried,
                             xy_error_mm=xy,axis_error_deg=axis,released=released,maximum_lift_mm=float(1000*peak[i]),
                             final_speed_m_s=speed,final_spin_rad_s=spin,final_support_normal_N=loads,
                             final_xyz_m=xpos[i].tolist(),target_xyz_m=target.tolist()))
    passed=sum(s["success"] for s in stations)
    return dict(success=bool(passed==3 and not any(warnings) and all(s["end_error_mm"]<=30 and
                     s["end_heading_error_deg"]<=1.3 for s in docks)),stations_passed=passed,
                stations=stations,loaded_legs=carries,docks=docks,all_four_tyres_on_ground_fraction=grounded/len(times),
                peak_wheel_motor_torque_nm=peak_torque.tolist(),warnings=list(map(int,warnings)),
                total_base_path_m=float(np.linalg.norm(np.diff(path[:,:2],axis=0),axis=1).sum()))
