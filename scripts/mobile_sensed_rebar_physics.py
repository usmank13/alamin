"""Wheel-driven, three-bay Element workcell; public motions use wheel/joint encoders."""
import math
from pathlib import Path
import tempfile
from xml.etree import ElementTree as ET

import os
os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco as mj
import numpy as np

from sensed_rebar_physics import RebarWorld,MODEL_DIR,RADIUS,LENGTH,MASS,cylinder,vec

PITCH=1.50
BAYS=3
WHEEL_RADIUS=.1714
WHEELS=("left_front","right_front","left_rear","right_rear")
RACK_HEIGHT=.176
TARGET_HEIGHT=.112


def _wheels(chassis,root):
    # X translation and normal compliance are actual passive degrees of freedom.
    # Straight-lane constraint suppresses lateral motion, yaw, pitch and roll.
    ET.SubElement(chassis,"joint",name="forward_slide",type="slide",axis="1 0 0",damping=".5")
    ET.SubElement(chassis,"joint",name="vertical_slide",type="slide",axis="0 0 1",damping="18")
    ET.SubElement(chassis,"inertial",mass="72",pos="0 0 .65",diaginertia="21 15 24")
    actuators=ET.SubElement(root,"actuator")
    for wheel in WHEELS:
        side,end=wheel.split("_")
        collision=chassis.find(f"geom[@name='{wheel}_tyre_collision']")
        center=collision.get("pos")
        wheelbody=ET.SubElement(chassis,"body",name=wheel+"_wheel",pos=center)
        ET.SubElement(wheelbody,"inertial",mass="5",pos="0 0 0",diaginertia=".045 .075 .045")
        joint=wheel+"_axle"
        ET.SubElement(wheelbody,"joint",name=joint,type="hinge",axis="0 1 0",damping=".07",armature=".015")
        for g in [collision]+[chassis.find(f"geom[@name='{end}_{side}_wheel_{name}']") for name in ("tyre","hub")]:
            chassis.remove(g);g.set("pos","0 0 0");wheelbody.append(g)
        collision.set("friction","1.0 .004 .0001")
        ET.SubElement(actuators,"position",name=wheel+"_motor",joint=joint,kp="110",kv="18",
                      forcelimited="true",forcerange="-35 35")


def make_mobile_scene(seed, configure=None):
    rng=np.random.default_rng(seed)
    tree=ET.parse(MODEL_DIR/"xarm6.xml")
    root=tree.getroot();world=root.find("worldbody");chassis=world.find("body[@name='chassis']")
    _wheels(chassis,root)
    eye=np.array([-.12,-.075,.737]);look=np.array([-.435,.185,.115])
    forward=look-eye;forward/=np.linalg.norm(forward);right=np.cross(forward,[0.,0.,1.]);right/=np.linalg.norm(right)
    ET.SubElement(chassis,"camera",name="rack_camera",pos=vec(eye),xyaxes=vec([*right,*np.cross(right,forward)]),fovy="65")
    ET.SubElement(world,"light",pos="-1.2 -.55 .77",dir="1 .35 -.7",castshadow="false",directional="true",diffuse=".65 .65 .65")
    start=-.55;finish=start+(BAYS-1)*PITCH
    # Gauge locations are measured by vision; the slot coordinates are not
    # exposed to commands. Rails are continuous through all three stations.
    ymid=.20+rng.uniform(-.020,.020)
    target_x=start+np.arange(BAYS)*PITCH+rng.uniform(-.022,.022,BAYS)
    barz=TARGET_HEIGHT-2*RADIUS
    for rail,dy in enumerate((-.215,.215)):
        y=ymid+dy
        cylinder(world,f"strip_rail_{rail}",[start-.36,y,barz],[finish+.42,y,barz],RADIUS,".43 .26 .19 1")
        for i,x in enumerate(np.arange(start-.31,finish+.43,.49)):
            ET.SubElement(world,"geom",name=f"chair_{rail}_{i}",type="box",pos=vec([x,y,(barz-RADIUS)/2]),size=vec([.016,.035,(barz-RADIUS)/2]),rgba=".24 .31 .33 1")
        for i,x in enumerate(target_x):
            cylinder(world,f"gauge_{i}_{rail}",[x-.015,y,barz],[x+.015,y,barz],RADIUS+.0005,".97 .83 .025 1",visual=True)
    for j in range(-1,14):
        if j%6==0:continue
        x=start+j*.25
        cylinder(world,f"prelaid_{j+1}",[x,ymid-LENGTH/2,TARGET_HEIGHT],[x,ymid+LENGTH/2,TARGET_HEIGHT],RADIUS,".39 .21 .14 1")
    for i in range(BAYS):
        rack_x=i*PITCH-.30
        for j,dy in enumerate((-.148,.148)):
            top=RACK_HEIGHT-RADIUS
            ET.SubElement(world,"geom",name=f"rack_{i}_{j}",type="box",pos=vec([rack_x,.20+dy,top-.006]),
                          size=vec([.066,.017,.006]),rgba=".16 .36 .39 1")
            leg_h=(top-.012)/2
            for suffix,dx in (("aft",-.056),("fore",.056)):
                ET.SubElement(world,"geom",name=f"rack_{i}_{j}_{suffix}",type="box",
                              pos=vec([rack_x+dx,.20+dy,leg_h]),size=vec([.007,.013,leg_h]),rgba=".16 .36 .39 1")
        p=[rack_x+rng.uniform(-.022,.022),.20+rng.uniform(-.035,.035),RACK_HEIGHT]
        yaw=rng.uniform(-.11,.11)
        body=ET.SubElement(world,"body",name=f"stock_{i}",pos=vec(p),quat=vec([np.cos(yaw/2),0,0,np.sin(yaw/2)]))
        ET.SubElement(body,"freejoint",name=f"stock_{i}_joint")
        cylinder(body,f"stock_{i}_steel",[0,-LENGTH/2,0],[0,LENGTH/2,0],RADIUS,".55 .57 .60 1",MASS)
        body.find("geom").attrib.update(condim="6",friction="0.8 0.001 0.0003",priority="1")
        for j,y in enumerate(np.arange(-.288,.29,.017)):
            cylinder(body,f"stock_{i}_rib_{j}",[0,y-.001,0],[0,y+.001,0],RADIUS+.0007,".38 .39 .40 1",visual=True)
    if configure is not None:
        configure(world,chassis)
    keys=root.find("keyframe");keys.clear();ET.SubElement(keys,"key",name="home")
    for e in root.findall("./asset/*[@file]"):e.set("file",str(MODEL_DIR/e.get("file")))
    with tempfile.NamedTemporaryFile(suffix=".xml") as stream:
        tree.write(stream.name);m=mj.MjModel.from_xml_path(stream.name)
    ref=mj.MjModel.from_xml_path(str(MODEL_DIR/"xarm6.xml"))
    k=ref.key("home").id
    for i in range(ref.njnt):
        name=ref.joint(i).name
        m.key_qpos[0,m.jnt_qposadr[m.joint(name).id]]=ref.key_qpos[k,ref.jnt_qposadr[i]]
    for i in range(ref.nu):
        m.key_ctrl[0,m.actuator(ref.actuator(i).name).id]=ref.key_ctrl[k,i]
    return m


class MobileRebarWorld(RebarWorld):
    _make_scene=staticmethod(make_mobile_scene)

    def __init__(self,seed,video_path=None):
        self._seed=int(seed)
        self._trace_file=Path(video_path).with_name(Path(video_path).stem+"_physics.npz") if video_path else None
        self._times=[]
        super().__init__(seed=seed,video_path=video_path)
        self._axles=[self._m.jnt_qposadr[self._m.joint(w+"_axle").id] for w in WHEELS]
        self._motors=[self._m.actuator(w+"_motor").id for w in WHEELS]
        self._zero=np.asarray(self._d.qpos[self._axles]).copy()

    def _odometry(self):
        return float(WHEEL_RADIUS*np.mean(self._d.qpos[self._axles]-self._zero))

    def state(self):
        result=super().state()
        result.update(wheel_odometry_m=self._odometry(),frame="chassis, +X forward, +Y left, +Z up")
        return result

    def observe(self):
        result=super().observe()
        T=np.eye(4);T[0,3]=self._odometry()
        result["T_base_camera"]=result["T_world_camera"].copy()
        result["T_world_base"]=T
        result["T_world_camera"]=T@result["T_base_camera"]
        return result

    def _record(self):
        super()._record()
        self._times.append(self._d.time)

    def _hold(self,seconds):
        if hasattr(self,"_zero"):
            self._overview.lookat[0]=-.35+self._odometry()
        return super()._hold(seconds)

    def _check_drive_pose(self):
        if self._encoder_fk()[0][2]<.225 or self._d.qpos[self._fgrip]>.12:
            raise ValueError("Before driving, open the gripper and retract its pinch point above 0.225 m")

    def drive(self,distance_m):
        self._require_active();distance=float(distance_m)
        if not math.isfinite(distance) or abs(distance)>1.60:
            raise ValueError("One drive command must be between -1.60 and +1.60 m")
        if not -.12<=self._odometry()+distance<=3.20: raise ValueError("Requested travel extends beyond work lane")
        self._check_drive_pose()
        start=self._d.qpos[self._axles].copy()
        duration=max(.6,2*abs(distance)/.36)
        for t in np.linspace(0,1,math.ceil(duration/.020)+1):
            u=t**3*(10+t*(-15+6*t))
            self._d.ctrl[self._motors]=start+u*distance/WHEEL_RADIUS
            self._hold(.020)
        self._hold(.6)
        return self.state()

    def finish(self):
        self._hold(1.2);self._record()
        try:
            if self._trace_file:
                qpos,qvel,ctrl=map(np.stack,zip(*self._history))
                np.savez_compressed(self._trace_file,time_s=self._times,qpos=qpos,qvel=qvel,ctrl=ctrl,seed=self._seed)
            return evaluate_mobile(self._m,self._history,self._times,self._d.warning.number,self._odometry())
        finally:self.shutdown()


def evaluate_mobile(m,history,times,warnings,odom):
    d=mj.MjData(m)
    rods=[m.geom(f"stock_{i}_steel").id for i in range(BAYS)]
    wheels={m.geom(w+"_tyre_collision").id for w in WHEELS}
    floor=m.geom("ground").id;peak_torque=np.zeros(4);wheel_ground_samples=0
    peak=np.zeros(BAYS);grasp=[False]*BAYS;peak_travel=0.
    lift_time=[None]*BAYS
    for n,(q,v,u) in enumerate(history):
        d.qpos[:]=q;d.qvel[:]=v;d.ctrl[:]=u;mj.mj_forward(m,d)
        pos=d.geom_xpos[rods].copy();base=d.body("chassis").xpos.copy()
        if n==0: initial=pos.copy();base0=base.copy()
        peak_travel=max(peak_travel,base[0]-base0[0]);peak=np.maximum(peak,pos[:,2]-initial[:,2])
        held=[set() for _ in rods];grounded=set()
        for c in d.contact:
            pair=(c.geom1,c.geom2)
            if floor in pair: grounded.update(w for w in pair if w in wheels)
            for i,g in enumerate(rods):
                if g in pair:held[i].add(m.body(m.geom_bodyid[pair[1] if pair[0]==g else pair[0]]).name)
        for i in range(BAYS):
            if {"left_left_pad","left_right_pad"}<=held[i] and pos[i,2]>initial[i,2]+.04:
                grasp[i]=True
                if lift_time[i] is None:lift_time[i]=times[n]
        if len(grounded)==4:wheel_ground_samples+=1
        peak_torque=np.maximum(peak_torque,np.abs(d.actuator_force[[m.actuator(w+"_motor").id for w in WHEELS]]))
    results=[]
    for i,g in enumerate(rods):
        goal=d.geom_xpos[[m.geom(f"gauge_{i}_{j}").id for j in (0,1)]].mean(axis=0)
        goal[2]+=2*RADIUS
        body=m.geom_bodyid[g];idx=m.jnt_dofadr[m.joint(f"stock_{i}_joint").id]
        xy=float(np.linalg.norm(pos[i,:2]-goal[:2]));yaw=float(np.degrees(np.arccos(np.clip(abs(d.xmat[body].reshape(3,3)[1,1]),0.,1.))))
        loads={f"strip_rail_{j}":0. for j in (0,1)}
        touches=set()
        for ci,c in enumerate(d.contact):
            if g not in (c.geom1,c.geom2):continue
            other=c.geom2 if c.geom1==g else c.geom1
            name=m.geom(other).name;touches.add(name)
            if name in loads:
                force=np.zeros(6);mj.mj_contactForce(m,d,ci,force);loads[name]+=max(0.,force[0])
        released=not {"left_left_pad","left_right_pad"}.intersection(held[i])
        speed=float(np.linalg.norm(d.qvel[idx:idx+3]));spin=float(np.linalg.norm(d.qvel[idx+3:idx+6]))
        good=grasp[i] and peak[i]>=.075 and released and min(loads.values())>.1 and speed<.01 and spin<.2 and xy<=.010 and yaw<=5
        results.append(dict(bay=i+1,stock=f"stock_{i}",success=bool(good),measured_bilateral_lift=grasp[i],
                            first_grasped_lift_time_s=lift_time[i],maximum_lift_mm=1000*peak[i],released=released,
                            final_contacts=sorted(touches),xy_error_mm=1000*xy,axis_error_deg=yaw,
                            final_support_normal_N=loads,final_speed_m_s=speed,final_spin_rad_s=spin,
                            initial_xyz_m=initial[i].tolist(),final_xyz_m=pos[i].tolist(),target_xyz_m=goal.tolist()))
    return dict(success=bool(all(r["success"] for r in results) and peak_travel>=2.85 and not any(warnings)),
                stations=results,stations_passed=sum(r["success"] for r in results),true_base_travel_m=float(base[0]-base0[0]),
                peak_forward_base_displacement_m=peak_travel,wheel_odometry_m=odom,
                all_four_tyres_on_ground_fraction=wheel_ground_samples/len(history),peak_wheel_motor_torque_nm=peak_torque.tolist(),
                warnings=[int(x) for x in warnings])
