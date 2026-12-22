"""Persistent xArm6 MuJoCo cell. Motion uses encoders; private scoring replays the trial."""
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from xml.etree import ElementTree as ET

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco as mj
import numpy as np

MODEL_DIR = Path(os.environ.get("ELEMENT_MODEL_DIR","/home/aigen/alamin/mujoco/element_gen3_franka")).expanduser().resolve()
sys.path.insert(0,str(MODEL_DIR))
from cover_blocks import Arm, vec
from rebar_place import RADIUS, LENGTH, MASS, cylinder

WIDTH,HEIGHT=640,480
SIDES=("left","right")


def make_scene(seed):
    rng=np.random.default_rng(seed)
    pick=np.array([-.30+rng.uniform(-.024,.024),.20+rng.uniform(-.045,.045),.112])
    yaw=rng.uniform(-.115,.115)
    dest=np.array([-.55+rng.uniform(-.018,.018),.20+rng.uniform(-.025,.025),.112])
    tree=ET.parse(MODEL_DIR/"xarm6.xml")
    world=tree.find("worldbody")
    chassis=world.find("body[@name='chassis']")
    # Fixed camera on the chassis underside; CV depth is +Z optical depth.
    eye=np.array([-.12,-.075,.737])
    look=np.array([-.435,.185,.115])
    forward=look-eye; forward/=np.linalg.norm(forward)
    right=np.cross(forward,[0.,0.,1.]);right/=np.linalg.norm(right)
    up=np.cross(right,forward)
    ET.SubElement(chassis,"camera",name="rack_camera",pos=vec(eye),xyaxes=vec([*right,*up]),fovy="65")
    ET.SubElement(world,"light",pos="-1.2 -.55 .77",dir="1 .35 -.7",castshadow="false",directional="true",diffuse=".65 .65 .65")
    barz=dest[2]-2*RADIUS
    for i,dy in enumerate((-.215,.215)):
        y=dest[1]+dy
        cylinder(world,f"lower_{i}",[dest[0]-.17,y,barz],[dest[0]+.17,y,barz],RADIUS,".43 .26 .19 1")
        for dx in (-.135,.135):
            ET.SubElement(world,"geom",type="box",pos=vec([dest[0]+dx,y,(barz-RADIUS)/2]),
                          size=vec([.015,.035,(barz-RADIUS)/2]),rgba=".24 .31 .33 1")
        ET.SubElement(world,"geom",name=f"rack_{i}",type="box",pos=vec([-.30,.2+dy,(.112-RADIUS)/2]),
                      size=vec([.067,.022,(.112-RADIUS)/2]),rgba=".16 .36 .39 1")
    quat=[math.cos(yaw/2),0,0,math.sin(yaw/2)]
    bar=ET.SubElement(world,"body",name="loose_rebar",pos=vec(pick),quat=vec(quat))
    ET.SubElement(bar,"freejoint",name="loose_joint")
    cylinder(bar,"crossbar",[0,-LENGTH/2,0],[0,LENGTH/2,0],RADIUS,".55 .57 .60 1",MASS)
    bar.find("geom").attrib.update(condim="6",friction="0.8 0.001 0.0003",priority="1")
    for i,y in enumerate(np.arange(-.288,.29,.017)):
        cylinder(bar,f"rib_{i}",[0,y-.001,0],[0,y+.001,0],RADIUS+.0007,".38 .39 .40 1",visual=True)
    keys=tree.find("keyframe")
    for key in list(keys):
        if key.get("name")=="home":
            key.set("qpos",key.get("qpos")+" "+vec([*pick,*quat]))
        else:
            keys.remove(key)
    # Resolve paths to the model assets; the scene file itself is ephemeral.
    for elem in tree.findall("./asset/*[@file]"):
        elem.set("file",str(MODEL_DIR/elem.get("file")))
    with tempfile.NamedTemporaryFile(suffix=".xml") as file:
        tree.write(file.name)
        model=mj.MjModel.from_xml_path(file.name)
    return model


class RebarWorld:
    _make_scene=staticmethod(make_scene)
    def __init__(self,seed,video_path=None,miss_first_close=None):
        if miss_first_close is None:
            miss_first_close=os.environ.get("SENSED_REBAR_MISS_FIRST_CLOSE","0")=="1"
        self._miss_first_close=bool(miss_first_close)
        self._dropped_close_time=None
        self._m=self._make_scene(seed)
        self._d=mj.MjData(self._m)
        self._fk=mj.MjData(self._m)
        self._ik=mj.MjData(self._m)
        for d in (self._d,self._ik,self._fk):
            mj.mj_resetDataKeyframe(self._m,d,self._m.key("home").id)
            mj.mj_forward(self._m,d)
        a=Arm.__new__(Arm)
        a.side="left"
        j=[self._m.joint(f"left_xarm_joint{i}").id for i in range(1,7)]
        a.q=self._m.jnt_qposadr[j]; a.v=self._m.jnt_dofadr[j];a.limits=self._m.jnt_range[j].copy()
        a.act=[self._m.actuator(f"left_xarm_joint{i}").id for i in range(1,7)]
        a.site=self._m.site("left_pinch").id
        self._arm=a
        self._grip=self._m.actuator("left_grip").id
        self._fgrip=self._m.joint("left_left_driver_joint").qposadr[0]
        self._renderer=mj.Renderer(self._m,height=HEIGHT,width=WIDTH)
        self._opts=mj.MjvOption();self._opts.geomgroup[3:]=0
        self._video=None
        self._overview=mj.MjvCamera()
        self._overview.lookat[:]=[-.35,.17,.31]
        self._overview.distance=1.72;self._overview.azimuth=27;self._overview.elevation=-19
        if video_path:
            path=Path(video_path);path.parent.mkdir(parents=True,exist_ok=True)
            self._video=subprocess.Popen(["ffmpeg","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24",
                "-s",f"{WIDTH}x{HEIGHT}","-r","25","-i","-","-c:v","libx264","-pix_fmt","yuv420p","-movflags","+faststart",str(path)],stdin=subprocess.PIPE)
        self._history=[];self._step=0;self._done=False
        home=self._encoder_fk()[1]
        self._nominal_yaw=(1 if home[0,1]>0 else -1)*math.pi/2
        self._hold(.4)

    def _require_active(self):
        if self._done: raise RuntimeError("Trial has ended")

    def _encoder_fk(self):
        a=self._arm
        self._fk.qpos[a.q]=self._d.qpos[a.q]
        mj.mj_kinematics(self._m,self._fk)
        return self._fk.site_xpos[a.site].copy(),self._fk.site_xmat[a.site].reshape(3,3).copy()

    def state(self):
        self._require_active()
        return dict(joint_rad=self._d.qpos[self._arm.q].tolist(),pinch_xyz_m=self._encoder_fk()[0].tolist(),
                    jaw_driver_rad=float(self._d.qpos[self._fgrip]),sim_time_s=float(self._d.time))

    def _record(self):
        # A private physics checkpoint for the post-trial evaluator. Commands
        # and sensor acquisition never consult this history.
        self._history.append((self._d.qpos.copy(),self._d.qvel.copy(),self._d.ctrl.copy()))

    def _hold(self,seconds):
        self._require_active()
        for _ in range(max(1,round(seconds/self._m.opt.timestep))):
            mj.mj_step(self._m,self._d);self._step+=1
            if self._step%10==0:self._record()
            if self._video and self._step%round(.04/self._m.opt.timestep)==0:
                self._renderer.update_scene(self._d,camera=self._overview,scene_option=self._opts)
                self._video.stdin.write(self._renderer.render().tobytes())

    def observe(self):
        self._require_active()
        self._renderer.update_scene(self._d,camera="rack_camera",scene_option=self._opts)
        rgb=self._renderer.render().copy()
        self._renderer.enable_depth_rendering()
        depth=self._renderer.render().copy()
        self._renderer.disable_depth_rendering()
        cid=self._m.camera("rack_camera").id
        focal=.5*HEIGHT/np.tan(np.deg2rad(self._m.cam_fovy[cid]/2))
        K=np.array([[focal,0,(WIDTH-1)/2],[0,focal,(HEIGHT-1)/2],[0,0,1.]])
        # Extrinsic calibration is fixed in the parked chassis frame.
        T=np.eye(4);T[:3,3]=self._fk.cam_xpos[cid]
        T[:3,:3]=self._fk.cam_xmat[cid].reshape(3,3)@np.diag([1,-1,-1])
        return dict(rgb=rgb,depth_m=np.round(depth,3),K=K,T_world_camera=T)

    def move(self,xyz,yaw=0.):
        self._require_active()
        xyz=np.asarray(xyz,dtype=float);yaw=float(yaw)
        if xyz.shape!=(3,) or not np.isfinite(xyz).all() or not math.isfinite(yaw):
            raise ValueError("Finite xyz and yaw required")
        if np.any(xyz<[-.76,-.07,.085]) or np.any(xyz>[-.12,.48,.40]) or abs(yaw)>np.deg2rad(30):
            raise ValueError("Pose outside supported manipulation workspace")
        a=self._arm
        start,rotation=self._encoder_fk()
        first=math.atan2(rotation[1,0],rotation[0,0])
        target=self._nominal_yaw+yaw
        angle=math.atan2(math.sin(target-first),math.cos(target-first))
        self._ik.qpos[a.q]=self._d.qpos[a.q]
        for t in np.linspace(0,1,48):
            s=t*t*(3-2*t)
            u=first+s*angle; c,si=math.cos(u),math.sin(u)
            a.rot=np.array([[c,si,0],[si,-c,0],[0,0,-1.]])
            a.ik(self._m,self._ik,start+s*(xyz-start))
            self._d.ctrl[a.act]=self._ik.qpos[a.q]
            self._hold(.03)
        # Compensate gravity-induced servo deflection from encoder FK.
        # The vertical correction is bounded when the requested target is near a fixture.
        self._hold(.16)
        bias=np.zeros(3)
        for _ in range(18):
            error=xyz-self._encoder_fk()[0]
            if np.linalg.norm(error)<.0004:
                break
            bias=np.clip(bias+.35*error,[-.020,-.020,-.004],[.020,.020,.012])
            a.ik(self._m,self._ik,xyz+bias)
            self._d.ctrl[a.act]=self._ik.qpos[a.q]
            self._hold(.045)
        self._hold(.08)
        return self.state()

    def close(self):
        self._require_active()
        if self._miss_first_close and self._dropped_close_time is None:
            # Drop one actuator command; the public feedback remains ordinary
            # encoder feedback for the unchanged physical actuator.
            self._dropped_close_time=float(self._d.time)
        else:
            self._d.ctrl[self._grip]=255
        self._hold(.6)
        return self.state()

    def open(self):
        self._d.ctrl[self._grip]=0
        self._hold(.64)
        return self.state()

    def settle(self,seconds):
        if not math.isfinite(seconds) or not 0<seconds<=5:raise ValueError("Expected 0 < seconds <= 5")
        self._hold(seconds)
        return self.state()

    def shutdown(self):
        if self._done:return
        self._done=True
        try:
            if self._video:
                self._video.stdin.close()
                if self._video.wait():raise RuntimeError("FFmpeg failed")
        finally:self._renderer.close()

    def finish(self):
        self._hold(1.2);self._record()
        try:
            score=evaluate_trial(self._m,self._history,self._d.warning.number)
            score["injected_fault"] = ({"kind":"missed_first_close", "sim_time_s":self._dropped_close_time}
                                       if self._dropped_close_time is not None else None)
            return score
        finally:self.shutdown()


def evaluate_trial(model,checkpoints,warnings):
    """Private ground-truth replay after the agent has ended the trial."""
    d=mj.MjData(model)
    rod=model.geom("crossbar").id;bid=model.geom_bodyid[rod]
    pads={"left_left_pad","left_right_pad"};supports={"lower_0","lower_1"}
    axis=model.joint("loose_joint").dofadr[0]
    peak=0.;bilateral=False
    for n,(qpos,qvel,ctrl) in enumerate(checkpoints):
        d.qpos[:]=qpos;d.qvel[:]=qvel;d.ctrl[:]=ctrl;mj.mj_forward(model,d)
        pos=d.xpos[bid]
        if n==0: initial=pos.copy()
        lift=pos[2]-initial[2];peak=max(peak,lift)
        names={model.body(model.geom_bodyid[c.geom1 if c.geom2==rod else c.geom2]).name
               for c in d.contact if rod in (c.geom1,c.geom2)}
        bilateral=bilateral or (lift>.040 and pads<=names)
    lower=[model.geom(n).id for n in sorted(supports)]
    dest=d.geom_xpos[lower].mean(0);dest[2]+=2*RADIUS
    load={n:0. for n in supports};resting_on=set()
    for j,c in enumerate(d.contact):
        if rod not in (c.geom1,c.geom2):continue
        other=c.geom1 if c.geom2==rod else c.geom2
        name=model.geom(other).name;resting_on.add(name)
        if name in load:
            f=np.empty(6);mj.mj_contactForce(model,d,j,f);load[name]+=max(0.,f[0])
    xy=float(np.linalg.norm(pos[:2]-dest[:2]))
    heading=float(np.rad2deg(np.arccos(np.clip(abs(d.xmat[bid].reshape(3,3)[1,1]),0.,1.))))
    v=float(np.linalg.norm(d.qvel[axis:axis+3]));omega=float(np.linalg.norm(d.qvel[axis+3:axis+6]))
    driver=model.joint("left_left_driver_joint").qposadr[0]
    released=(not pads.intersection(names) and d.qpos[driver]<.2)
    good=bilateral and peak>=.075 and min(load.values())>=.1 and released and v<.01 and omega<.2 and xy<=.010 and heading<=5 and not any(warnings)
    return dict(success=bool(good),measured_bilateral_lift=bool(bilateral),maximum_lift_mm=float(1000*peak),
                released=bool(released),final_contacts=sorted(resting_on),final_support_normal_N=load,
                final_speed_m_s=v,final_spin_rad_s=omega,xy_error_mm=1000*xy,axis_error_deg=heading,
                initial_xyz_m=initial.tolist(),target_xyz_m=dest.tolist(),final_xyz_m=pos.copy().tolist(),
                warnings=[int(x) for x in warnings])
