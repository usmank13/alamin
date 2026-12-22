"""RGB-D inspection, pickup and placement for a shared laydown and form."""
from io import BytesIO
import math

import numpy as np
from PIL import Image, ImageDraw

from sensed_rebar_vision import RADIUS, _fit, _record, _samples, _verify_ends
from mobile_rebar_vision import _local_frame

CARRY = np.array([-.45, .20, .30])
LENGTH = .60


def _bar_fits(points, normals, colors, frame):
    red,green,blue=colors.T
    gray=((blue>=red-3)&(green>=red-3)&(colors.max(axis=1)-colors.min(axis=1)<42)
          &(colors.mean(axis=1)>38)&(abs(normals[:,1])<.46))
    # A carried bar can partially occlude one directly below it.
    full, partial=[], []
    for cloud in (points[gray&(points[:,2]<.154)],points[gray&(points[:,2]>=.154)]):
        for _ in range(6):
            fit=_fit(cloud,1,LENGTH)
            if fit is None:break
            p,axis=fit["center"].copy(),fit["axis"]
            rel=cloud-p
            cloud=cloud[(abs(rel[:,:2]@[-axis[1],axis[0]])>.015)|(abs(rel[:,2])>.022)]
            if _verify_ends(fit,frame,LENGTH):
                full.append(_record(fit,math.atan2(-axis[0],axis[1])))
            else:
                partial.append(dict(xyz_m=p.tolist(),axis_xy=axis.tolist(),observed_length_m=fit["span"]))
    return sorted(full,key=lambda b:tuple(b["xyz_m"][:2])),partial


def _marker_clusters(points, colors):
    r,g,b=colors.T
    yellow=points[(r>1.75*b+20)&(g>1.7*b+20)&(g>.72*r)&(r>80)]
    if len(yellow)<8:return []
    groups=[]
    ys=yellow[np.argsort(yellow[:,1])]
    for band in np.split(ys,np.flatnonzero(np.diff(ys[:,1])>.10)+1):
        xs=band[np.argsort(band[:,0])]
        for cluster in np.split(xs,np.flatnonzero(np.diff(xs[:,0])>.05)+1):
            if len(cluster)<7:continue
            lo,hi=np.percentile(cluster,[5,95],axis=0)
            if not (.005<hi[0]-lo[0]<.045 and hi[1]-lo[1]<.03 and hi[2]-lo[2]<.025):continue
            c=np.median(cluster,axis=0);c[0]=(lo[0]+hi[0])/2
            groups.append(c)
    return groups


def _project(frame, points):
    t,k=frame["T_world_camera"],frame["K"]
    cam=(points-t[:3,3])@t[:3,:3]
    uv=cam[:,:2]/cam[:,2:]*[k[0,0],k[1,1]]+[k[0,2],k[1,2]]
    return uv,cam[:,2]


def _held_fit(points,normals,colors,frame,pinch):
    # Loaded turns can pitch the carried cylinder. Fit its 3-D axis before
    # casting rays beyond its visible endpoints.
    r,g,b=colors.T
    keep=((b>=r-3)&(g>=r-3)&(np.ptp(colors,axis=1)<42)&(colors.mean(axis=1)>38)
          &(abs(normals[:,1])<.46)&(abs(points[:,0]-pinch[0])<.075)
          &(abs(points[:,2]-pinch[2])<.055)&(abs(points[:,1]-pinch[1])<.36))
    cloud=points[keep]
    if len(cloud)<40:return None
    rng=np.random.default_rng(510)
    trial=cloud[rng.choice(len(cloud),min(1100,len(cloud)),replace=False)]
    pairs=trial[rng.integers(len(trial),size=(500,2))]
    delta=pairs[:,1]-pairs[:,0]
    good=(abs(delta[:,1])>.13)&(abs(delta[:,0])<.20*abs(delta[:,1]))&(abs(delta[:,2])<.20*abs(delta[:,1]))
    best=0
    for (a,_),v in zip(pairs[good],delta[good]):
        v=v/v[1]
        rel=trial-a-(trial[:,1]-a[1])[:,None]*v
        mask=np.linalg.norm(rel[:,[0,2]],axis=1)<.004
        bins=np.unique(np.floor(trial[mask,1]/.012)).size
        score=bins*np.sqrt(mask.sum())
        if bins>=12 and score>best:
            center,axis,best=a,v,score
    if not best:return None
    for tol in (.005,.004,.003):
        rel=cloud-center-(cloud[:,1]-center[1])[:,None]*axis/axis[1]
        hit=cloud[np.linalg.norm(rel[:,[0,2]],axis=1)<tol]
        if len(hit)<30:return None
        center=hit.mean(axis=0)
        axis=np.linalg.eigh(np.cov(hit.T))[1][:,-1]
    if axis[1]<0:axis=-axis
    lo,hi=np.percentile((hit-center)@axis,[.05,99.95])
    if not LENGTH*.32<hi-lo<LENGTH*1.03:return None
    edges=[center+lo*axis,center+hi*axis]
    valid=[]
    for sign,end in zip((-1,1),edges):
        uv,z=_project(frame,end+sign*np.arange(.003,.030,.001)[:,None]*axis)
        u,v=np.rint(uv).astype(int).T
        depth=frame["depth_m"]
        inside=(u>=0)&(v>=0)&(u<depth.shape[1])&(v<depth.shape[0])
        free=np.zeros(len(z),bool)
        free[inside]=depth[v[inside],u[inside]]>z[inside]+.018
        valid.append(bool(np.any(np.convolve(free,np.ones(8),"valid")==8)))
    if not any(valid):return None
    if all(valid) and abs(hi-lo-LENGTH)>.025:return None
    whole=(edges[0]+edges[1])/2 if all(valid) else (
        edges[0]+(.5*LENGTH-.002)*axis if valid[0] else edges[1]-(.5*LENGTH-.002)*axis)
    if np.linalg.norm(whole-pinch)>.036:return None
    fit=dict(center=whole,axis=axis[:2]/np.linalg.norm(axis[:2]),span=hi-lo,n=len(hit),
             visible_ends=sum(valid),observed_center=(edges[0]+edges[1])/2,
             center_basis="3-D depth line with verified endpoints")
    return _record(fit,math.atan2(-axis[0],axis[1]))


def _free_fraction(frame, center, axis):
    # Rays ending behind the expected crossbar show directly visible empty space.
    offsets=np.linspace(-.255,.255,55)
    uv,z=_project(frame,center+offsets[:,None]*np.r_[axis,0])
    x,y=np.rint(uv).astype(int).T
    depth=frame["depth_m"]
    inside=(x>=0)&(x<depth.shape[1])&(y>=0)&(y<depth.shape[0])&(z>0)
    return float(np.count_nonzero(depth[y[inside],x[inside]]>z[inside]+.018)/len(z))


def _gaps(frame,world_from_base,markers,bars):
    gaps=[]
    for a in markers:
        choices=[b for b in markers if .32 < b[1]-a[1] < .53 and abs(b[0]-a[0])<.07 and abs(b[2]-a[2])<.014]
        if not choices:continue
        b=min(choices,key=lambda q:abs(q[0]-a[0]))
        center=(a+b)/2;center[2]+=2*RADIUS
        axis=b[:2]-a[:2]; axis=axis/np.linalg.norm(axis)
        occupied=False
        for bar in bars:
            p=np.asarray(bar["xyz_m"]);u=np.asarray(bar["axis_xy"]);delta=center-p
            if (abs(delta[2])<.019 and abs(delta[:2]@[-u[1],u[0]])<.023
                    and abs(delta[:2]@u)<bar["observed_length_m"]*.5):
                occupied=True
        free=_free_fraction(frame,center,axis)
        dock=world_from_base@np.array([center[0]+.55,center[1]-.20,0,1])
        gaps.append(dict(xyz_m=center.tolist(),yaw_rad=math.atan2(-axis[0],axis[1]),
                         occupancy="occupied" if occupied else ("empty" if free>=.32 else "uncertain"),
                         free_ray_fraction=round(free,3),marker_pair_m=[a.tolist(),b.tolist()],
                         recommended_dock_xyyaw_deg=[*dock[:2].tolist(),math.degrees(math.atan2(world_from_base[1,0],world_from_base[0,0]))]))
    return sorted(gaps,key=lambda g:tuple(g["xyz_m"][:2]))


def _image(frame,obs):
    im=Image.fromarray(frame["rgb"]).copy();draw=ImageDraw.Draw(im)
    for bar in obs["bars"]:
        p=np.asarray(bar["observed_center_m"]);half=np.r_[bar["axis_xy"],0]*bar["observed_length_m"]/2
        pts,_=_project(frame,np.array([p-half,p+half]))
        draw.line([tuple(v) for v in pts],fill="#43dbef",width=2)
    for key,label,color in (("stock","S","#43dbef"),("gaps","G","#ffdb52")):
        for item in obs[key]:
            (x,y)=_project(frame,np.array([item["xyz_m"]]))[0][0]
            draw.ellipse((x-5,y-5,x+5,y+5),outline=color,width=2)
            draw.text((x+6,y-14),label+str(item["index"]),fill=color,stroke_fill="black",stroke_width=1)
    out=BytesIO();im.save(out,format="JPEG",quality=85)
    return out.getvalue()


class SideLaydownSkills:
    def __init__(self, world):
        self.world=world
        self.last=None
        self.carry_verified=False

    def _sense(self):
        f=self.world.observe()
        local=_local_frame(f)
        cloud,normals,colors=_samples(local)
        bars,partial=_bar_fits(cloud,normals,colors,local)
        gaps=_gaps(local,f["T_world_base"],_marker_clusters(cloud,colors),bars+partial)
        state=self.world.state();pinch=np.array(state["pinch_xyz_m"])
        held=[b for b in bars if np.linalg.norm(np.asarray(b["xyz_m"])-pinch)<.036 and state["jaw_driver_rad"]>.12]
        if not held and state["jaw_driver_rad"]>.12 and self.carry_verified:
            candidate=_held_fit(cloud,normals,colors,local,pinch)
            if candidate:
                held=[candidate]
                bars.append(candidate)
        # Rack candidates are on the ground-side timbers at the source dock.
        # The dock region comes from odometry; each candidate pose is measured.
        in_yard=np.linalg.norm(np.asarray(f["T_world_base"])[:2,3])<.45
        stock=[dict(b) for b in bars if in_yard and .092<b["xyz_m"][2]<.148 and b not in held]
        for group in (gaps,stock):
            for i,item in enumerate(group):item["index"]=i
        obs=dict(stock=stock,gaps=gaps,bars=bars,encoders=state,carried_bar=held[0] if held else None,
                 holding_verified=bool(held),prior_lift_verified=self.carry_verified,
                 frame="chassis metres; +X forward, +Y left; yaw radians from +Y bar axis")
        return local,obs

    def camera(self):
        frame,self.last=self._sense()
        return self.last,_image(frame,self.last)

    def inspect(self):
        _,self.last=self._sense()
        return self.last

    def _selected(self,key,index):
        if type(index) is not int or index<0:raise ValueError("Use a zero-based index from the current camera observation.")
        current=self._sense()[1]
        reported=self.last if self.last is not None else current
        if index>=len(reported[key]):raise ValueError(f"No observed {key} index {index}.")
        ref=np.array(reported[key][index]["xyz_m"])
        near=[e for e in current[key] if np.linalg.norm(np.array(e["xyz_m"])-ref)<.025]
        if len(near)!=1:raise ValueError("The selected geometry is no longer visible at its observed position; inspect again.")
        return near[0],current

    def pick(self,stock_index):
        selected,obs=self._selected("stock",stock_index)
        if obs["carried_bar"] or self.carry_verified:raise ValueError("A pickup is already active.")
        p=np.array(selected["xyz_m"]);yaw=selected["yaw_rad"]
        self.world.open()
        self.world.move(p+[0,0,.105],yaw)
        self.world.move(p+[0,0,.001],yaw)
        self.world.close()
        self.world.move(p+[0,0,.105],yaw)
        lifted=self._sense()[1]
        b=lifted["carried_bar"]
        if not b or b["xyz_m"][2]-p[2]<.080:
            self.last=lifted
            return dict(ok=False,status="lift_unverified",observations=lifted)
        self.carry_verified=True
        self.world.move(CARRY,yaw)
        obs=self.inspect()
        return dict(ok=True,status="carry",lift_mm=round(1000*(b["xyz_m"][2]-p[2]),2),
                    carry_bar=obs["carried_bar"],encoders=obs["encoders"])

    def _withhold(self, status, corrections):
        self.world.move(CARRY, 0.)
        obs = self.inspect()
        return dict(ok=False, status=status, corrections=corrections,
                    holding_verified=obs["holding_verified"], encoders=obs["encoders"])

    def place(self,gap_index):
        selected,obs=self._selected("gaps",gap_index)
        if not self.carry_verified or obs["encoders"]["jaw_driver_rad"]<.12:
            raise ValueError("A camera-verified pickup and closed gripper are required.")
        if selected["occupancy"]!="empty":raise ValueError("The selected gap is occupied or not verified empty.")
        goal=np.array(selected["xyz_m"]);yaw=selected["yaw_rad"]
        if not -.67<=goal[0]<=-.24:
            return dict(ok=False,status="align_chassis",recommended_dock_xyyaw_deg=selected["recommended_dock_xyyaw_deg"])
        high=goal+[0,0,.12]
        self.world.move(high,yaw)
        above=self._sense()[1];bar=above["carried_bar"]
        corrections=[]
        if not bar:
            # Change viewpoint relative to the fixed camera while maintaining the grasp.
            self.world.move(high+[.015,0,.025],yaw)
            above=self._sense()[1];bar=above["carried_bar"]
        if not bar:
            return self._withhold("transfer_occluded",corrections)
        p=np.array(bar["xyz_m"]);pinch=np.array(above["encoders"]["pinch_xyz_m"])
        target=goal+[0,0,.004]-(p-pinch)
        corrected_yaw=yaw+((yaw-bar["yaw_rad"]+math.pi/2)%math.pi-math.pi/2)
        self.world.move(target,corrected_yaw)
        for k in range(6):
            low=self._sense()[1];b=low["carried_bar"]
            if not b:
                if k>=3:
                    return self._withhold("release_view_occluded",corrections)
                target[2]+=.015
                self.world.move(target,corrected_yaw)
                corrections.append(dict(action="raise_to_observe",height_m=float(target[2])))
                continue
            end=np.array(b["xyz_m"]);delta=goal-end
            angle=(yaw-b["yaw_rad"]+math.pi/2)%math.pi-math.pi/2
            xy_error=np.linalg.norm(delta[:2])
            if xy_error<=.007 and abs(angle)<=math.radians(3) and (
                -.003<=end[2]-goal[2]<=.002 or k>=3 and abs(delta[2])<=.012):
                break
            if k==5 or xy_error>.045 or abs(angle)>math.radians(15):
                return self._withhold("release_alignment_uncertain",corrections)
            if xy_error>.007 or abs(angle)>math.radians(3):
                # Unload the two rail contacts before applying a measured lateral
                # correction, then reacquire the whole bar for the release decision.
                raised=target+[0,0,.018]
                self.world.move(raised,corrected_yaw)
                target[:2]+=delta[:2]*min(1.,.018/max(xy_error,1.e-9))
                corrected_yaw+=np.clip(angle,-.07,.07)
                corrections.append(dict(action="register_xy_yaw",error_mm=(1000*delta[:2]).tolist(),
                                        yaw_error_deg=math.degrees(angle)))
            target[2]+=np.clip(delta[2]+.0005,-.007,.006)
            self.world.move(target,corrected_yaw)
        else:
            return self._withhold("release_view_occluded",corrections)
        # Seat gently on both rails. A commanded preload of one millimetre
        # removes residual drop height; remeasure after settling and before opening.
        target[2]-=max(0.,end[2]-goal[2]+.0015)
        self.world.move(target,corrected_yaw)
        self.world.settle(.5)
        checked=self._sense()[1]["carried_bar"]
        if checked is None:
            return self._withhold("release_view_occluded",corrections)
        displacement=np.array(checked["xyz_m"])-goal
        angle=(yaw-checked["yaw_rad"]+math.pi/2)%math.pi-math.pi/2
        if np.linalg.norm(displacement[:2])>.007 or abs(displacement[2])>.012 or abs(angle)>math.radians(3):
            return self._withhold("release_alignment_uncertain",corrections)
        self.world.open();self.carry_verified=False
        self.world.move(CARRY,0.)
        after=self.inspect()
        near=[b for b in after["bars"] if np.linalg.norm(np.array(b["xyz_m"])-goal)<.018]
        if not near:
            return dict(ok=False,status="release_not_visible",encoders=after["encoders"])
        xy=float(np.linalg.norm(np.array(near[0]["xyz_m"])[:2]-goal[:2]))
        return dict(ok=xy<=.010,status="released",corrections=corrections,observed_xy_error_mm=round(1000*xy,2),
                    observed_final_xyz_m=near[0]["xyz_m"],encoders=after["encoders"])
