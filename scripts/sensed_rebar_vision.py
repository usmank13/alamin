"""Fit horizontal bars to visible RGB-D surfaces in the calibrated work area."""
import io
import numpy as np
from PIL import Image, ImageDraw

RADIUS = .00635


def _samples(frame):
    z = np.asarray(frame["depth_m"])
    k = np.asarray(frame["K"])
    camera = np.asarray(frame["T_world_camera"])
    v, u = np.indices(z.shape, dtype=np.float32)
    local = np.stack(((u-k[0,2])*z/k[0,0], (v-k[1,2])*z/k[1,1], z), axis=-1)
    world = local @ camera[:3,:3].T + camera[:3,3]
    xyz = world[1:-1,1:-1]
    # Surface normals crossing depth discontinuities are unusable at silhouettes.
    du = world[1:-1,2:] - world[1:-1,:-2]
    dv = world[2:,1:-1] - world[:-2,1:-1]
    normal = np.cross(du,dv)
    mag = np.linalg.norm(normal,axis=-1)
    normal /= np.maximum(mag[...,None],1e-12)
    normal *= np.where(np.sum((camera[:3,3]-xyz)*normal,axis=-1)>0,1.,-1.)[...,None]
    valid = ((xyz[...,0]>-.85)&(xyz[...,0]<-.12)&(abs(xyz[...,1]-.20)<.55)
             &(xyz[...,2]>.055)&(xyz[...,2]<.37)&(mag>1e-9)
             &(np.linalg.norm(du,axis=-1)<.017)&(np.linalg.norm(dv,axis=-1)<.017))
    # Smooth-cylinder contact radius, used to compensate for one-sided depth.
    return xyz[valid]-RADIUS*normal[valid], normal[valid], np.asarray(frame["rgb"])[1:-1,1:-1,:3][valid].astype(float)


def _fit(points, axis_index, length, other_fits=()):
    """Fit one visible horizontal cylinder; reject lines without axial coverage."""
    if len(points)<30:
        return None
    xy=points[:,:2]
    if other_fits:
        mask=np.ones(len(points),dtype=bool)
        for f in other_fits:
            center,axis=f["center"],f["axis"]
            normal=np.array([-axis[1],axis[0]])
            mask &= abs((xy-center[:2])@normal)>.045
        points=points[mask];xy=points[:,:2]
    if len(points)<30:return None
    rng=np.random.default_rng(341+axis_index)
    trial=points[rng.choice(len(points),min(2000,len(points)),replace=False)]
    first=trial[rng.integers(len(trial),size=600)]
    second=trial[rng.integers(len(trial),size=600)]
    delta=second-first
    span=np.linalg.norm(delta[:,:2],axis=1)
    good=(span>length*.20)&(abs(delta[:,axis_index])>.90*span)&(abs(delta[:,2])<.008)
    best=None
    for p,d,s in zip(first[good],delta[good],span[good]):
        axis=d[:2]/s
        lateral=np.array([-axis[1],axis[0]])
        dif=trial-p
        hit=(abs(dif[:,:2]@lateral)<.004)&(abs(dif[:,2])<.004)&(abs(dif[:,:2]@axis)<length+.015)
        if hit.sum()<16:continue
        loc=dif[hit,:2]@axis
        lo,hi=np.percentile(loc,[1,99])
        if hi-lo<length*.30 or hi-lo>length*1.13:continue
        score=np.unique(np.floor((loc-lo)/.012)).size*np.sqrt(hit.sum())
        if best is None or score>best[0]:best=(score,p,axis)
    if best is None:return None
    _,center,axis=best
    for tol in (.006,.004,.003):
        lateral=np.array([-axis[1],axis[0]])
        rel=points-center
        hit=(abs(rel[:,:2]@lateral)<tol)&(abs(rel[:,2])<tol)&(abs(rel[:,:2]@axis)<length+.01)
        inliers=points[hit]
        if len(inliers)<24:return None
        center=np.mean(inliers,axis=0)
        _,vectors=np.linalg.eigh(np.cov(inliers[:,:2].T))
        axis=vectors[:,-1]
    if axis[axis_index]<0:axis=-axis
    coords=(inliers[:,:2]-center[:2])@axis
    lo,hi=np.percentile(coords,[.05,99.95])
    center[:2]+=.5*(lo+hi)*axis
    center[2]=np.median(inliers[:,2])
    if not length*.32<hi-lo<length*1.11:return None
    return dict(center=center,axis=axis,span=float(hi-lo),n=len(inliers))


def _verify_ends(fit,frame,length):
    # An unobstructed ray just beyond a real end sees background. A ray
    # intercepted by a nearer object cannot establish where that end lies.
    center,axis=fit["center"],np.r_[fit["axis"],0.]
    t=np.asarray(frame["T_world_camera"])
    k=np.asarray(frame["K"])
    depth=np.asarray(frame["depth_m"])
    fit["observed_center"]=center.copy()
    ends=[]
    for sign in (-1,1):
        edge=center+sign*axis*fit["span"]/2
        offsets=np.arange(.003,.030,.001)
        rays=(edge+sign*offsets[:,None]*axis-t[:3,3])@t[:3,:3]
        uv=np.round(rays[:,:2]/rays[:,2:3]*[k[0,0],k[1,1]]+[k[0,2],k[1,2]]).astype(int)
        ok=(uv[:,0]>=0)&(uv[:,1]>=0)&(uv[:,0]<depth.shape[1])&(uv[:,1]<depth.shape[0])
        free=np.zeros(len(uv),dtype=bool)
        free[ok]=depth[uv[ok,1],uv[ok,0]]-rays[ok,2]>.018
        # Require a short contiguous run of free rays to reject speckle.
        runs=np.flatnonzero(np.convolve(free.astype(int),np.ones(8,dtype=int),"valid")==8)
        ends.append(edge if len(runs) else None)
    count=sum(e is not None for e in ends)
    if count==0:return False
    if count==2:
        extent=np.linalg.norm(ends[1]-ends[0])
        if abs(extent-length)>.025:return False
        fit["center"]=(ends[0]+ends[1])/2
        fit["center_basis"]="two depth-verified ends"
    else:
        edge,sign=(ends[0],1) if ends[0] is not None else (ends[1],-1)
        fit["center"]=edge+sign*axis*(length/2-.002)
        fit["center_basis"]="one depth-verified end and nominal stock length"
    fit["visible_ends"]=count
    return True


def _record(f, yaw):
    return {"xyz_m":f["center"].tolist(),"axis_xy":f["axis"].tolist(),
            "yaw_rad":float(yaw),"observed_length_m":f["span"],"inlier_pixels":f["n"],
            "visible_ends":f["visible_ends"],"center_basis":f["center_basis"],
            "observed_center_m":f["observed_center"].tolist()}


def observe_rebar(frame):
    """Identify the crossbar and two receiving rails. A missing fit is returned as null."""
    points,normals,rgb=_samples(frame)
    # Nominal bar directions are orthogonal. Color gates favor gray stock and
    # rust-colored supports; the actual lines, center and yaw come from depth.
    gray=(rgb.max(axis=1)-rgb.min(axis=1)<48)&(rgb.mean(axis=1)>34)
    warm=(rgb[:,0]>=rgb[:,2]+2)&(rgb[:,0]>=rgb[:,1])
    source=_fit(points[gray&(abs(normals[:,1])<.47)],1,.60)
    if source is not None and not _verify_ends(source,frame,.60):source=None
    support_points=points[warm&(abs(normals[:,0])<.42)]
    rails=[]
    for _ in range(2):
        rail=_fit(support_points,0,.34,rails)
        if rail is not None:rails.append(rail)
    rails=[r for r in rails if _verify_ends(r,frame,.34)]
    rails.sort(key=lambda f:f["center"][1])
    supports=[_record(r,np.arctan2(r["axis"][1],r["axis"][0])) for r in rails]
    target=None
    if len(rails)==2:
        a,b=rails
        spacing=np.linalg.norm(a["center"][:2]-b["center"][:2])
        if .32<spacing<.53 and abs(a["center"][2]-b["center"][2])<.012 and a["axis"]@b["axis"]>.97:
            center=(a["center"]+b["center"])/2
            center[2]+=2*RADIUS
            direction=a["axis"]+b["axis"];direction/=np.linalg.norm(direction)
            target={"xyz_m":center.tolist(),"yaw_rad":float(np.arctan2(direction[1],direction[0])),
                    "support_spacing_m":float(spacing)}
    bar=None if source is None else _record(source,np.arctan2(-source["axis"][0],source["axis"][1]))
    return {"bar":bar,"supports":supports,"target":target,"frame":"world +X forward, +Y left, +Z up",
            "yaw_convention":"radians about +Z; zero bar axis is +Y"}


def observation_jpeg(frame,estimate):
    """Return the live RGB view with fits reprojected through its calibration."""
    im=Image.fromarray(np.asarray(frame["rgb"],dtype=np.uint8)[...,:3]).copy()
    draw=ImageDraw.Draw(im)
    cam=np.asarray(frame["T_world_camera"])
    k=np.asarray(frame["K"])
    def project(xyz):
        p=(np.asarray(xyz)-cam[:3,3])@cam[:3,:3]
        return (float(k[0,0]*p[0]/p[2]+k[0,2]),float(k[1,1]*p[1]/p[2]+k[1,2]))
    for record,color in [(estimate["bar"],"#3cdef4"),*[(r,"#e8ab60") for r in estimate["supports"]]]:
        if record is None:continue
        c=np.array(record["observed_center_m"])
        half=np.r_[record["axis_xy"],0]*record["observed_length_m"]/2
        draw.line([project(c-half),project(c+half)],fill=color,width=2)
    for key,color in (("bar","#3cdef4"),("target","#ffff64")):
        if estimate[key] is None:continue
        x,y=project(estimate[key]["xyz_m"])
        draw.ellipse((x-5,y-5,x+5,y+5),outline=color,width=2)
        draw.text((x+7,y-12),key,fill=color,stroke_width=1,stroke_fill="black")
    result=io.BytesIO();im.save(result,format="JPEG",quality=85)
    return result.getvalue()
