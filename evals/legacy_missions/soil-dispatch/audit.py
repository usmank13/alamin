"""Score vehicle footprints against the same Inicio fixture circles and trench raster as the harness."""
from pathlib import Path
import json
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation as R
model=mj.MjModel.from_xml_path("scene/dispatch.xml")
q=model.joint("chassis_motion").qposadr[0]
p=np.load("playback.npz")
state=p['qpos'][:,q:q+7]
xy=state[:,:2]
yaw=R.from_quat(state[:,[4,5,6,3]]).as_euler('ZYX')[:,0]
forward=np.column_stack((np.cos(yaw),np.sin(yaw)))
left=np.column_stack((-np.sin(yaw),np.cos(yaw)))
f=json.loads(Path("scene/field.json").read_text())
cls=np.load("scene/terrain.npz")['cls']
trench=np.zeros(len(state),dtype=bool)
for x in np.linspace(-4.7,4.9,12):
    for y in (-1.8,0,1.8):
        pts=xy+x*forward+y*left
        ij=np.rint((pts+[40,28])/.2).astype(int)
        trench|=cls[ij[:,1].clip(0,cls.shape[0]-1),ij[:,0].clip(0,cls.shape[1]-1)]==7
fixtures=[]
for i,(kind,x,y,r) in enumerate(f['fixtures']):
    rel=[x,y]-xy
    dx=np.maximum(np.abs((rel*forward).sum(1)-.1)-4.8,0)
    dy=np.maximum(np.abs((rel*left).sum(1))-1.8,0)
    if np.any(np.hypot(dx,dy)<r):fixtures.append([i,kind])
delta=np.diff(xy,axis=0)
moved=np.linalg.norm(delta,axis=1)
angles=p['qpos'][:,model.joint('hoist').qposadr[0]]
audit=dict(samples=len(xy),trench_footprint_samples=int(trench.sum()),fixture_overlaps=fixtures,travel_m=float(moved.sum()),reverse_m=float(np.maximum(-(delta*forward[:-1]).sum(1),0).sum()),travel_with_raised_bed=bool(np.any((moved>.02)&(np.abs(angles[:-1])>.12))))
Path('route-audit.json').write_text(json.dumps(audit,indent=2))
print(audit)
