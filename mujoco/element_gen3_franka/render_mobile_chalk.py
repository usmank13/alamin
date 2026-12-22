"""Render recorded contact marks and Gen 3 motion in the same world frame."""
import argparse
import os
os.environ.setdefault("MUJOCO_GL", "egl")
from pathlib import Path
import subprocess

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from mobile_chalk import make_model
from mobile_drive import StraightDrive

ROOT = Path(__file__).resolve().parent
WIDTH, HEIGHT, VIEW_H, FPS = 960, 704, 480, 25
YELLOW = np.array([1., .80, .18, 1.], np.float32)
IDENTITY = np.eye(3).ravel()


def font(size, bold=False):
    file = '/usr/share/fonts/truetype/ubuntu/Ubuntu-' + ('B' if bold else 'R') + '.ttf'
    return ImageFont.truetype(file, size)


def contact_segments(contacts):
    """Thin nearby samples within each continuous pass, preserving both ends."""
    segments = []
    for tip, stroke in np.unique(contacts[:, 1:3], axis=0):
        points = contacts[(contacts[:, 1] == tip) & (contacts[:, 2] == stroke)]
        points = points[np.argsort(points[:, 0], kind='stable')]
        head = prev = points[0]
        for index, p in enumerate(points[1:],1):
            if p[0]-prev[0]>.006 or np.linalg.norm(p[4:6]-prev[4:6]) > .030:
                if not np.array_equal(head,prev):
                    segments.append((prev[0],head[4:7],prev[4:7]))
                head=p
            elif np.linalg.norm(p[4:6]-head[4:6]) >= .008 or index == len(points)-1:
                segments.append((p[0],head[4:7],p[4:7]))
                head=p
            prev=p
    return sorted(segments,key=lambda row:row[0])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corner',action='store_true',help='Render the recorded L-shaped partition')
    parser.add_argument('--xarm6',action='store_true',help='Render the xArm6 model and its measured trajectory')
    args=parser.parse_args()
    corner=args.corner
    name=('xarm6_chalk' if args.xarm6 else 'mobile_chalk')+('_L' if corner else '')
    trace=np.load(ROOT/(name+'_contacts.npz'))
    contacts=trace['contacts']
    times=trace['replay_time']
    q=trace['replay_qpos']
    base_x=trace['replay_base_x']
    assert len(times)==len(q)==len(base_x)
    if args.xarm6:
        from xarm6_chalk import MARKER_OFFSET
        model=make_model("xarm6",MARKER_OFFSET)
    else:
        model=make_model()
    if isinstance(model,tuple):
        model=model[0]
    model.vis.global_.offwidth=max(WIDTH,model.vis.global_.offwidth)
    model.vis.global_.offheight=max(VIEW_H,model.vis.global_.offheight)
    ground=model.geom('ground')
    ground.size[:2]=30
    ground.rgba[:3]=[.22,.25,.25]
    model.vis.headlight.ambient[:]=[.34,.34,.34]
    model.vis.headlight.diffuse[:]=[.48,.48,.48]
    d=mj.MjData(model)
    drive=StraightDrive(model,d)
    rods=contact_segments(contacts)
    straight=contacts[contacts[:,2]<4]
    first=straight[np.isin(straight[:,2],[0,2])]
    second=straight[np.isin(straight[:,2],[1,3])]
    turn_at=straight[:,0].max()
    turn_end=contacts[contacts[:,2]>=4,0].min() if corner else np.inf
    leave, restart=first[:,0].max(),second[:,0].min()
    xmin=contacts[:,4].min()
    xmax=contacts[:,4].max()
    gap0,gap1=first[:,4].max(),second[:,4].min()
    physical_width=1000*(np.max([np.median(straight[straight[:,1]==k,5]) for k in (0,1)])-
                         np.min([np.median(straight[straight[:,1]==k,5]) for k in (0,1)]))
    # Camera changes at the first jamb and after the second marker has restarted.
    # Keep the close camera on the trailing pair so the slab remains visible.
    cameras=mj.MjvCamera()
    opts=mj.MjvOption()
    opts.geomgroup[3:]=0
    face=font(27,True);small=font(17);sub=font(20);mini=font(15)
    # A true-scale 4 m plan. No target stroke is drawn.
    canvas_h=820 if corner else HEIGHT
    if corner:
        ymin,ymax=contacts[:,5].min(),contacts[:,5].max()
        pixels=min(620/4.2,148/(ymax-ymin+.12))
        xpx=lambda x:round(142+(x+.05)*pixels)
        ypx=lambda y:round(580+(ymax+.04-y)*pixels)
    else:
        xpx=lambda x:round(52+856*(x-xmin)/(xmax-xmin))
        ypx=lambda y:round(591-214*y)
    plan=Image.new('RGB',(WIDTH,canvas_h),'#142127')
    dr=ImageDraw.Draw(plan)
    dr.text((46,536),'Measured chalk on slab',font=sub,fill='#eff4ee')
    if corner:
        dr.text((670,577),'Wall spacing',font=small,fill='#b9c6c4')
        dr.text((670,598),f'{physical_width:.0f} mm',font=face,fill='#ffe37c')
        dr.text((670,659),'Doorway target',font=small,fill='#b9c6c4')
        dr.text((670,680),'914 mm',font=face,fill='#eff4ee')
    else:
        dr.text((914,538),f'{physical_width:.0f} mm between wall lines',font=small,fill='#becac9',anchor='ra')
    low=ypx(contacts[:,5].min())+15
    high=ypx(contacts[:,5].max())-9
    for metre in range(5):
        x=xpx(metre)
        dr.line((x,high,x,low),fill='#39494b')
        dr.text((x,low+6),f'{metre} m',font=mini,fill='#b9c6c4',anchor='ma')
    dr.line((xpx(0),low,xpx(4),low),fill='#506061')
    dr.line((48,canvas_h-49,912,canvas_h-49),fill='#35454a')
    dr.text((46,canvas_h-36),('Aigen Element Gen 3   /   Inboard dual xArm6' if args.xarm6 else 'Aigen Element Gen 3   /   Inboard dual FR3'),font=small,fill='#c9d2d0')
    dr.text((914,canvas_h-36),'MuJoCo simulation   /   2× playback',font=small,fill='#c9d2d0',anchor='ra')
    dr.text((44,14),'Marking an L-shaped partition' if corner else f'Marking a {xmax-xmin:.2f} m partition',font=face,fill='white')
    # Load replay arrays once; reading an NPZ field decompresses it on every access.
    mocap_p=trace['replay_mocap_pos'] if 'replay_mocap_pos' in trace else None
    mocap_q=trace['replay_mocap_quat'] if mocap_p is not None else None
    # A replay frame per 80 ms keeps a long uninterrupted pass watchable.
    idx=np.searchsorted(times,np.arange(times[0],times[-1],2/FPS)).clip(0,len(times)-1)
    frames=np.r_[idx,np.full(3*FPS,len(times)-1)]
    encoder=subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo',
        '-pix_fmt','rgb24','-s',f'{WIDTH}x{canvas_h}','-r',str(FPS),'-i','-','-c:v','libx264',
        '-profile:v','main','-level','3.1','-preset','fast','-crf','18','-pix_fmt','yuv420p',
        '-movflags','+faststart',str(ROOT/(name+'.mp4'))],stdin=subprocess.PIPE)
    with mj.Renderer(model,height=VIEW_H,width=WIDTH,max_geom=10000) as renderer:
        n=0
        for f,i in enumerate(frames):
            t=times[i]
            while n<len(rods) and rods[n][0]<=t:
                _,a,b=rods[n]
                dr.line((xpx(a[0]),ypx(a[1]),xpx(b[0]),ypx(b[1])), fill='#ffe37c',width=3)
                n+=1
            d.qpos[:]=q[i]
            drive.set_distance(base_x[i])
            if mocap_p is not None:
                d.mocap_pos[:]=mocap_p[i]
                d.mocap_quat[:]=mocap_q[i]
            mj.mj_forward(model,d)
            chassis=d.body('chassis')
            cx,cy=chassis.xpos[:2]
            r=chassis.xmat.reshape(3,3)
            heading=np.rad2deg(np.arctan2(r[1,0],r[0,0]))
            # Behind the pen tips, the finished stroke stays in view.
            rear=np.array([cx,cy])-r[:2,0]*.40
            close=(first[:,0].min()+1.2<t<leave+1.2 or restart-.6<t<restart+4
                   or corner and turn_end<t<turn_end+4)
            finish=f>=len(idx)
            if finish:
                bottom,top=contacts[:,5].min(),contacts[:,5].max()
                cameras.lookat[:]=[2.22,(bottom+top)/2+(.35 if corner else 0),.24]
                cameras.azimuth=90;cameras.elevation=-64;cameras.distance=6.3 if corner else 5.65
                title='Completed wall and doorway'
            elif close:
                cameras.lookat[:]=[*rear,.15];cameras.azimuth=heading-20
                cameras.elevation=-18;cameras.distance=1.5
                title='Marking the wall edges' if t<leave else ('Lifting at the doorway' if t<restart else 'Marking the return' if corner and t>turn_at else 'Resuming both lines')
            else:
                cameras.lookat[:]=[cx-.15,cy,.37];cameras.azimuth=-41 if not corner or t<turn_end else heading-41
                cameras.elevation=-24;cameras.distance=3
                title=('Positioning the markers' if t<first[:,0].min() else f'Crossing the {1000*(gap1-gap0):.0f} mm opening'
                       if leave<=t<=restart else 'Turning to the return wall' if corner and turn_at<t<turn_end
                       else 'Marking the return' if corner and t>=turn_end else 'Marking the wall edges')
            renderer.update_scene(d,camera=cameras,scene_option=opts)
            renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW]=0
            # Subtle one-metre fixed grid crosses give the moving-camera replay
            # a world reference. Yellow geometry is exclusively recorded contact.
            for x in range(-2,8):
                for y in range(-3,5):
                    if y==0:continue
                    for dims in ((.030,.003,.0005),(.003,.030,.0005)):
                        g=renderer.scene.geoms[renderer.scene.ngeom]
                        mj.mjv_initGeom(g,mj.mjtGeom.mjGEOM_BOX,np.array(dims),np.array([x,y,.0007]),IDENTITY,np.array([.28,.31,.30,1],np.float32))
                        renderer.scene.ngeom+=1
            for _,a,b in rods[:n]:
                if np.linalg.norm(a[:2]-b[:2])<1e-7:continue
                geom=renderer.scene.geoms[renderer.scene.ngeom]
                mj.mjv_initGeom(geom,mj.mjtGeom.mjGEOM_CAPSULE,np.ones(3),np.zeros(3),IDENTITY,YELLOW)
                geom.emission=.40
                # Widen the overview glyph for subpixel strokes; its center always
                # follows the same measured contact points as the slab plan.
                radius=.007 if finish else .0035 if close else .0045
                mj.mjv_connector(geom,mj.mjtGeom.mjGEOM_CAPSULE,radius,
                                 [a[0],a[1],.001],[b[0],b[1],.001])
                renderer.scene.ngeom+=1
            output=plan.copy()
            output.paste(Image.fromarray(renderer.render()),(0,52))
            ink=ImageDraw.Draw(output)
            ink.text((914,18),title,font=sub,fill='#ecf2e9',anchor='ra')
            if t>=restart:
                x0,x1=xpx(gap0),xpx(gap1)
                dim_y=ypx(min(np.median(straight[straight[:,1]==k,5]) for k in (0,1)))+6
                ink.line((x0,dim_y,x1,dim_y),fill='#c6d4d4')
                for x in (x0,x1):ink.line((x,dim_y-3,x,dim_y+3),fill='#c6d4d4')
                if corner:
                    ink.text((670,717),f'{1000*(gap1-gap0):.1f} mm measured',font=small,fill='#c9d2d0')
                else:
                    ink.text(((x0+x1)/2,dim_y+4),f'{1000*(gap1-gap0):.0f} mm clear',font=mini,
                             fill='#fff',anchor='ma',stroke_width=2,stroke_fill='#142127')
            encoder.stdin.write(output.tobytes())
    encoder.stdin.close()
    if encoder.wait():raise RuntimeError('ffmpeg failed')
    print(f'{len(frames)} frames at {FPS} fps, {len(rods)} measured segments from {len(contacts)} contacts')


if __name__=='__main__':
    main()
