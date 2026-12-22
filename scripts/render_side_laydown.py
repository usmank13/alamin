"""Render a post-run overview, wrist-area camera and measured floor trace."""
import argparse
import math
import os
from pathlib import Path
import subprocess

os.environ.setdefault("MUJOCO_GL","egl")
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def render(trace, output, factory, label, speed):
    with np.load(trace) as data:
        q, times = data["qpos"], data["time_s"]
        model = factory(int(data["seed"].item()))
    samples=np.unique(np.r_[np.searchsorted(times,np.arange(times[0],times[-1],speed/24)),len(times)-1])
    d=mj.MjData(model)
    base=model.body("chassis").id
    points, directions=[], []
    for i in samples:
        d.qpos[:]=q[i]
        mj.mj_kinematics(model,d)
        points.append(d.xpos[base,:2].copy())
        directions.append(d.xmat[base].reshape(3,3)[:2,0].copy())
    points=np.array(points)
    d.qpos[:]=q[0]
    mj.mj_kinematics(model,d)
    landmarks={}
    for label_text,geom_names in (("Timbers",["timber_0","timber_1"]),
                                  ("Rails",["strip_rail_0","strip_rail_1"])):
        landmarks[label_text]=np.mean([d.geom(name).xpos[:2] for name in geom_names],axis=0)
    extent=np.vstack([points,*landmarks.values()])
    low, high=extent.min(axis=0)-.85,extent.max(axis=0)+.85
    center=(low+high)/2
    cam=mj.MjvCamera()
    cam.lookat[:]=[*center,.25]
    cam.azimuth,cam.elevation=88,-57
    cam.distance=max(3.8,1.54*(high[1]-low[1]),.95*(high[0]-low[0]))
    model.vis.global_.offwidth=960
    model.vis.global_.offheight=480
    options=mj.MjvOption()
    options.geomgroup[3:]=0
    scale=min(390/(high[0]-low[0]),220/(high[1]-low[1]))
    def pixel(point):
        return tuple((np.array([730,642])+(point-center)*scale*[1,-1]).astype(int))
    path=[]
    font_path="/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    title=ImageFont.truetype(font_path,24)
    body=ImageFont.truetype(font_path,19)
    args=["ffmpeg","-y","-loglevel","error","-f","rawvideo","-pix_fmt","rgb24","-s","960x826","-r","24",
          "-i","-","-c:v","libx264","-crf","20","-pix_fmt","yuv420p","-movflags","+faststart",str(output)]
    with mj.Renderer(model,400,960) as wide, mj.Renderer(model,480,640) as sensor, subprocess.Popen(args,stdin=subprocess.PIPE) as video:
        for n,i in enumerate(samples):
            d.qpos[:]=q[i]
            mj.mj_forward(model,d)
            canvas=Image.new("RGB",(960,826),"#15212a")
            draw=ImageDraw.Draw(canvas)
            draw.text((16,7),label,font=title)
            wide.update_scene(d,camera=cam,scene_option=options)
            canvas.paste(Image.fromarray(wide.render()),(0,43))
            sensor.update_scene(d,camera="rack_camera",scene_option=options)
            canvas.paste(Image.fromarray(sensor.render()).resize((496,372)),(0,451))
            draw.text((8,458),"Onboard RGB",font=body,stroke_width=2,stroke_fill="black")
            draw.text((518,463),"Chassis path and heading",font=title)
            for name,point in landmarks.items():
                lx,ly=pixel(point)
                draw.rectangle((lx-4,ly-4,lx+4,ly+4),fill="#e1a98c")
                draw.text((lx+7,ly-17),name,font=body,fill="#e1a98c")
            path.append(pixel(points[n]))
            if n:
                draw.line(path,fill="#78c5cf",width=3)
            x,y=path[-1]
            ux,uy=directions[n]*[1,-1]
            draw.ellipse((x-5,y-5,x+5,y+5),fill="#fcd675")
            draw.line([(x,y),(x+19*ux,y+19*uy)],fill="#fcd675",width=4)
            heading=math.degrees(math.atan2(-uy,ux))
            draw.text((518,750),f"Heading  {heading:+.0f}°     Time  {times[i]:.0f} s",font=body)
            draw.text((518,784),f"Physics replay   /   {speed:g}×",font=body)
            video.stdin.write(canvas.tobytes())
        video.stdin.close()
        if video.wait():
            raise RuntimeError("Video encoding failed")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--label",default="Gen 3  /  Side laydown")
    p.add_argument("--speed",type=float,default=5.)
    args=p.parse_args()
    from side_laydown import make_side_scene
    render(args.trace,args.output,make_side_scene,args.label,args.speed)
