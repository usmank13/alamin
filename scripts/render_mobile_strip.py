"""Replay a private, post-mission physics trace with a fixed wide view and the onboard camera."""
import argparse
import os
from pathlib import Path
import subprocess

os.environ.setdefault("MUJOCO_GL","egl")
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from mobile_sensed_rebar_physics import make_mobile_scene


def main(trace, output, speed, scene_factory=make_mobile_scene, title_text="Gen 3  /  Reinforcement strip"):
    with np.load(trace) as data:
        t, q = data["time_s"], data["qpos"]
        model = scene_factory(int(data["seed"].item()))
    if len(t) != len(q) or np.any(np.diff(t) < 0):
        raise ValueError("Inconsistent physics samples")
    d = mj.MjData(model)
    base_id = model.body("chassis").id
    def pose(k):
        d.qpos[:] = q[k]
        mj.mj_kinematics(model,d)
        return d.xpos[base_id].copy()
    start, end = pose(0), pose(-1)
    wide = mj.MjvCamera()
    wide.lookat[:] = .5*(start+end) + [-.13, 0., .38]
    wide.distance = max(3.2, .74*(abs(end[0]-start[0])+1.6))
    wide.azimuth, wide.elevation = -80, -28
    model.vis.global_.offwidth = 960
    model.vis.global_.offheight = 480
    opt = mj.MjvOption()
    opt.geomgroup[3:] = 0
    samples = np.minimum(np.searchsorted(t,np.arange(t[0],t[-1],speed/24)),len(t)-1)
    samples = np.r_[samples,len(t)-1]
    font_path="/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    title,small = (ImageFont.truetype(font_path,size) for size in (25,19))
    args=["ffmpeg","-y","-loglevel","error","-f","rawvideo","-pix_fmt","rgb24","-s","960x826",
          "-r","24","-i","-","-c:v","libx264","-crf","20","-pix_fmt","yuv420p","-movflags","+faststart",str(output)]
    with mj.Renderer(model,400,960) as renderer, mj.Renderer(model,480,640) as camera, subprocess.Popen(args,stdin=subprocess.PIPE) as encoder:
        for k in samples:
            d.qpos[:] = q[k]
            mj.mj_forward(model,d)
            canvas=Image.new("RGB",(960,826),"#15212a")
            draw=ImageDraw.Draw(canvas)
            draw.text((18,8),title_text,font=title,fill="white")
            renderer.update_scene(d,camera=wide,scene_option=opt)
            view=Image.fromarray(renderer.render())
            canvas.paste(view,(0,46))
            camera.update_scene(d,camera="rack_camera",scene_option=opt)
            frame=Image.fromarray(camera.render()).resize((496,372),Image.Resampling.LANCZOS)
            canvas.paste(frame,(0,452))
            draw.text((520,477),"Under-chassis RGB camera",font=title,fill="white")
            draw.text((520,561),f"Forward travel   {d.xpos[base_id,0]-start[0]:.2f} m",font=title,fill="#e5d9a4")
            draw.text((520,614),f"Simulation time   {float(t[k]):.1f} s",font=small,fill="#d1dbe0")
            draw.text((520,650),f"Playback   {speed:g}×",font=small,fill="#d1dbe0")
            encoder.stdin.write(canvas.tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("Video encoding failed")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--speed",type=float,default=2.)
    a=p.parse_args()
    main(a.trace,a.output,a.speed)
