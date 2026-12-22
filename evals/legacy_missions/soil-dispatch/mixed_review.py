"""Pair synchronized exterior and bed images for the two material-transfer events."""
import json
from pathlib import Path
import subprocess

events=json.loads(Path("replay-events.json").read_text())
phases=[]
for index,entry in enumerate(events):
    event=entry["source"]
    if event["op"]=="request_load" or (event["op"]=="set_hoist" and event["args"]["action"]=="raise"):
        start=events[index-1]["replay_end_s"] if index else 0
        end=entry["replay_end_s"]
        if end-start>1:
            phases.append((start-.4,end+.4))
if not phases:
    raise ValueError("The agent trace contains no material-transfer phase")
selection="+".join(f"between(t,{max(0,a):.2f},{b:.2f})" for a,b in phases)
layout=("[0:v][1:v]hstack,select='"+selection+"',setpts=N/(5*TB),"
        "drawtext=text='Exterior':x=12:y=12:fontsize=20:fontcolor=white:box=1:boxcolor=black@0.55,"
        "drawtext=text='Bed camera':x=652:y=12:fontsize=20:fontcolor=white:box=1:boxcolor=black@0.55")
subprocess.run(["ffmpeg","-y","-loglevel","error","-i","sensors/exterior/rgb.mp4","-i","sensors/bed/rgb.mp4",
                "-filter_complex",layout,"-c:v","libx264","-pix_fmt","yuv420p","-crf","18","-threads","3","-movflags","+faststart","load-and-tip.mp4"],check=True)
