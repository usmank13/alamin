"""Render the recorded tractor dynamics with a chase view and close-up of one blade."""

import argparse
import json
import math
from pathlib import Path
import subprocess
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--arm", type=int, default=0, help="zero-based trace column")
    parser.add_argument("--speed", type=float, default=1.5, help="playback multiplier")
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--end", type=float, default=float("inf"))
    args = parser.parse_args()
    if not math.isfinite(args.speed) or args.speed <= 0 or args.end <= args.start:
        parser.error("Choose a positive playback speed and increasing time window")
    trace = np.load(args.run / "trace.npz", allow_pickle=False)
    model = mj.MjSpec.from_zip(str(args.run / "scene.mjz")).compile()
    model.vis.global_.offwidth = max(800, model.vis.global_.offwidth)
    model.vis.global_.offheight = max(448, model.vis.global_.offheight)
    data = mj.MjData(model)
    times = trace["t"]
    qpos = trace["qpos"]
    tips = trace["tip_xyz"]
    events = [
        json.loads(line)
        for line in (args.run / "contacts.jsonl").read_text().splitlines()
        if line.strip()
    ]
    first_contact = {}
    for event in events:
        first_contact.setdefault((event["category"], event["plant"]), event["t"])
    root = model.body("element/chassis").id
    name = str(trace["arm_names"][args.arm])
    profile = json.loads((args.run / "robot_profile.json").read_text())
    camera_name = next(a["camera"] for a in profile["arms"] if a["id"] == name)
    camera_id = model.camera("element/" + camera_name).id
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 18)
    opt = mj.MjvOption()
    opt.geomgroup[3:] = 0
    fps = 15
    encoder = subprocess.Popen(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgb24",
            "-video_size",
            "800x736",
            "-framerate",
            str(fps),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-threads",
            "2",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(args.output),
        ],
        stdin=subprocess.PIPE,
    )
    try:
        with mj.Renderer(model, 448, 800) as wide, mj.Renderer(
            model, 224, 400
        ) as close:
            start, end = max(args.start, times[0]), min(args.end, times[-1])
            if start > end:
                raise ValueError("Time window is outside this recording")
            for index, t in enumerate(np.arange(start, end + 1e-6, args.speed / fps)):
                i = min(np.searchsorted(times, t), len(times) - 1)
                data.qpos[:] = qpos[i]
                mj.mj_forward(model, data)
                rot = data.xmat[root].reshape(3, 3)
                az = math.degrees(math.atan2(rot[1, 0], rot[0, 0]))
                cam = mj.MjvCamera()
                cam.lookat[:] = data.xpos[root] - 1.6 * rot[:, 0] + [0, 0, 0.2]
                cam.distance, cam.azimuth, cam.elevation = 12, az + 32, -24
                wide.update_scene(data, camera=cam, scene_option=opt)
                frame = Image.new("RGB", (800, 736), (21, 32, 26))
                frame.paste(Image.fromarray(wide.render()), (0, 32))
                tip = tips[i, args.arm]
                cam.lookat[:] = tip + [0, 0, 0.22]
                cam.distance, cam.azimuth, cam.elevation = 1.7, az + 28, -16
                close.update_scene(data, camera=cam, scene_option=opt)
                frame.paste(Image.fromarray(close.render()), (0, 512))
                close.update_scene(data, camera=camera_id, scene_option=opt)
                frame.paste(Image.fromarray(close.render()), (400, 512))
                draw = ImageDraw.Draw(frame)
                draw.text(
                    (12, 4),
                    "Boom tractor   /   Inicio soybean field",
                    font=font,
                    fill="white",
                )
                draw.text(
                    (788, 4),
                    f"{t:.1f} s   |   {args.speed:g}× replay",
                    font=font,
                    fill="white",
                    anchor="ra",
                )
                draw.text(
                    (12, 483), f"{name}   /   blade detail", font=font, fill="white"
                )
                draw.text((412, 483), "Payload camera", font=font, fill="white")
                counts = {
                    c: sum(k[0] == c and when <= t for k, when in first_contact.items())
                    for c in ("weed", "crop")
                }
                label = f'Blade contacts   {counts["weed"]} weeds  /  {counts["crop"]} soybeans'
                draw.text(
                    (12, 451),
                    label,
                    font=font,
                    fill="white",
                    stroke_width=2,
                    stroke_fill=(20, 29, 24),
                )
                recent = [
                    e for e in events if e["arm"] == name and t - 0.55 <= e["t"] <= t
                ]
                if recent:
                    event = recent[-1]
                    label = f'{event["category"].capitalize()} root contact'
                    draw.text(
                        (12, 704),
                        label,
                        font=font,
                        fill="white",
                        stroke_width=2,
                        stroke_fill=(15, 49, 25),
                    )
                if index == 0:
                    frame.save(args.output.with_suffix(".jpg"), quality=92)
                encoder.stdin.write(frame.tobytes())
    finally:
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("ffmpeg failed")


if __name__ == "__main__":
    main()
