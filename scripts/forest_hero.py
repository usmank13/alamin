"""Render the measured forestry mission with the Element replay HUD and synchronized sensor panels."""

import argparse
import bisect
import json
import math
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import replay_video as ui
from forest_film_panel import CHECK_VIEWS, TILES, camera_panel, grid_card, read_tiles

FPS = 24
SPEED = 3
ACCENT = (112, 221, 186)


def readlines(path):
    return [json.loads(row) for row in path.read_text().splitlines()]


def decisions(run):
    """Calls block until motion ends. Publish commands at dispatch and outcomes at return."""
    brief = (run / "mission.txt").read_text().split(" Inspect", 1)[0].strip()
    steps = [(0.0, "operator", brief, None)]
    grid = {}
    now = 0.0
    for call in readlines(run / "agent-calls.jsonl"):
        name, args = call["tool"], call["arguments"]
        obs = call["observations"][0]
        end = obs.get("time_s", now)
        if "grid" in obs:
            grid = obs["grid"]
        if name == "run_skill":
            label = args["maneuver"] + " • " + obs["result"]
            if args["maneuver"] == "pivot" and grid.get("pivot_right_blocked"):
                label = "pivot right blocked"
            steps.append(
                (
                    now,
                    "warn" if obs["result"] == "escalate" else "event",
                    "forest-camera-check  /  " + label,
                    CHECK_VIEWS[args["maneuver"]],
                )
            )
        elif name in ("inspect_forest", "view_camera"):
            key = args.get("camera", "surround")
            steps.append(
                (
                    now,
                    "tool",
                    name + "\t" + key,
                    tuple(TILES) if key == "surround" else (key,),
                )
            )
        elif name in ("transit", "treat_strip"):
            params = "   ".join(f"{k}={v:g}" for k, v in args.items())
            steps.append((now, "tool", name + "\t" + params, None))
            reason = obs["reason"]
            steps.append((end, "warn" if "stop" in reason else "event", reason, None))
        now = end
    return steps


def main(run, out, hero_frames=None, write_indices=None):
    motion = readlines(run / "motion.jsonl")
    traj = np.load(run / "trajectory.npz")
    times = traj["t"]
    score = json.loads((run / "score.json").read_text())
    end = score["sim_seconds"]
    cuts = [
        e
        for e in json.loads((run / "treatment_events.json").read_text())
        if e["type"] == "cut"
    ]
    cut_times = [e["t"] for e in cuts]
    steps = decisions(run)
    report = (run / "reply.txt").read_text().split("\n\n")[0].strip()
    if report:
        steps.append((end, "to_operator", report, None))
    fontroot = Path("/usr/share/fonts/truetype/liberation")

    class Fonts:
        def format(self, style):
            weight = {"Medium": "Bold", "Italic": "Italic", "Regular": "Regular"}[style]
            return str(fontroot / f"LiberationSans-{weight}.ttf")

    if not Path(ui.FONTS.format("Medium")).exists():
        ui.FONTS = Fonts()
    hud = ui.Hud([(t, k, s) for t, k, s, _ in steps], [(0, end, "NAV_MODEL")], end)
    hud.mono = ImageFont.truetype(ui.MONO, 17)
    hud.small = ImageFont.truetype(ui.FONTS.format("Regular"), 16)
    chrome = hud.static()
    title = ImageFont.truetype(ui.FONTS.format("Medium"), 40)
    subtitle = ImageFont.truetype(ui.FONTS.format("Regular"), 23)
    frames = []
    prev = 0.0
    for i, (t, kind, label, photo) in enumerate(steps):
        frames.extend(
            (min(t, prev + j * SPEED / FPS), i, SPEED)
            for j in range(math.ceil((t - prev) * FPS / SPEED))
        )
        hold = (
            3.0
            if kind == "operator"
            else 1.45 if (photo and kind == "tool") or kind == "warn" else 0.7
        )
        frames.extend([(t, i + 1, 0)] * round(FPS * hold))
        prev = t
    frames.extend(
        (min(end, prev + j * SPEED / FPS), len(steps), SPEED)
        for j in range(math.ceil((end - prev) * FPS / SPEED))
    )
    frames.extend([(end, len(steps), 0)] * int(FPS * 5))
    if write_indices:
        indices = sorted(
            {
                max(0, min(len(times) - 1, bisect.bisect_right(times, t) - 1))
                for t, _, _ in frames
            }
        )
        write_indices.write_text(json.dumps(indices))
        return
    root = hero_frames.parent
    grid_rows = json.loads((root / "grid/index.json").read_text())
    grid_times = [r["t"] for r in grid_rows]
    encoder = subprocess.Popen(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "1920x1080",
            "-r",
            str(FPS),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "17",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out),
        ],
        stdin=subprocess.PIPE,
    )
    last_t = last_n = None
    for i, (t, n, speed) in enumerate(frames):
        if t != last_t:
            idx = min(len(times) - 1, max(0, bisect.bisect_right(times, t) - 1))
            row = motion[idx]
            count = bisect.bisect_right(cut_times, t)
            base = Image.new("RGB", (ui.W, ui.H), ui.BG)
            with Image.open(hero_frames / f"{idx:06d}.jpg") as exterior:
                base.paste(exterior, (0, 0))
            base.paste(chrome, (0, 0), chrome)
            tiles = read_tiles(root, idx)
            grid_idx = max(0, bisect.bisect_right(grid_times, t) - 1)
            card = grid_card(root, grid_idx, grid_rows[grid_idx])
            base.paste(card, (1090, 826), card)
            last_t = t
        frame = base.copy()
        draw = ImageDraw.Draw(frame)
        draw.rounded_rectangle((24, 24, 620, 105), 14, fill=ui.BG)
        draw.text(
            (42, 33), "RHIZOME   /   FIELD OPERATIONS", font=hud.caps, fill=ACCENT
        )
        draw.text((40, 50), "Forest understory treatment", font=title, fill=ui.TEXT)
        if n != last_n:
            feed = hud.feed(n)
            last_n = n
        active = (steps[n - 1][3] or ()) if n and not speed else ()
        frame.paste(camera_panel(tiles, active), (1361, 0))
        frame.paste(feed, (ui.HERO_W, ui.TRACE_Y))
        final = t >= end
        heading = "MISSION SCORE" if final else row["phase"].upper()
        info = (
            f"{score['area_fraction']:.1%} area treated     {len(score['protected_contacts'])} protected contacts"
            if final
            else f"Drum  {abs(row['rpm_rad_s'])*60/(2*math.pi):.0f} rpm"
        )
        draw.rounded_rectangle((24, ui.H - 158, 690, ui.H - 64), 13, fill=ui.BG)
        draw.text((42, ui.H - 147), heading, font=hud.caps, fill=ACCENT)
        draw.text(
            (42, ui.H - 123),
            f"{count} / {score['fuel_total']} fuel targets cut",
            font=subtitle,
            fill=ui.TEXT,
        )
        draw.text((42, ui.H - 94), info, font=hud.medium, fill=ui.MUTED)
        hud.timeline(draw, t, speed)
        if not speed:
            draw.rounded_rectangle(
                (ui.HERO_W - 92, 32, ui.HERO_W - 32, 60), 14, fill=ui.SURFACE
            )
            draw.text(
                (ui.HERO_W - 62, 46),
                "HOLD",
                font=hud.caps,
                fill=ACCENT,
                anchor="mm",
            )
        encoder.stdin.write(frame.tobytes())
        if i % 240 == 0:
            print(f"{i}/{len(frames)}", flush=True)
    encoder.stdin.close()
    if encoder.wait():
        raise RuntimeError("ffmpeg failed")
    print(f"{len(frames)/FPS:.2f} s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("output", nargs="?", type=Path)
    modes = p.add_mutually_exclusive_group(required=True)
    modes.add_argument("--hero-frames", type=Path)
    modes.add_argument("--write-indices", type=Path)
    args = p.parse_args()
    if args.hero_frames and args.output is None:
        p.error("provide an output MP4 when assembling hero frames")
    main(args.run, args.output, args.hero_frames, args.write_indices)
