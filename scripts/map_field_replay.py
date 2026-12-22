#!/usr/bin/env python3
"""Package one finished map-field (Auto Record) episode for a quick look by a person.

usage: python3 scripts/map_field_replay.py EPISODE_DIR [--out DIR] [--no-video] [--seconds 75]

Writes into EPISODE_DIR (or --out):
  map.png     the corrected map against the coarse drawn boundary: true crop rows, the drawn
              boundary, the saved map's boundary, the recorded rows with start/end markers,
              and zooms on the two row-end edges with the errors from sim-result.json.
  replay.mp4  1280x720 H.264, about --seconds long. Left: top-down map in MAP metres, the
              rover's true path coloured by who drove (nav_model / agent), recorded rows as
              they close, the rover's footprint. Right: the agent's latest camera frame, a
              feed of what it says and does, mission clock, playback speed, row count, driver.
              Agent takeovers play slower than the driving in between.

Frames and geometry come from the scorer (agent_evals.tasks.map_record): MAP is the world
less the chassis's start; the recorder's rows and the saved boundary are read in MAP from
stack/recording/recording.json, as the scorer reads them. Nothing is read from runtime/.
An episode that stopped early (recording not ended or field not completed) gets map.png for
the rows it has and a non-zero exit with the reason; no video.

Needs matplotlib, numpy, Pillow and an ffmpeg binary (system python3 has them here).
"""
import argparse
import bisect
import json
import math
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from agent_evals import spec  # noqa: E402
from agent_evals.tasks.map_record import score_map  # noqa: E402
from agent_evals.tasks.rover_transit import chassis_poses  # noqa: E402

NAV, AGENT = "#257de0", "#f47230"
INK, MUTED, FAINT, GRID, CROP = "#1f1f1f", "#6b6b6b", "#d4d4d4", "#ececec", "#b9c4b0"
SOURCE_COLOUR = {"NAV_MODEL": NAV, "AGENT": AGENT}
SOURCE_LABEL = {"NAV_MODEL": "nav_model", "AGENT": "agent", "NONE": "nobody", "GPS_ROUTE": "nobody"}


def epoch(iso):
    return datetime.fromisoformat(iso.replace("Z", "+00:00")).timestamp()


def fail(msg):
    print(f"map_field_replay: {msg}", file=sys.stderr)
    sys.exit(2)


# ---------------------------------------------------------------- episode data
def load(ep_dir):
    meta = json.loads((ep_dir / "episode.json").read_text())
    task_spec = spec.load(meta["task"])
    module, cls = task_spec.sim["entry"].split(":")
    if cls != "MapRecord":
        fail(f"{meta['task']} is not a map-field task ({task_spec.sim['entry']})")
    from agent_evals.tasks.map_record import MapRecord
    task = MapRecord(ep_dir, int(meta["seed"]), meta.get("variant", "default"), **(task_spec.sim.get("params") or {}))

    track = chassis_poses(ep_dir)  # (wall, sim, x, y, yaw), world frame, 100 Hz
    if not track:
        fail("no stack/articulation.jsonl: nothing to draw")
    x0, y0 = track[0][2:4]  # MAP = world less the chassis's start (the scorer's convention)
    track = np.array([r for r in track[::5] if r[4] is not None])  # 20 Hz is plenty
    track[:, 2] -= x0
    track[:, 3] -= y0

    truth = [(y - y0, a - x0, b - x0) for y, a, b in task.truth()]  # lanes in MAP
    crop = [[(e[0] - x0, e[1] - y0) for e in r["endpoints_m"]] for r in task.bundle()["rows"]]

    result = json.loads((ep_dir / "sim-result.json").read_text()) if (ep_dir / "sim-result.json").exists() else {}
    res = result.get("task") or {}
    coarse = res.get("coarse_boundary") or task.coarse()
    drawn = [[x - x0, y - y0] for x, y in task.boundary_field(coarse["near_m"], coarse["far_m"], coarse.get("side_m", 0.0))]
    rec = task.recording()
    notes = []
    opened = (rec.get("opened_boundary_map") or [None])[0]
    if opened:  # the boundary the stack was given, in MAP: must agree with the scorer's
        off = max(min(math.dist(p, q) for q in opened) for p in drawn)
        if off > 0.05:
            notes.append(f"drawn boundary from the task differs from the recorder's opened boundary by {off:.2f} m")
    rows = (rec.get("rows") or rec.get("rows_before_end") or {}).get("rows_map") or []
    saved = (rec.get("saved_boundary_map") or [None])[0]

    events = task.events()
    closed, count = [], 0  # wall time each row was closed (recorder's row count going up)
    for e in events:
        if e["event"] == "state" and e.get("rows", 0) > count:
            closed += [e["wall"]] * (e["rows"] - count)
            count = e["rows"]
    closed += [None] * (len(rows) - len(closed))
    completed = any(e["event"] == "state" and e.get("recording_phase") == "completed" for e in events) \
        or (rec.get("field_done") or {}).get("next_row_exists") is False

    sources = []  # (wall, requested source)
    path = ep_dir / "stack/node-logs/evidence.jsonl"
    if path.exists():
        with path.open() as f:
            for line in f:
                if '"/nav/source"' in line[:40]:
                    r = json.loads(line)
                    sources.append((r["wall"], r["message"].get("requested") or "NONE"))
    else:
        notes.append("no evidence.jsonl: driver unknown")

    feed, images = trace(ep_dir, sources, closed)

    # Errors: the scorer's numbers from sim-result.json; recomputed with its score_map if absent.
    if not res.get("matches"):
        world_rows = [[(x + x0, y + y0) for x, y in r] for r in rows]
        world_b = [[x + x0, y + y0] for x, y in saved] if saved else None
        _, details = score_map(world_rows, world_b, task.truth(),
                               {k: task.params[k] for k in ("lateral_m", "end_m", "edge_m", "buffer_m") if k in task.params})
        res = {**details, **res}
        notes.append("errors recomputed with map_record.score_map (sim-result.json has none)")

    start, end = task.mission_window()
    return dict(dir=ep_dir, meta=meta, task=task, track=track, truth=truth, crop=crop, coarse=coarse,
                drawn=drawn, rows=rows, saved=saved, closed=closed, completed=completed,
                status=rec.get("status"), sources=sources, feed=feed, images=images, res=res,
                success=result.get("success"), mission=(start, end), notes=notes,
                body=task.body_size)


def closed_by(d, wall):
    """Who drove in the 3 s before a row was closed (the recorder closes it a second or so after the hand-back)."""
    if not wall:
        return None
    return "AGENT" if any(source_at(d["sources"], wall - k * 0.5) == "AGENT" for k in range(7)) else source_at(d["sources"], wall)


def source_at(sources, wall):
    i = bisect.bisect_right([w for w, _ in sources], wall) - 1
    return sources[i][1] if i >= 0 else "NONE"


def trace(ep_dir, sources, closed):
    """Feed entries (wall, kind, text) and camera frames (wall, path, tool) from trace/."""
    feed, images = [], []
    steps = ep_dir / "trace/steps.jsonl"
    quiet = {"memory_read", "memory_write", "robot_state", "wait_for_event", "aigen_cli", "run_skill"}
    if steps.exists():
        for line in steps.open():
            s = json.loads(line)
            t = epoch(s["t"])
            for text in s.get("text") or []:
                text = " ".join(text.split())
                if text:
                    feed.append((t, "says", text))
            results = {r["tool_use_id"]: r for r in s.get("results") or []}
            for call in s.get("tool_calls") or []:
                name = call["name"].rpartition("__")[2]
                res = results.get(call["id"]) or {}
                rt = epoch(res["t"]) if res.get("t") else t
                for part in res.get("content") or []:
                    if part.get("type") == "image" and (ep_dir / "trace" / part["file"]).exists():
                        images.append((rt, ep_dir / "trace" / part["file"], name))
                args = call.get("input") or {}
                if name == "send_message":
                    feed.append((t, "message", args.get("text", "")))
                elif name == "end_row_here":
                    feed.append((t, "tool", "end_row_here()"))
                    text = next((p["text"] for p in res.get("content") or [] if p.get("type") == "text"), "")
                    try:
                        r = json.loads(text)
                        bits = [f"end moved {r['end_moved_m']:+.2f} m" if "end_moved_m" in r else "",
                                f"start {r['start']}" if r.get("start") else "", f"turn {r['turn']}" if r.get("turn") else "",
                                "field done" if r.get("field_done") else ""]
                        feed.append((rt, "result", "→ " + ", ".join(b for b in bits if b)))
                    except (ValueError, TypeError):
                        feed.append((rt, "result", "→ " + text[:120]))
                elif name not in quiet:
                    a = ", ".join(f"{k}={json.dumps(v)}" for k, v in args.items())
                    feed.append((t, "tool", f"{name}({a})"))
    for (w, src), prev in zip(sources, [None] + [s for _, s in sources]):
        if src != prev and src in ("AGENT", "NAV_MODEL"):
            feed.append((w, "handoff", src))
    for k, w in enumerate(closed):
        if w is not None:
            feed.append((w, "row", f"row {k + 1} recorded"))
    feed.sort(key=lambda e: e[0])
    images.sort(key=lambda e: e[0])
    return feed, images


def stopped_early(d):
    lanes = len(d["truth"])
    if d["status"] != "ended":
        return f"recording status is {d['status']!r}, not 'ended'"
    if not d["completed"] and len(d["rows"]) < lanes:  # every lane recorded is a finished field
        return f"recorder never reported the field completed ({len(d['rows'])} of {lanes} rows recorded)"
    return None


# ---------------------------------------------------------------- map.png
def edge_numbers(d):
    res, c = d["res"], d["coarse"]
    m = [x for x in res.get("matches") or [] if "row" in x]
    e = res.get("edges") or []
    worst = lambda vals: max((abs(v) for v in vals if v is not None), default=None)
    return {"near": dict(coarse=c["near_m"], row=worst(x["start_err_m"] for x in m), edge=worst(x["near_err_m"] for x in e)),
            "far": dict(coarse=c["far_m"], row=worst(x["end_err_m"] for x in m), edge=worst(x["far_err_m"] for x in e))}


def write_map(d, out, early=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": FAINT})
    fig = plt.figure(figsize=(13, 7.2), dpi=150)
    gs = fig.add_gridspec(1, 3, width_ratios=[2.5, 1, 1], wspace=0.18, left=0.05, right=0.985, top=0.86, bottom=0.17)
    ax, zn, zf = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])
    xc0 = min(min(p[0] for p in r) for r in d["crop"])
    xc1 = max(max(p[0] for p in r) for r in d["crop"])
    ys = [p[1] for r in d["crop"] for p in r]
    drawn = np.array(d["drawn"] + d["drawn"][:1])
    closer = [closed_by(d, w) for w in d["closed"]]

    def draw(a, labels):
        a.axvspan(xc0, xc1, color="#f3f5f0", zorder=0, lw=0)
        for r in d["crop"]:
            a.plot([p[0] for p in r], [p[1] for p in r], color=CROP, lw=2.2, solid_capstyle="butt", zorder=1)
        a.plot(drawn[:, 0], drawn[:, 1], color=MUTED, lw=1.2, ls=(0, (5, 3)), zorder=2)
        if d["saved"]:
            s = np.array(d["saved"] + d["saved"][:1])
            a.plot(s[:, 0], s[:, 1], color=INK, lw=1.2, zorder=3)
        for k, r in enumerate(d["rows"]):
            r = np.array(r)
            a.plot(r[:, 0], r[:, 1], color="#4d4d4d", lw=0.9, zorder=4)
            a.plot(*r[0], "o", ms=4.5, mfc="white", mec=INK, mew=0.9, zorder=5)
            agent = closer[k] == "AGENT"
            a.plot(*r[-1], "s" if agent else "o", ms=4.5, mfc=AGENT if agent else INK, mec="white", mew=0.6, zorder=5)
        a.grid(color=GRID, lw=0.6)
        a.set_axisbelow(True)
        for sp in a.spines.values():
            sp.set_visible(False)

    draw(ax, True)
    ax.set_aspect("equal")
    allx = [p[0] for p in d["drawn"]] + [xc0, xc1] + ([p[0] for p in d["saved"]] if d["saved"] else [])
    ax.set_xlim(min(allx) - 0.8, max(allx) + 0.8)
    ax.set_ylim(min(ys + [p[1] for p in d["drawn"]]) - 0.6, max(ys + [p[1] for p in d["drawn"]]) + 1.1)
    ax.set_xlabel("x along the rows, MAP m")
    ax.set_ylabel("y across the rows, MAP m")
    ax.set_title("Whole field", loc="left", fontsize=10, color=INK)
    top = max(p[1] for p in d["drawn"])
    ax.text(d["drawn"][1][0], top + 0.15, "drawn boundary", color=MUTED, ha="right", va="bottom", fontsize=8)
    ax.text(xc0, top + 0.55, "true crop extent (shaded)", color=MUTED, ha="left", va="bottom", fontsize=8)

    nums = edge_numbers(d)
    lanes_y = [t[0] for t in d["truth"]]
    for a, side, centre in ((zn, "near", xc0), (zf, "far", xc1)):
        draw(a, False)
        n = nums[side]
        cx = centre + (-n["coarse"] if side == "near" else n["coarse"])  # where the drawn edge is
        lo, hi = min(centre, cx), max(centre, cx)
        a.set_xlim(lo - 0.7, hi + 0.7)
        a.set_ylim(min(lanes_y) - 0.9, max(lanes_y) + 1.9)
        a.set_xlabel("x, MAP m (stretched)")
        a.tick_params(labelleft=False, left=False)
        name = "Near (start) edge" if side == "near" else "Far (end) edge"
        a.set_title(f"{name}, x ≈ {centre:.1f} m", loc="left", fontsize=10, color=INK)
        short = (n["coarse"] < 0)
        cw = f"drawn edge {abs(n['coarse']):.2f} m {'short of' if short else 'past'} the crop"
        fw = (f"worst row end {n['row']:.2f} m" if n["row"] is not None else "no rows") + \
             (f"\nworst saved edge {n['edge']:.2f} m" if n["edge"] is not None else "\nno saved boundary")
        a.text(0.03, 0.995, cw + "\n" + fw, transform=a.transAxes, ha="left", va="top", fontsize=8.5, color=INK,
               bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=FAINT, lw=0.8))
        a.annotate("", xy=(centre, min(lanes_y) - 0.55), xytext=(cx, min(lanes_y) - 0.55),
                   arrowprops=dict(arrowstyle="<->", color=MUTED, lw=0.9))
        a.text((centre + cx) / 2, min(lanes_y) - 0.7, f"{abs(n['coarse']):.2f} m", ha="center", va="top", fontsize=8, color=MUTED)

    handles = [Patch(fc="#f3f5f0", ec="none", label="true crop extent"),
               Line2D([], [], color=CROP, lw=2.2, label="crop rows (truth)"),
               Line2D([], [], color=MUTED, lw=1.2, ls=(0, (5, 3)), label="drawn coarse boundary"),
               Line2D([], [], color=INK, lw=1.2, label="saved map boundary"),
               Line2D([], [], color="#4d4d4d", lw=0.9, marker="o", ms=4.5, mfc="white", mec=INK, label="recorded row, start"),
               Line2D([], [], color="none", marker="s", ms=5, mfc=AGENT, mec="white", label="row end, closed by agent"),
               Line2D([], [], color="none", marker="o", ms=5, mfc=INK, mec="white", label="row end, closed without agent")]
    if all(c == "AGENT" for c in closer):
        handles.pop()
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 0.005))
    m = d["meta"]
    res = d["res"]
    verdict = {True: "passed", False: "failed", None: "not scored"}[d["success"]]
    fig.suptitle(f"Coarse drawn boundary vs corrected map: {m['task']}, seed {m['seed']}, {m.get('arm', '')} arm",
                 x=0.05, ha="left", y=0.975, fontsize=13, color=INK)
    n_rows = res.get('rows_recorded', len(d['rows']))
    sub = (f"{'Stopped early: ' + early + '.' + chr(10) if early else ''}{n_rows} row{'' if n_rows == 1 else 's'} recorded for {res.get('lanes_true', len(d['truth']))} lanes; "
           f"worst row-end error {res.get('worst_row_end_err_m')} m, worst saved-boundary edge error "
           f"{res.get('worst_edge_err_m')} m (tolerance {res.get('tolerances', {}).get('end_m', 0.5)} m); episode {verdict}.\n"
           f"Edge errors are against the crop end plus the map's {res.get('tolerances', {}).get('buffer_m', 0.1)} m buffer.")
    fig.text(0.05, 0.935, sub, ha="left", va="top", fontsize=9, color=MUTED)
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------- replay.mp4
W, H, FPS, SS = 1280, 720, 30, 2     # frame size, rate, supersampling of the map geometry
MAP_W, SIDE_X = 800, 800             # main panel 0..800, side panel 800..1280
TL_H = 64                            # timeline strip at the bottom of the main panel
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans{}.ttf"
MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"


def rgb(h):
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


def mix(c, f, base=(255, 255, 255)):
    c = rgb(c) if isinstance(c, str) else c
    return tuple(round(b + (a - b) * f) for a, b in zip(c, base))


def schedule(t0, t1, spells, holds, seconds):
    """Wall time of each output frame. Agent spells play at `slow`, the rest at `fast`;
    each hold (an end_row_here result) freezes for 1.2 s. Speeds chosen to land near `seconds`."""
    agent = sum(max(0, min(b, t1) - max(a, t0)) for a, b in spells)
    other = (t1 - t0) - agent
    hold_s = 1.2 * len(holds) + 2.5
    fast = max(20.0, other / max(8.0, 0.3 * (seconds - hold_s)))
    left = seconds - hold_s - other / fast
    slow = min(fast / 2, max(4.0, agent / max(left, 1.0))) if agent else fast
    frames, t, hold_i = [], t0, 0
    while t < t1:
        in_agent = any(a <= t < b for a, b in spells)
        speed = slow if in_agent else fast
        frames.append((t, speed))
        while hold_i < len(holds) and holds[hold_i] <= t:
            frames += [(holds[hold_i], 0.0)] * round(1.2 * FPS)
            hold_i += 1
        t += speed / FPS
    return frames, fast, slow


def wrap(draw, text, font, width, max_lines):
    lines, line = [], ""
    for word in text.split():
        trial = f"{line} {word}".strip()
        if draw.textlength(trial, font=font) <= width or not line:
            line = trial
        else:
            lines.append(line)
            line = word
    lines.append(line)
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        while lines[-1] and draw.textlength(lines[-1] + "…", font=font) > width:
            lines[-1] = lines[-1][:-1]
        lines[-1] += "…"
    return lines


def clock(s):
    sign = "-" if s <= -1 else ""
    s = abs(int(s))
    return f"{sign}{s // 60:02d}:{s % 60:02d}"


def write_video(d, out, seconds):
    from PIL import Image, ImageDraw, ImageFont
    f = lambda style, size: ImageFont.truetype(FONT.format(style), size)
    caps, small, body, medium, big = f("-Bold", 11), f("", 12), f("", 13), f("-Bold", 13), f("-Bold", 22)
    mono = ImageFont.truetype(MONO, 11)

    tr = d["track"]
    start, end = d["mission"]
    rec_start = next((w for w, s in d["sources"] if s == "NAV_MODEL"), tr[0, 0])
    t0 = max(tr[0, 0], min(start or rec_start, rec_start) - 2)
    t1 = min(tr[-1, 0], (end or tr[-1, 0]) + 3)
    zero = start or t0
    spells = []
    for k, (w, s) in enumerate(d["sources"]):
        if s == "AGENT":
            nxt = next((w2 for w2, s2 in d["sources"][k + 1:] if s2 != "AGENT"), t1)
            if not spells or spells[-1][1] < w:
                spells.append((w, nxt))
    holds = sorted(w for w in d["closed"] if w)
    frames, fast, slow = schedule(t0, t1, spells, holds, seconds)

    # Main panel geometry: MAP metres to pixels, equal aspect, north (+y) up.
    pts = [tr[:, 2:4], np.array(d["drawn"])] + [np.array(r) for r in d["crop"]]
    if d["saved"]:
        pts.append(np.array(d["saved"]))
    allp = np.vstack(pts)
    lo, hi = allp.min(0) - 1.2, allp.max(0) + 1.2
    ph = H - TL_H - 44  # plot area below a 44 px title strip
    scale = min((MAP_W - 20) / (hi[0] - lo[0]), ph / (hi[1] - lo[1]))
    ox = 10 + ((MAP_W - 20) - scale * (hi[0] - lo[0])) / 2
    oy = 44 + (ph - scale * (hi[1] - lo[1])) / 2
    px = lambda x, y: (ox + (x - lo[0]) * scale, oy + (hi[1] - y) * scale)
    pxs = lambda x, y: tuple(v * SS for v in px(x, y))

    # Static base (supersampled): grid, crop rows, drawn boundary.
    base = Image.new("RGB", (MAP_W * SS, (H - TL_H) * SS), "white")
    b = ImageDraw.Draw(base)
    for gx in range(math.ceil(lo[0]), math.floor(hi[0]) + 1):
        if gx % 2 == 0:
            b.line([pxs(gx, lo[1]), pxs(gx, hi[1])], fill=rgb(GRID), width=SS)
    for gy in range(math.ceil(lo[1]), math.floor(hi[1]) + 1):
        if gy % 2 == 0:
            b.line([pxs(lo[0], gy), pxs(hi[0], gy)], fill=rgb(GRID), width=SS)
    for r in d["crop"]:
        b.line([pxs(*r[0]), pxs(*r[-1])], fill=rgb(CROP), width=round(0.16 * scale * SS))
    ring = d["drawn"] + d["drawn"][:1]
    for p, q in zip(ring, ring[1:]):  # dashed
        n = max(1, int(math.dist(p, q) / 0.3))
        for k in range(0, n, 2):
            a, c = [p[i] + (q[i] - p[i]) * k / n for i in (0, 1)], [p[i] + (q[i] - p[i]) * min(k + 1, n) / n for i in (0, 1)]
            b.line([pxs(*a), pxs(*c)], fill=rgb(MUTED), width=2 * SS)
    layer = base.copy()  # path and rows accumulate here
    ld = ImageDraw.Draw(layer)

    # Static chrome at 1x: side panel background, titles, legend.
    chrome = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    c = ImageDraw.Draw(chrome)
    c.rectangle([SIDE_X, 0, W, H], fill=(247, 247, 246, 255))
    c.line([SIDE_X, 0, SIDE_X, H], fill=rgb(FAINT) + (255,))
    m = d["meta"]
    c.text((14, 12), f"Rover path while mapping the field, {m['task']} seed {m['seed']} (MAP metres, top-down)", font=medium, fill=INK)
    lx, ly = 14, H - TL_H - 22
    items = [("line", NAV, "nav_model drove"), ("line", AGENT, "agent drove"), ("line", INK, "recorded row"),
             ("square", AGENT, "row closed by agent"),
             ("dash", MUTED, "drawn boundary"), ("thick", CROP, "true crop rows")]
    for kind, col, label in items:
        if kind == "square":
            c.rectangle([lx + 5, ly + 3, lx + 13, ly + 11], fill=rgb(col), outline="white")
        elif kind == "dash":
            for k in range(3):
                c.line([lx + k * 7, ly + 7, lx + k * 7 + 4, ly + 7], fill=rgb(col), width=2)
        else:
            c.line([lx, ly + 7, lx + 18, ly + 7], fill=rgb(col), width={"line": 3, "thick": 5}[kind])
        c.text((lx + 24, ly), label, font=small, fill=INK)
        lx += 24 + c.textlength(label, font=small) + 18
    # label the drawn boundary and the field directly
    top_right = max(d["drawn"], key=lambda p: (p[1], p[0]))
    tx, ty = px(*top_right)
    c.text((tx, ty - 4), "drawn boundary", font=small, fill=MUTED, anchor="rb")

    # Timeline strip geometry
    tlx0, tlx1, tly = 14, MAP_W - 14, H - TL_H + 22
    tpx = lambda w: tlx0 + (tlx1 - tlx0) * (min(max(w, t0), t1) - t0) / (t1 - t0)
    segs = []
    for k, (w, s) in enumerate(d["sources"]):
        nxt = d["sources"][k + 1][0] if k + 1 < len(d["sources"]) else t1
        if nxt > t0 and w < t1:
            segs.append((max(w, t0), min(nxt, t1), s))
    c.text((tlx0, H - TL_H + 4), "WHO DRIVES", font=caps, fill=MUTED)
    c.text((tlx1, tly + 12), clock(t1 - zero), font=small, fill=MUTED, anchor="ra")
    c.text((tlx0, tly + 12), clock(t0 - zero), font=small, fill=MUTED)

    img_cache = {}

    def camera(path):
        if path not in img_cache:
            img_cache.clear()
            img_cache[path] = Image.open(path).convert("RGB").resize((448, 336), Image.LANCZOS)
        return img_cache[path]

    feed_t = [e[0] for e in d["feed"]]
    img_t = [e[0] for e in d["images"]]
    src_w = [w for w, _ in d["sources"]]
    rows_drawn = 0
    ti = 0  # track index drawn so far
    L, Wd = d["body"]

    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "26",
                           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
    feed_cache = {}
    for n, (t, speed) in enumerate(frames):
        # path up to t
        j = int(np.searchsorted(tr[:, 0], t, side="right"))
        while ti + 1 < j:
            a, bq = tr[ti], tr[ti + 1]
            s = source_at(d["sources"], a[0])
            ld.line([pxs(a[2], a[3]), pxs(bq[2], bq[3])], fill=rgb(SOURCE_COLOUR.get(s, MUTED)), width=round(2.5 * SS))
            ti += 1
        while rows_drawn < len(d["rows"]) and d["closed"][rows_drawn] and d["closed"][rows_drawn] <= t:
            r = d["rows"][rows_drawn]
            ld.line([pxs(*p) for p in r], fill=rgb(INK), width=SS)
            e = pxs(*r[-1])
            mark = rgb(AGENT) if closed_by(d, d["closed"][rows_drawn]) == "AGENT" else rgb(INK)
            ld.rectangle([e[0] - 4 * SS, e[1] - 4 * SS, e[0] + 4 * SS, e[1] + 4 * SS], fill=mark, outline="white", width=SS)
            rows_drawn += 1
        k = max(0, j - 1)
        x, y, yaw = tr[k, 2], tr[k, 3], tr[k, 4]
        src = source_at(d["sources"], t)
        frame_map = layer.copy()
        fd = ImageDraw.Draw(frame_map)
        cy, sy = math.cos(yaw), math.sin(yaw)
        corners = [(x + cy * u - sy * v, y + sy * u + cy * v) for u, v in
                   ((L / 2, Wd / 2), (-L / 2, Wd / 2), (-L / 2, -Wd / 2), (L / 2, -Wd / 2))]
        col = rgb(SOURCE_COLOUR.get(src, MUTED))
        fd.polygon([pxs(*p) for p in corners], fill=mix(col, 0.18), outline=col, width=2 * SS)
        nose = [(x + cy * L / 2, y + sy * L / 2), (x + cy * L / 6 - sy * 0.3, y + sy * L / 6 + cy * 0.3),
                (x + cy * L / 6 + sy * 0.3, y + sy * L / 6 - cy * 0.3)]
        fd.polygon([pxs(*p) for p in nose], fill=col)
        frame = Image.new("RGB", (W, H), "white")
        frame.paste(frame_map.resize((MAP_W, H - TL_H), Image.LANCZOS), (0, 0))
        frame.paste(chrome, (0, 0), chrome)
        dr = ImageDraw.Draw(frame)

        # timeline
        for a, bq, s in segs:
            colr = SOURCE_COLOUR.get(s)
            if colr:
                dr.rectangle([tpx(a), tly, tpx(bq), tly + 7], fill=mix(colr, 0.3))
                if t > a:
                    dr.rectangle([tpx(a), tly, tpx(min(bq, t)), tly + 7], fill=rgb(colr))
        for w in holds:
            dr.line([tpx(w), tly - 4, tpx(w), tly + 11], fill=rgb(INK) if w <= t else rgb(FAINT), width=1)
        dr.ellipse([tpx(t) - 5, tly - 2, tpx(t) + 5, tly + 9], fill=rgb(INK), outline="white", width=2)

        # side panel header: clock, speed, rows, driver
        X = SIDE_X + 16
        dr.text((X, 10), "MISSION TIME", font=caps, fill=MUTED)
        dr.text((X, 24), clock(t - zero), font=big, fill=INK)
        dr.text((X + 110, 10), "PLAYBACK", font=caps, fill=MUTED)
        dr.text((X + 110, 24), "paused" if speed == 0 else f"{speed:.0f}×", font=big, fill=INK)
        dr.text((X + 220, 10), "ROWS RECORDED", font=caps, fill=MUTED)
        dr.text((X + 220, 24), f"{rows_drawn} / {len(d['truth'])}", font=big, fill=INK)
        dr.text((X, 60), "DRIVING", font=caps, fill=MUTED)
        bx = X
        for key in ("NAV_MODEL", "AGENT"):
            label = SOURCE_LABEL[key]
            tw = dr.textlength(label, font=medium)
            on = src == key
            dr.rounded_rectangle([bx, 76, bx + tw + 28, 100], 12, fill=rgb(SOURCE_COLOUR[key]) if on else (255, 255, 255),
                                 outline=rgb(SOURCE_COLOUR[key]) if on else rgb(FAINT))
            dr.text((bx + 14, 88), label, font=medium, fill=(255, 255, 255) if on else rgb(MUTED), anchor="lm")
            bx += tw + 40
        if src not in ("NAV_MODEL", "AGENT"):
            dr.text((bx, 88), "nobody (stopped)", font=medium, fill=INK, anchor="lm")

        # camera frame
        dr.text((X, 112), "AGENT'S LATEST CAMERA FRAME", font=caps, fill=MUTED)
        ii = bisect.bisect_right(img_t, t) - 1
        cam_y = 128
        if ii >= 0:
            wt, path, tool = d["images"][ii]
            frame.paste(camera(path), (X, cam_y))
            dr.rectangle([X - 1, cam_y - 1, X + 448, cam_y + 336], outline=rgb(AGENT) if t - wt < 4 else rgb(FAINT),
                         width=2 if t - wt < 4 else 1)
            tag = f"{tool} at {clock(wt - zero)}"
            tw = dr.textlength(tag, font=small)
            dr.rectangle([X + 6, cam_y + 6, X + 18 + tw, cam_y + 24], fill=(255, 255, 255))
            dr.text((X + 12, cam_y + 15), tag, font=small, fill=INK, anchor="lm")
        else:
            dr.rectangle([X, cam_y, X + 448, cam_y + 336], fill=(236, 236, 234))
            dr.text((X + 224, cam_y + 168), "no frame grabbed yet", font=body, fill=MUTED, anchor="mm")

        # feed
        fy0 = cam_y + 336 + 14
        dr.text((X, fy0), "WHAT THE AGENT IS DOING", font=caps, fill=MUTED)
        shown = bisect.bisect_right(feed_t, t)
        if shown not in feed_cache:
            feed_cache.clear()
            feed_cache[shown] = render_feed(d["feed"][:shown], zero, (448, H - fy0 - 22), body, mono, small)
        frame.paste(feed_cache[shown], (X, fy0 + 16))
        ff.stdin.write(frame.tobytes())
    for _ in range(round(2.5 * FPS)):  # hold the end
        ff.stdin.write(frame.tobytes())
    ff.stdin.close()
    ff.wait()
    if ff.returncode:
        fail("ffmpeg failed")
    return len(frames) / FPS + 2.5, fast, slow


def render_feed(entries, zero, size, body, mono, small):
    """The newest feed entries, newest at the bottom, older ones fading."""
    from PIL import Image, ImageDraw
    w, h = size
    im = Image.new("RGB", size, (247, 247, 246))
    d = ImageDraw.Draw(im)
    y = h
    tx = 44
    for age, (t, kind, text) in enumerate(reversed(entries)):
        f = 1.0 if age == 0 else 0.75 if age < 3 else 0.5
        ink, mut = mix(INK, f, (247, 247, 246)), mix(MUTED, f, (247, 247, 246))
        if kind in ("says", "message"):
            lines = wrap(d, text if kind == "says" else f"to operator: {text}", body, w - tx - 8, 3)
            hgt = 17 * len(lines)
            y -= hgt
            d.rectangle([tx - 7, y + 2, tx - 5, y + hgt - 2], fill=mix(AGENT, f, (247, 247, 246)))
            for k, line in enumerate(lines):
                d.text((tx, y + 17 * k), line, font=body, fill=ink)
        elif kind in ("tool", "result"):
            lines = wrap(d, text, mono, w - tx - 8, 2)
            hgt = 15 * len(lines)
            y -= hgt
            for k, line in enumerate(lines):
                d.text((tx, y + 15 * k), line, font=mono, fill=ink if kind == "result" else mut)
        else:  # handoff / row
            label = f"hand-off to {SOURCE_LABEL[text]}" if kind == "handoff" else text
            hgt = 17
            y -= hgt
            if kind == "handoff":
                d.ellipse([tx, y + 4, tx + 8, y + 12], fill=mix(SOURCE_COLOUR[text], f, (247, 247, 246)))
            else:
                d.rectangle([tx, y + 4, tx + 8, y + 12], fill=ink)
            d.text((tx + 14, y), label, font=small, fill=ink)
        d.text((0, y + 1), clock(t - zero), font=small, fill=mut)
        y -= 7
        if y < 0:
            break
    arr = np.asarray(im).astype(np.float32)  # fade the top edge
    n = min(30, h)
    ramp = np.linspace(0, 1, n)[:, None, None]
    arr[:n] = np.array((247, 247, 246)) + (arr[:n] - np.array((247, 247, 246))) * ramp
    return Image.fromarray(arr.astype(np.uint8))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("episode", type=Path)
    ap.add_argument("--out", type=Path, help="output directory (default: the episode directory)")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--seconds", type=float, default=75, help="aim for a video about this long")
    args = ap.parse_args()
    ep = args.episode.resolve()
    if not (ep / "episode.json").exists():
        fail(f"{ep}: no episode.json, not an episode directory")
    out = (args.out or ep).resolve()
    out.mkdir(parents=True, exist_ok=True)
    began = time.time()
    d = load(ep)
    for note in d["notes"]:
        print("note:", note, flush=True)
    early = stopped_early(d)
    write_map(d, out / "map.png", early)
    print(f"{out / 'map.png'}  {(out / 'map.png').stat().st_size / 1e3:.0f} kB", flush=True)
    if early:
        n = len(d["rows"])
        fail(f"episode stopped early: {early}; wrote map.png for the {n} row{'' if n == 1 else 's'} it has, no video")
    if not args.no_video:
        length, fast, slow = write_video(d, out / "replay.mp4", args.seconds)
        size = (out / "replay.mp4").stat().st_size / 1e6
        print(f"{out / 'replay.mp4'}  {size:.1f} MB, {length:.0f} s at {W}x{H}, {fast:.0f}x between takeovers, {slow:.0f}x during")
    print(f"done in {time.time() - began:.0f} s")


if __name__ == "__main__":
    main()
