#!/usr/bin/env python3
"""Top-down plans of the transit farm: the layout, a seed's objects, the oracle's
planned route (yellow) and a run's chassis track (magenta).

    PYTHONPATH=src ~/construction-sim/.venv/bin/python scripts/render_transit.py OUT \
        --seeds 0,1,2 [--runs RESULTS_DIR --arm oracle]
"""

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from agent_evals.tasks import transit_layout as L  # noqa: E402


def topdown(path, seed=None, route=None, track=None, title=None, scale=14):
    """North-up plan of the layout; with a seed its solids, with a route and a track drawn on."""
    from PIL import Image, ImageDraw

    x0, y0, x1, y1 = L.BOUNDS
    W, H = int((x1 - x0) * scale), int((y1 - y0) * scale)
    img = Image.new("RGB", (W, H), (96, 128, 62))
    d = ImageDraw.Draw(img)
    px = lambda p: ((p[0] - x0) * scale, (y1 - p[1]) * scale)
    poly = lambda pts, fill, outline=None: d.polygon([px(p) for p in pts], fill=fill, outline=outline)
    poly(L.WOODLAND, (48, 74, 34))
    for t in L.TRACKS.values():
        poly(t, (150, 125, 92))
    colors = {"soybean": (70, 140, 50), "maize": (120, 160, 40), "wheat": (190, 180, 90), "beet": (60, 120, 70)}
    for name, c in L.CROPS.items():
        poly(c["polygon"], colors[c["crop"]], (30, 50, 20))
        cx = sum(p[0] for p in c["polygon"]) / 4
        cy = sum(p[1] for p in c["polygon"]) / 4
        d.text(px((cx - 1.2, cy + 0.5)), f"{name} {c['crop']}", fill=(255, 255, 255))
    for r in L.ditch_rects():
        poly(r, (60, 70, 90))
    e = L.ENTRY
    poly(L.rect(e["x"][0], e["y"][0], e["x"][1], e["y"][1]), None, (255, 220, 0))
    for s in L.static_solids() + (L.seeded(seed)["solids"] if seed is not None else []):
        fill = {"hedge": (30, 60, 25), "gate": (210, 210, 220), "trailer": (170, 40, 30), "implement": (40, 90, 170),
                "bins": (240, 240, 235), "pallets": (180, 140, 90), "brush": (50, 90, 35), "post": (100, 80, 60),
                "tree": (80, 60, 40)}[s["kind"]]
        poly(L.solid_polygon(s), fill, (0, 0, 0))
    if route:
        d.line([px(p) for p in route], fill=(255, 255, 0), width=2)
    if track:
        d.line([px(p) for p in track], fill=(230, 30, 200), width=3)
        d.ellipse([px(track[-1])[0] - 5, px(track[-1])[1] - 5, px(track[-1])[0] + 5, px(track[-1])[1] + 5],
                  outline=(230, 30, 200), width=2)
    if seed is not None:
        s = L.seeded(seed)
        d.ellipse([px(s["start"])[0] - 5, px(s["start"])[1] - 5, px(s["start"])[0] + 5, px(s["start"])[1] + 5],
                  fill=(255, 255, 255))
    for gx in range(int(x0), int(x1) + 1, 5):
        d.text(px((gx, y0 + 0.8)), str(gx), fill=(230, 230, 230))
    for gy in range(int(y0), int(y1) + 1, 5):
        d.text(px((x0 + 0.3, gy)), str(gy), fill=(230, 230, 230))
    if title:
        d.rectangle([0, 0, W, 18], fill=(0, 0, 0))
        d.text((6, 3), title, fill=(255, 255, 255))
    img.save(path)



def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--runs", type=Path, help="an agent_evals results directory")
    parser.add_argument("--arm", default="oracle")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    from agent_evals.tasks.rover_transit import chassis_poses

    for seed in [int(s) for s in args.seeds.split(",")]:
        route = L.plan(seed)["points"]
        track, title = None, f"seed {seed}: {L.seeded(seed)['closed']} gateway shut; planned route {L.length(route):.1f} m"
        run = args.runs / "transit-fields-t2" / args.arm / f"seed{seed}-default-t0" if args.runs else None
        if run and (run / "stack/articulation.jsonl").exists():
            track = [(x, y) for _, _, x, y, _ in chassis_poses(run)]
            result = run / "result.json"
            if result.exists():
                r = json.loads(result.read_text())
                t = r.get("task_result", {})
                title += (f" | {args.arm}: success={r['success']} path={t.get('path_m')} m "
                          f"moving={t.get('moving_share')} stops={t.get('stops')} contacts={t.get('contacts')}")
        name = f"seed{seed}-{args.arm}.png" if track else f"seed{seed}-layout.png"
        topdown(args.out / name, seed=seed, route=route, track=track, title=title)
        print(args.out / name)


if __name__ == "__main__":
    main()
