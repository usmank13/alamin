"""Offline review of registration, calibration and unresolved measurements."""

from html import escape
import json

import numpy as np
from PIL import Image

from ..contracts import read_json
from ..inspection import STYLE
from .evidence import inspect


def station_map(root):
    """North-up map from the simulation grid. Plot stations without inventing curves."""
    bundle = root / "bundle"
    registration = read_json(bundle / "registration.json")
    bounds = np.array(read_json(bundle / "bundle.json")["terrain"]["bounds_m"])
    with np.load(bundle / "terrain.npz") as data:
        z = data["elevation_m"][::-1] + registration["frame"]["origin_m"][2]
    low, high = z.min(), z.max()
    scale = (z - low) / max(high - low, 1e-8)
    colors = np.array([[24, 58, 92], [27, 112, 126], [116, 168, 132], [246, 220, 153]])
    rgb = np.stack([np.interp(scale, np.linspace(0, 1, len(c)), c) for c in colors.T], axis=-1)
    Image.fromarray(rgb.astype("uint8")).save(root / "elevation.png")
    h, w = z.shape
    marks = []
    rows = []
    for i, (name, xy) in enumerate(registration["stations_xy_m"].items(), 1):
        u, v = (np.array(xy) - bounds[0]) / (bounds[1] - bounds[0])
        x, y = 0.5 + u * (w - 1), 0.5 + (1 - v) * (h - 1)
        marks.append(
            f'<g transform="translate({x} {y})"><title>{escape(name)}</title>'
            '<circle r="6" fill="#192030" stroke="white"/>'
            f'<text y="3" fill="white" font-size="8" text-anchor="middle">{i}</text></g>'
        )
        rows.append(f"<tr><td>{i}</td><td>{escape(name)}</td><td>{xy[0]:.2f}</td><td>{xy[1]:.2f}</td></tr>")
    return (
        f'<div class="grid"><figure><svg viewBox="0 0 {w} {h}" width="100%">'
        f'<image href="elevation.png" width="{w}" height="{h}"/>{"".join(marks)}</svg>'
        f"<figcaption>North up · Low {low:.2f} m (blue) to high {high:.2f} m (sand)</figcaption></figure>"
        "<article><h2>Plan stations</h2><table><tr><th>#</th><th>Station</th>"
        "<th>Local east (m)</th><th>Local north (m)</th></tr>"
        + "".join(rows)
        + "</table><p>Positions show design references. The terrain comes from the elevation grid.</p></article></div>"
    )


def preview(root):
    record = inspect(root)
    if record["scope"] == "terrain":
        media = station_map(root)
    else:
        from sim_harness.runtime import open_runtime

        with open_runtime(root / "mujoco.json") as (runtime, _, _):
            frame = runtime.capture()["query"]
        Image.fromarray(frame.rgb).save(root / "preview.png")
        media = (
            '<figure><img src="preview.png"><figcaption>MuJoCo · Fitted visual geometry '
            "at the query pose</figcaption></figure>"
        )
    title = "Terrain registration" if record["scope"] == "terrain" else "Plant reconstruction"
    gaps = "".join(f"<li>{escape(text)}</li>" for text in record["unresolved"])
    links = " · ".join(
        f'<a href="{p}">{p}</a>'
        for p in ("evidence.json", "validation.json", "bundle/bundle.json", "mujoco.json", "isaac.json")
    )
    checks = escape(json.dumps(record["checks"], indent=2))
    rows = "".join(
        "<tr>"
        + "".join(f"<td>{escape(str(c[k]))}</td>" for k in ("property", "basis", "source", "unit", "value"))
        + "</tr>"
        for c in record["claims"]
    )
    page = root / "index.html"
    page.write_text(
        f'<!doctype html><meta charset="utf-8"><title>{title}</title><style>{STYLE}'
        f"table{{overflow-wrap:anywhere}}</style><h1>{title}</h1><p>{links}</p>{media}"
        f"<h2>Open measurements</h2><ul>{gaps}</ul><h2>Evidence</h2>"
        "<table><tr><th>Property</th><th>Basis</th><th>Source</th><th>Unit</th><th>Value</th></tr>"
        f"{rows}</table><h2>Export checks</h2><pre>{checks}</pre>"
    )
    return page
