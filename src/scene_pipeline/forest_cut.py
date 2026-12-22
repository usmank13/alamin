"""The forest drum's cut model, free of any simulator: which fuel plants a spinning drum
has cut and which ground cells it has treated, from the drum's pose over time.

This is the geometry `scripts/forest_treatment.py` `Treatment` has always scored with
(MuJoCo); it lives here so the Isaac task scores with the same code from the same
files (`forest.json`, `mission.json`, `terrain.npz` of a plot built by
scripts/forest_plot.py). The caller supplies the drum centre and axle direction; this
module never sees a simulator.

    cut = CutModel.from_field(scene_dir, radius, half_width)
    cut.sweep(t, pos, axis, spinning)     # every sample, in time order
    cut.score()
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

RESOLUTION_M = 0.10
MIN_SPEED_RAD_S = 8.0  # the drum cuts only while commanded on and turning at least this fast
STEM_HEIGHT_M = 0.18  # the part of a plant (and of the ground cover) the drum must reach
SAMPLE_SPACING_M = 0.04  # the drum's path between two samples is filled in at this spacing


class CutModel:
    resolution = RESOLUTION_M
    min_speed = MIN_SPEED_RAD_S

    def __init__(self, fuels, islands, bounds, terrain, x, y, radius, half_width):
        self.fuels = fuels
        self.islands = islands
        self.bounds = np.asarray(bounds, dtype=float)
        self.terrain, self.x, self.y = terrain, x, y
        self.radius, self.half_width = float(radius), float(half_width)
        self.ids = [p["id"] for p in fuels]
        self.index = {n: i for i, n in enumerate(self.ids)}
        self.roots = np.array([p["position_m"] for p in fuels], dtype=float).reshape(-1, 3)
        self.heights = np.array([min(p["height_m"], STEM_HEIGHT_M) for p in fuels])
        self.cells = set()
        self.events = []
        self.cleared = set()
        self.struck = set()
        self.previous = None
        ix, iy = np.meshgrid(
            np.arange(math.floor(self.bounds[0, 0] / self.resolution), math.ceil(self.bounds[1, 0] / self.resolution)),
            np.arange(math.floor(self.bounds[0, 1] / self.resolution), math.ceil(self.bounds[1, 1] / self.resolution)),
        )
        self.eligible = self._eligible_cells(ix, iy)

    @classmethod
    def from_field(cls, field_path, radius, half_width):
        field_path = Path(field_path)
        f = json.loads((field_path / "forest.json").read_text())
        public = json.loads((field_path / "mission.json").read_text())
        with np.load(field_path / "terrain.npz") as a:
            terrain, x, y = a["elevation_m"], a["x_m"], a["y_m"]
        return cls(f["fuels"], f["islands"], public["bounds_m"], terrain, x, y, radius, half_width)

    def _eligible_cells(self, ix, iy):
        x = (ix + 0.5) * self.resolution
        y = (iy + 0.5) * self.resolution
        allowed = np.ones(x.shape, dtype=bool)
        for cx, cy, r in self.islands:
            allowed &= (x - cx) ** 2 + (y - cy) ** 2 > r * r
        return set(zip(ix[allowed].ravel(), iy[allowed].ravel()))

    def _ground(self, xy):
        # Bilinear terrain interpolant, independently sampled from the plot's heights.
        i = np.clip(np.searchsorted(self.x, xy[:, 0]) - 1, 0, len(self.x) - 2)
        j = np.clip(np.searchsorted(self.y, xy[:, 1]) - 1, 0, len(self.y) - 2)
        u = np.clip((xy[:, 0] - self.x[i]) / (self.x[i + 1] - self.x[i]), 0, 1)
        v = np.clip((xy[:, 1] - self.y[j]) / (self.y[j + 1] - self.y[j]), 0, 1)
        return (
            (1 - u) * (1 - v) * self.terrain[j, i]
            + u * (1 - v) * self.terrain[j, i + 1]
            + (1 - u) * v * self.terrain[j + 1, i]
            + u * v * self.terrain[j + 1, i + 1]
        )

    def _hits(self, pos, axis, roots, heights):
        # Select the nearest low point on each vertical stem to the local axle.
        radial = roots - pos
        along = (radial[:, :2] @ axis[:2]) / max(1e-8, float(axis[:2] @ axis[:2]))
        target_z = pos[2] + np.clip(along, -self.half_width, self.half_width) * axis[2]
        radial[:, 2] = np.clip(target_z, roots[:, 2], roots[:, 2] + heights) - pos[2]
        along = radial @ axis
        perp = radial - along[:, None] * axis
        return (np.abs(along) <= self.half_width) & (
            np.sum(perp * perp, axis=1) <= self.radius**2
        )

    def on_cut(self, index, t):
        """A plant was cut (a simulator swaps its visual here)."""

    def _sample(self, pos, axis, t):
        hit = self._hits(pos, axis, self.roots, self.heights) if len(self.roots) else []
        for i in np.flatnonzero(hit):
            n = self.ids[i]
            if n in self.cleared:
                continue
            self.cleared.add(n)
            self.on_cut(int(i), t)
            self.events.append(dict(t=float(t), type="cut", id=n))
        # Include overshoot outside treatment polygon in audit. Rasterize only
        # the local swept strip; walking the entire terrain every tick is costly.
        ext = np.abs(axis[:2]) * self.half_width + self.radius
        low = np.floor((pos[:2] - ext) / self.resolution).astype(int)
        high = np.ceil((pos[:2] + ext) / self.resolution).astype(int)
        ix, iy = np.meshgrid(np.arange(low[0], high[0]), np.arange(low[1], high[1]))
        xy = (np.stack([ix.ravel(), iy.ravel()], axis=1) + 0.5) * self.resolution
        points = np.column_stack([xy, self._ground(xy)])
        hit = self._hits(pos, axis, points, STEM_HEIGHT_M)
        self.cells.update(zip(ix.ravel()[hit], iy.ravel()[hit]))

    def sweep(self, t, pos, axis, spinning):
        """One drum sample: centre `pos` and unit axle direction `axis` (world), and whether
        the drum is cutting (commanded on and at speed). Samples must come in time order;
        the path from the previous cutting sample is filled in."""
        if not spinning:
            self.previous = None
            return
        pos, axis = np.asarray(pos, dtype=float).copy(), np.asarray(axis, dtype=float).copy()
        start, heading = self.previous if self.previous is not None else (pos, axis)
        span = np.linalg.norm(pos - start) + self.half_width * np.linalg.norm(axis - heading)
        steps = max(1, int(math.ceil(span / SAMPLE_SPACING_M)))
        for i in range(1, steps + 1):
            k = i / steps
            v = (1 - k) * heading + k * axis
            self._sample((1 - k) * start + k * pos, v / np.linalg.norm(v), t)
        self.previous = pos, axis

    def strike(self, name, t):
        """The machine touched a retained tree or rock (first touch per object counts)."""
        if name not in self.struck:
            self.struck.add(name)
            self.events.append(dict(t=float(t), type="protected_contact", id=name))

    def score(self):
        area = self.resolution**2
        treated = len(self.cells & self.eligible)
        inside = self.eligible | self.cells
        centers = (np.asarray(sorted(inside), dtype=float) + 0.5) * self.resolution
        # Separate operation outside the rectangle from treatment inside a
        # retained-tree/rock buffer.
        ordered = sorted(inside)
        in_plot = ((centers >= self.bounds[0]) & (centers < self.bounds[1])).all(axis=1)
        buffer_area = (
            sum(c in self.cells and c not in self.eligible and inside_plot for c, inside_plot in zip(ordered, in_plot))
            * area
        )
        outside = sum(c in self.cells and not inside_plot for c, inside_plot in zip(ordered, in_plot)) * area
        return dict(
            fuel_total=len(self.ids),
            fuel_cleared=len(self.cleared),
            fuel_remaining=len(self.ids) - len(self.cleared),
            fuel_fraction=len(self.cleared) / len(self.ids) if self.ids else 0.0,
            eligible_area_m2=round(area * len(self.eligible), 3),
            treated_area_m2=round(area * treated, 3),
            area_fraction=treated / len(self.eligible),
            outside_treated_m2=round(outside, 3),
            retention_buffer_treated_m2=round(buffer_area, 3),
            protected_contacts=sorted(self.struck),
            cleared_ids=sorted(self.cleared),
            cut_model="Axial drum/stem intersection, active command and measured |speed| >=8 rad/s; 0.10 m coverage grid",
        )
