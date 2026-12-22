"""The pad's painted sides from paint points alone (no simulator, no MuJoCo): shared by
the truck's own paint survey (scripts/haul_mission.py `survey_paint`) and the truck on
the Rhizome stack (agent_evals.tasks.haul_isaac)."""

import numpy as np

PAINT_GROUND_BAND_M = 0.8
PAINT_BIN_M = 0.1


def paint_lines(xy, axis):
    """Straight paint lines of constant `axis` coordinate in a cloud of paint points:
    [(coordinate, low end, high end along the other axis)]. A line is a narrow band of
    points that runs at least 1 m along the other axis with few gaps."""
    other = 1 - axis
    if len(xy) < 8:
        return []
    bins = np.rint(xy[:, axis] / PAINT_BIN_M).astype(int)
    values, counts = np.unique(bins, return_counts=True)
    lines, used = [], set()
    for v in values[np.argsort(-counts)]:
        if v in used:
            continue
        band = np.abs(bins - v) <= 2  # a painted stripe is about 0.25 m wide
        used.update(range(v - 4, v + 5))
        sel = xy[band]
        if len(sel) < 8:
            continue
        along = np.rint(sel[:, other] / 0.2).astype(int)
        span = along.max() - along.min() + 1
        if span * 0.2 < 1.0 or len(np.unique(along)) < 0.6 * span:
            continue
        lines.append((float(np.median(sel[:, axis])), float(sel[:, other].min()), float(sel[:, other].max())))
    return sorted(lines)


def paint_edges(xy):
    """The sides of an axis-aligned painted rectangle from its paint points, named by
    what the points themselves show: two lines on an axis are its low and high side; a
    single line is named from which end of the crossing lines it sits at; a line that
    cannot be named is not reported."""
    xy = np.asarray(xy, float).reshape(-1, 2)
    names = {0: ("west", "east"), 1: ("south", "north")}
    found = {axis: paint_lines(xy, axis) for axis in (0, 1)}
    edges = {}
    for axis in (0, 1):
        lines = found[axis]
        if len(lines) >= 2:
            edges[names[axis][0]], edges[names[axis][1]] = lines[0][0], lines[-1][0]
        elif len(lines) == 1 and found[1 - axis]:
            # The crossing lines run from this side to the opposite one.
            lo = min(l[1] for l in found[1 - axis])
            hi = max(l[2] for l in found[1 - axis])
            at = lines[0][0]
            if hi - lo >= 1.5 and min(abs(at - lo), abs(at - hi)) < 0.6:
                edges[names[axis][0 if abs(at - lo) < abs(at - hi) else 1]] = at
    return {k: round(v, 2) for k, v in edges.items()}
