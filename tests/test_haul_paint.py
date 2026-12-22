"""The dump truck's paint survey names pad sides from the paint points alone."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from haul_paint import paint_edges  # noqa: E402


def outline(west, east, south, north, sides="wesn", step=0.05, seed=0):
    rng = np.random.default_rng(seed)
    parts = []
    if "w" in sides:
        parts.append(np.column_stack((np.full(200, west), np.linspace(south, north, 200))))
    if "e" in sides:
        parts.append(np.column_stack((np.full(200, east), np.linspace(south, north, 200))))
    if "s" in sides:
        parts.append(np.column_stack((np.linspace(west, east, 200), np.full(200, south))))
    if "n" in sides:
        parts.append(np.column_stack((np.linspace(west, east, 200), np.full(200, north))))
    return np.vstack(parts) + rng.normal(0, 0.03, (sum(len(p) for p in parts), 2))


def test_a_whole_outline_gives_its_four_sides_wherever_it_lies():
    for shift in (0.0, -1.7, -3.0):
        edges = paint_edges(outline(5.4 + shift, 12.6 + shift, -7.15, -1.05))
        assert set(edges) == {"west", "east", "south", "north"}
        assert abs(edges["west"] - (5.4 + shift)) < 0.1 and abs(edges["east"] - (12.6 + shift)) < 0.1
        assert abs(edges["south"] + 7.15) < 0.1 and abs(edges["north"] + 1.05) < 0.1


def test_a_single_side_is_named_from_the_lines_that_cross_it():
    # The east side and the two long sides running west from it, cut off before the west side.
    pts = outline(5.4, 12.6, -7.15, -1.05, sides="esn")
    pts = pts[pts[:, 0] > 8.0]
    edges = paint_edges(pts)
    assert "west" not in edges and abs(edges["east"] - 12.6) < 0.1
    assert abs(edges["south"] + 7.15) < 0.1 and abs(edges["north"] + 1.05) < 0.1


def test_a_lone_line_and_scattered_points_are_not_named():
    assert paint_edges(outline(5.4, 12.6, -7.15, -1.05, sides="w")) == {}
    rng = np.random.default_rng(1)
    assert paint_edges(rng.uniform(-10, 10, (60, 2))) == {}
    assert paint_edges(np.zeros((0, 2))) == {}
