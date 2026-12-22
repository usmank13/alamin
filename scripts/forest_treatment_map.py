"""Plot surveyed bounds, measured drum path, plant outcomes and retained objects."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch, Polygon, Rectangle
import numpy as np


def load(path):
    return json.loads(path.read_text())


def figure(run, field, output):
    forest = load(field / "forest.json")
    score = load(run / "score.json")
    bounds = np.asarray(load(field / "mission.json")["bounds_m"])
    events = load(run / "treatment_events.json")
    cut = {e["id"] for e in events if e["type"] == "cut"}
    assert cut == set(score["cleared_ids"]), "Score and event log disagree"
    obstacles = load(field / "obstacle_footprints.json")
    motion = [
        json.loads(row)
        for row in (run / "motion.jsonl").read_text().splitlines()
        if row
    ]
    points = np.asarray([m["drum_xy"] for m in motion])
    active = np.asarray(
        [m["cut"] and abs(m["rpm_rad_s"]) >= 8 for m in motion], dtype=bool
    )
    edge_active = active[1:] & active[:-1]
    segments = np.stack((points[:-1], points[1:]), axis=1)
    fig, ax = plt.subplots(figsize=(12, 7), layout="constrained")
    ax.set_facecolor("#f4f1e7")
    ax.add_patch(
        Rectangle(
            bounds[0],
            *(bounds[1] - bounds[0]),
            linewidth=1.5,
            edgecolor="#536452",
            facecolor="#e6e7d5",
            zorder=1,
        )
    )
    for x, y, r in forest["islands"]:
        ax.add_patch(
            Circle(
                (x, y),
                r,
                linewidth=1.1,
                edgecolor="#86764c",
                facecolor="#e8d9b2",
                linestyle="--",
                zorder=2,
            )
        )
    cells_file = run / "treatment_cells.json"
    if cells_file.exists():
        record = load(cells_file)
        res = record["resolution_m"]
        patches = [Rectangle((i * res, j * res), res, res) for i, j in record["ij"]]
        ax.add_collection(
            PatchCollection(patches, facecolor="#a9d7b3", edgecolor="none", zorder=2.2)
        )
    ax.add_collection(
        LineCollection(
            segments[~edge_active],
            colors="#85918d",
            linewidths=0.9,
            alpha=0.90,
            zorder=3,
        )
    )
    ax.add_collection(
        LineCollection(
            segments[edge_active], colors="#176048", linewidths=1.9, zorder=4
        )
    )
    for obstacle in obstacles:
        if obstacle["kind"] == "trunk":
            patch = Circle(
                obstacle["xy_m"],
                obstacle["radius_m"],
                facecolor="#62462e",
                edgecolor="#392b1f",
            )
        else:
            patch = Polygon(
                obstacle["vertices_m"],
                closed=True,
                facecolor="#6a7379",
                edgecolor="#363e41",
            )
        ax.add_patch(patch)
        patch.set_zorder(4)
    for cleared, marker, color in [(True, "o", "#127058"), (False, "x", "#a63c26")]:
        positions = np.array(
            [
                f["position_m"][:2]
                for f in forest["fuels"]
                if (f["id"] in cut) == cleared
            ]
        )
        if len(positions):
            ax.scatter(
                *positions.T,
                s=21 if cleared else 26,
                marker=marker,
                color=color,
                linewidth=0.9,
                zorder=5,
            )
    ax.plot(*points[0], marker="s", ms=6, color="#243242", zorder=6)
    ax.plot(
        *points[-1],
        marker="D",
        ms=6,
        markeredgecolor="#243242",
        markerfacecolor="white",
        zorder=6,
    )
    ax.set_xlim(
        min(points[:, 0].min() - 0.5, bounds[0, 0] - 0.6),
        max(points[:, 0].max() + 0.5, bounds[1, 0] + 0.6),
    )
    ax.set_ylim(
        min(points[:, 1].min() - 0.7, bounds[0, 1] - 1.3),
        max(points[:, 1].max() + 0.7, bounds[1, 1] + 1.3),
    )
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Local X (m)")
    ax.set_ylabel("Local Y (m)")
    ax.set_title(
        f"Forest treatment   |   {len(cut)} of {score['fuel_total']} fuels cut",
        loc="left",
        fontsize=18,
        pad=10,
    )
    h = [
        Line2D([], [], color="#176048", lw=2, label="Powered drum path"),
        Line2D([], [], color="#85918d", lw=1, label="Transit / drum off"),
        Line2D([], [], color="#127058", marker="o", ls="", label="Cut fuel"),
        Line2D([], [], color="#a63c26", marker="x", ls="", label="Standing fuel"),
        Patch(edgecolor="#536452", facecolor="#e6e7d5", label="Surveyed plot"),
        Patch(
            edgecolor="#86764c",
            facecolor="#e8d9b2",
            linestyle="--",
            label="Preservation buffer",
        ),
        Patch(color="#62462e", label="Retained trunk"),
        Patch(color="#6a7379", label="Rock"),
    ]
    if cells_file.exists():
        h.append(Patch(color="#a9d7b3", label="Active head footprint"))
    ax.legend(
        handles=h,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.11),
        frameon=False,
        fontsize=10,
    )
    ax.spines[["right", "top"]].set_visible(False)
    fig.savefig(output, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--field", type=Path)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    field = a.field or Path(load(a.run / "mission_config.json")["field"])
    figure(a.run, field, a.output or a.run / "treatment_map.png")
