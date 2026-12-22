"""Replay the navigation voxel accumulator and render a robot-aligned inset per sensor update."""

import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from forest_guard_replay import replay


def inset(grid, pos, rot):
    acc = grid.post.accumulator
    ix, iy, iz = (acc.acc[0] > 0).nonzero(as_tuple=True)
    indices = grid.torch.stack((ix, iy, iz), 1).cpu().numpy()
    xy_world = (indices[:, :2] - acc.grid_px // 2) * acc.voxel_xy_m + acc.origin[:2]
    yaw = np.arctan2(rot[1, 0], rot[0, 0])
    c, s = np.cos(yaw), np.sin(yaw)
    x, y = ((xy_world - pos[:2]) @ np.array([[c, -s], [s, c]])).T
    height = np.maximum(
        0,
        indices[:, 2] * acc.voxel_z_m
        + acc.z_origin
        - grid.post.last_plane_z[ix, iy].cpu().numpy(),
    )
    tall = (
        (grid.post.last_supported & (grid.post.last_height > grid.threshold))[ix, iy]
        .cpu()
        .numpy()
    )
    mask = (abs(x) < 4.25) & (abs(y) < 4.4)
    order = np.argsort((-x + 0.8 * height)[mask], kind="stable")
    x, y, h, tall = (arr[mask][order] for arr in (x, y, height, tall))
    width, height_px = 400, 288

    def proj(x, y, h=0):
        return width * 0.5 - y * 41.5, height_px * 0.56 - x * 25.5 - h * 33.5

    im = Image.new("RGB", (width, height_px), (17, 25, 32))
    d = ImageDraw.Draw(im)
    for k in range(-4, 5):
        d.line([proj(k, -4.4), proj(k, 4.4)], fill=(42, 54, 65))
        d.line([proj(-4.25, k), proj(4.25, k)], fill=(42, 54, 65))
    u, v = proj(x, y, h)
    u, v = np.rint(u).astype(int), np.rint(v).astype(int)
    colors = np.array([52, 83, 91]) + np.clip(h[:, None] / 0.52, 0, 1) * np.array(
        [80, 134, 103]
    )
    colors[tall & (h > 0.15)] = [255, 164, 69]
    layer = np.full((height_px, width), -1, dtype=np.int32)
    rank = np.arange(len(x), dtype=np.int32)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            xx, yy = u + dx, v + dy
            keep = (xx >= 0) & (xx < width) & (yy >= 0) & (yy < height_px)
            np.maximum.at(layer, (yy[keep], xx[keep]), rank[keep])
    pic = np.array(im)
    valid = layer >= 0
    pic[valid] = colors[layer[valid]].astype(np.uint8)
    im = Image.fromarray(pic)
    d = ImageDraw.Draw(im)

    def box(a, b, c, e):
        return [proj(b, e), proj(b, c), proj(a, c), proj(a, e)]

    lo, hi = grid.bounds
    d.polygon(
        box(lo[0], hi[0], lo[1], hi[1]),
        fill=(25, 39, 50),
        outline=(208, 222, 228),
        width=2,
    )
    d.polygon(box(1.95, 2.5, -0.85, 0.85), fill=(124, 144, 153))
    for yy in (-0.70, 0.70):
        d.line([proj(-1.25, yy), proj(1.25, yy)], fill=(92, 113, 125), width=3)
    u, v = proj(0.45, 0)
    d.polygon(
        [(u, v - 9), (u - 6, v + 5), (u, v + 2), (u + 6, v + 5)], fill=(236, 242, 243)
    )
    return im


def main(run, out):
    out.mkdir(exist_ok=True, parents=True)
    rows = []
    flags = [json.loads(l) for l in (run / "obstacles.jsonl").read_text().splitlines()]

    def save(t, grid, pos, rot):
        n = len(rows)
        row = flags[n]
        assert t == row["t"]
        inset(grid, pos, rot).save(out / f"{n:05d}.png")
        rows.append(
            {
                key: row[key]
                for key in (
                    "t",
                    "blocked",
                    "reverse_blocked",
                    "pivot_right_blocked",
                    "pivot_left_blocked",
                    "warm",
                )
            }
        )

    replay(run, None, 0, float("inf"), capture=save)
    (out / "index.json").write_text(json.dumps(rows))
    print(len(rows), "sensor updates")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    main(a.run, a.output)
