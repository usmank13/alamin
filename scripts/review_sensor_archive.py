"""Check each decoded RGB frame against its raw maps and make a review movie."""

import argparse
import json
import subprocess as sp
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def review(root, output):
    meta = json.loads((root / "manifest.json").read_text())
    rows = [
        json.loads(line) for line in (root / "frames.jsonl").read_text().splitlines()
    ]
    if not meta["complete"] or not rows or len(rows) != meta["frames"]:
        raise ValueError("Incomplete archive")
    w, h = meta["width"], meta["height"]
    names = list(meta["K"])
    palette = np.zeros((256, 3), np.uint8)
    for key, (_, rgb) in meta["classes"].items():
        palette[int(key)] = rgb
    lo, hi = 0.3, 20.0
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 15)
    width = 3 * w
    height = (h + 20) * len(names) + 48
    expected = {f"{i:06d}.png" for i in range(len(rows))}
    with ExitStack() as stack:
        decoders = {}
        for n in names:
            for layer in ("depth", "semantic"):
                if {p.name for p in (root / n / layer).glob("*.png")} != expected:
                    raise ValueError(f"Missing or extra maps in {n}/{layer}")
            decoders[n] = stack.enter_context(
                sp.Popen(
                    [
                        "ffmpeg",
                        "-v",
                        "error",
                        "-threads",
                        "1",
                        "-i",
                        str(root / n / "rgb.mp4"),
                        "-f",
                        "rawvideo",
                        "-pix_fmt",
                        "rgb24",
                        "-threads",
                        "1",
                        "pipe:1",
                    ],
                    stdout=sp.PIPE,
                )
            )
        enc = stack.enter_context(
            sp.Popen(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-y",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "-s",
                    f"{width}x{height}",
                    "-r",
                    str(meta["fps"]),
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
                    str(output),
                ],
                stdin=sp.PIPE,
            )
        )
        prev = -np.inf
        counts = np.zeros(256, dtype=np.int64)
        for i, row in enumerate(rows):
            if row["frame"] != i or row["t"] <= prev or set(row["poses"]) != set(names):
                raise ValueError(f"Invalid sample metadata at {i}")
            prev = row["t"]
            canvas = Image.new("RGB", (width, height), (17, 24, 29))
            draw = ImageDraw.Draw(canvas)
            for j, label in enumerate(
                ["RGB", "Semantic classes", "Depth • near bright"]
            ):
                draw.text((7 + j * w, 6), label, font=font)
            for j, n in enumerate(names):
                filename = f"{i:06d}.png"
                with Image.open(root / n / "semantic" / filename) as im:
                    if (
                        im.mode != "P"
                        or im.size != (w, h)
                        or im.getpalette() != palette.ravel().tolist()
                    ):
                        raise ValueError(f"{n} semantic map")
                    mask = np.array(im)
                with Image.open(root / n / "depth" / filename) as im:
                    if im.size != (w, h) or im.mode not in ("I;16", "I"):
                        raise ValueError(f"{n} depth map")
                    mm = np.array(im)
                if not np.isin(mask, list(map(int, meta["classes"]))).all():
                    raise ValueError("Unknown class ID")
                counts += np.bincount(mask.ravel(), minlength=256)
                depth = np.where(
                    mm > 0,
                    np.clip(
                        np.log(hi / np.maximum(mm / 1000, lo)) / np.log(hi / lo), 0, 1
                    )
                    * 235
                    + 20,
                    0,
                ).astype("uint8")
                rgb = decoders[n].stdout.read(w * h * 3)
                if len(rgb) != w * h * 3:
                    raise ValueError(f"RGB truncated at {n}/{filename}")
                y = 28 + j * (h + 20)
                draw.text((7, y), n, font=font)
                for k, img in enumerate(
                    [
                        Image.frombytes("RGB", (w, h), rgb),
                        Image.fromarray(palette[mask]),
                        Image.fromarray(depth),
                    ]
                ):
                    canvas.paste(img, (k * w, y + 20))
            draw.text(
                (7, height - 19),
                f"Simulation  {row['t']:.2f} s     Depth display  0.3–20 m log scale",
                font=font,
            )
            enc.stdin.write(canvas.tobytes())
        enc.stdin.close()
        if enc.wait():
            raise RuntimeError("Preview encoder failed")
        for n, p in decoders.items():
            if p.stdout.read(1) or p.wait():
                raise ValueError(f"Extra frames or decoder failure for {n}")
    print(
        json.dumps(
            dict(
                frames=len(rows),
                cameras=len(names),
                unmapped_pixels=int(counts[255]),
                observed_classes=np.flatnonzero(counts).tolist(),
            )
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    review(a.archive, a.output)
