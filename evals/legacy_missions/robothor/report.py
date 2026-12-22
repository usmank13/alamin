"""Verify paired recordings and create a camera replay of the delayed request."""

import numpy as np
import json
import subprocess
from pathlib import Path
from PIL import Image, ImageDraw

runs = Path(__file__).resolve().parents[2] / "runs"
output = runs / "robothor-results"
pairs = {}
for index in (50, 40, 67, 128):
    dirs = [
        runs
        / ("robothor-guided-node" if index == 128 else "robothor-pilot")
        / f"rhizome-node-{index}",
        runs
        / ("robothor-guided-stock" if index == 128 else "robothor-stock-final")
        / f"stock-{index}",
    ]
    assert (dirs[0] / "mission.txt").read_bytes() == (
        dirs[1] / "mission.txt"
    ).read_bytes()
    starts = [json.loads((d / "trace.json").read_text())[0] for d in dirs]
    assert starts[0] == starts[1]
    frames = [np.asarray(Image.open(d / "frame-000.jpg"), dtype=float) for d in dirs]
    pixel_difference = float(np.abs(frames[0] - frames[1]).mean())
    evidence = json.loads((dirs[0] / "node-evidence.json").read_text())
    assert evidence["send"][0]["str"] == "ok"
    case = {}
    for d, name in zip(dirs, ["Rhizome", "Stock"]):
        score = json.loads((d / "score.json").read_text())
        trace = json.loads((d / "trace.json").read_text())
        assert trace[-1]["step"] == score["steps"]
        assert (
            abs(sum(l["distance_m"] for l in score["legs"]) - score["path_m"]) < 0.00001
        )
        case[name] = dict(path=str(d), usage=json.loads((d/"usage.json").read_text()), **score)
        if index == 128:
            delivered = [r for r in trace if r["action"] != "initial"]
            assert "CellPhone" in delivered[0]["visible"]
            assert "CellPhone" not in next(r for r in trace if r["leg"] == 1)["visible"]
        if name == "Rhizome":
            import collections

            counts = collections.Counter(
                json.loads(l)["tool"]
                for l in (d / "tools.jsonl").read_text().splitlines()
            )
            case[name]["tools"] = counts
    case["initial_mean_abs_RGB_difference_0_to_255"] = pixel_difference
    pairs[index] = case
(output / "results.json").write_text(json.dumps(pairs, indent=2))
panels = []
for name in ("Rhizome", "Stock"):
    row = pairs[128][name]
    d = Path(row["path"])
    panels.append(
        (name, d, {r["step"]: r for r in json.loads((d / "trace.json").read_text())})
    )
with subprocess.Popen(
    [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "960x400",
        "-r",
        "2",
        "-i",
        "-",
        "-pix_fmt",
        "yuv420p",
        "-c:v",
        "libx264",
        "-movflags",
        "+faststart",
        str(output / "return-trip.mp4"),
    ],
    stdin=subprocess.PIPE,
) as proc:
    for i in range(max(max(t) for _, _, t in panels) + 5):
        frame = Image.new("RGB", (960, 400))
        draw = ImageDraw.Draw(frame)
        for j, (name, d, shots) in enumerate(panels):
            k = max(k for k in shots if k <= i)
            r = shots[k]
            with Image.open(d / r["frame"]) as view:
                frame.paste(view.resize((480, 360)), (j * 480, 40))
            draw.text(
                (j * 480 + 10, 10),
                f"{name}  |  step {k}  |  {'return to phone' if r['leg'] else 'go to desk'}",
            )
        proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    assert proc.wait() == 0
