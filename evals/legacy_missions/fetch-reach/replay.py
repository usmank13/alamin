"""Verify recorded Fetch actions and render an action-aligned comparison film."""

import argparse
import json
import subprocess
from pathlib import Path
from pilot import gym, mujoco, np, Image, ImageDraw


def replay(folder):
    score = json.loads((folder / "score.json").read_text())
    env = gym.make("FetchReach-v4")
    env.reset(seed=score["seed"])
    raw = env.unwrapped
    raw.model.site("robot0:grip").rgba[:] = [0, 1, 0, 1]
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [1.17, 0.72, 0.60]
    camera.distance = 1.7
    camera.azimuth = 132
    camera.elevation = -26
    renderer = mujoco.Renderer(raw.model, height=360, width=480)

    def frame(label):
        raw._render_callback()
        renderer.update_scene(raw.data, camera=camera)
        result = Image.fromarray(renderer.render())
        d = ImageDraw.Draw(result)
        d.rectangle((0, 0, 480, 24), fill="black")
        d.text((8, 5), score["harness"] + "  |  " + label)
        return result

    frames = [frame("start")]
    for row in json.loads((folder / "trace.json").read_text()):
        if row["tool"] == "move":
            env.step(np.array(row["command"] + [0.0]))
            frames.append(frame(f"action {len(frames)}"))
    for _ in range(score["hold_steps"]):
        obs, *_ = env.step(np.zeros(4))
    distance = 100 * np.linalg.norm(obs["achieved_goal"] - obs["desired_goal"])
    if not np.isclose(distance, score["final_cm"]):
        raise ValueError(f"Replay differed on {folder}")
    frames.append(frame(f"held position  |  {distance:.1f} cm from goal"))
    renderer.close()
    env.close()
    return frames


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("--rhizome-kind", choices=["rhizome", "rhizome-full", "rhizome-graph", "rhizome-node"], default="rhizome")
    parser.add_argument("--stock-root", type=Path)
    args = parser.parse_args()
    views = [
        replay(args.root / f"{args.rhizome_kind}-{args.seed}"),
        replay((args.stock_root or args.root) / f"stock-{args.seed}"),
    ]
    path = args.root / f"seed-{args.seed}.mp4"
    proc = subprocess.Popen(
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
            "960x360",
            "-r",
            "2",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(path),
        ],
        stdin=subprocess.PIPE,
    )
    for i in range(max(map(len, views)) + 3):
        proc.stdin.write(
            np.hstack([np.asarray(v[min(i, len(v) - 1)]) for v in views]).tobytes()
        )
    proc.stdin.close()
    if proc.wait():
        raise RuntimeError("Video encoder failed")
