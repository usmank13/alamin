"""Check an archived rotor rollout against the known rig, sample times and disk depth."""
import argparse
import json
from pathlib import Path

import numpy as np

from scene_pipeline.sensor_archive import read_camera_frame


def check(root):
    manifest = json.loads((root / "manifest.json").read_text())
    if not manifest["complete"] or manifest["frames"] != 7:
        raise ValueError(f"{root}: expected a complete seven-frame archive")
    stamps, depths = [], []
    for i in range(7):
        frame = read_camera_frame(root, "top", i)
        if frame.rgb.shape != (128, 128, 3) or frame.depth_m.shape != (128, 128):
            raise ValueError(f"{root}: unexpected image shape at sample {i}")
        np.testing.assert_allclose(frame.K, [[128, 0, 63.5], [0, 128, 63.5], [0, 0, 1]])
        expected = np.diag([1., -1., -1., 1.])
        expected[2, 3] = 1.
        np.testing.assert_allclose(frame.world_from_optical, expected, atol=1e-5)
        stamps.append(frame.time_s)
        depths.append(float(np.nanmedian(frame.depth_m)))
    # The disk's upper surface is 2 cm above the origin. Ignore empty rays.
    np.testing.assert_allclose(depths, 0.98, rtol=0, atol=0.001)
    ticks = np.rint(np.arange(7) * 1000 / 15)
    np.testing.assert_allclose(stamps, ticks / 1000, rtol=0, atol=1e-6)
    return dict(archive=str(root), frames=len(stamps), last_s=stamps[-1], median_depth_m=float(np.median(depths)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path, nargs="+")
    print(json.dumps([check(root) for root in parser.parse_args().archives], indent=2))
