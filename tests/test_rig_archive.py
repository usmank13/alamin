"""File-format regression checks for generic camera packets and legacy captures."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace

import numpy as np

from sim_harness.camera_rig import CameraFrame, CameraRig, CameraSpec
from scene_pipeline.sensor_archive import RigArchive, SensorArchive, read_camera_frame


class ArchiveTests(unittest.TestCase):
    def test_mixed_modalities_and_dimensions(self):
        rgb = CameraSpec("color/link", 17, 11, 10, 10, 8, 5, modalities=("rgb",))
        rd = CameraSpec("range", 9, 7, 6, 7, 5, 3, modalities=("depth", "semantic"))
        rig = CameraRig((rgb, rd))
        pose = np.eye(4)
        pose[:3, 3] = [1, 2, 3]
        depth = np.full((7, 9), 1.234, dtype=np.float32)
        depth[0, :2] = [np.nan, 72.]
        mask = np.full((7, 9), 16, dtype=np.uint16)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "capture"
            with RigArchive(path, rig, 5, classes={16: ("rock", (255, 255, 255))}) as archive:
                for t, color in ((0., 15), (.2, 199)):
                    packet = {rgb.name: CameraFrame(t, rgb.K, pose, rgb=np.full((11, 17, 3), color, np.uint8)),
                              rd.name: CameraFrame(t, rd.K, pose, depth_m=depth, semantic_ids=mask)}
                    archive.write_frames(packet)
                    archive.write_frames(packet)
            meta = json.loads((path / "manifest.json").read_text())
            self.assertTrue(meta["complete"])
            self.assertEqual(meta["frames"], 2)
            self.assertNotIn("width", meta)
            frame = read_camera_frame(path, rd.name, 0)
            self.assertIsNone(frame.rgb)
            self.assertAlmostEqual(float(frame.depth_m[1, 1]), 1.234, places=5)
            self.assertTrue(np.isnan(frame.depth_m[0, :2]).all())
            np.testing.assert_array_equal(frame.semantic_ids, mask)
            np.testing.assert_array_equal(frame.world_from_optical, pose)
            np.testing.assert_array_equal(frame.K, rd.K)
            color = read_camera_frame(path, rgb.name, 1)
            self.assertEqual(color.rgb.shape, (11, 17, 3))
            self.assertAlmostEqual(float(color.rgb.mean()), 199, delta=2)
            self.assertEqual(color.time_s, .2)

    def test_legacy_writer(self):
        import mujoco
        model = mujoco.MjModel.from_xml_string('<mujoco><worldbody><camera name="nav"/>'
                                                '<geom pos="0 0 -2" size=".4"/></worldbody></mujoco>')
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        labels = SimpleNamespace(classes={6: ("test", (255, 255, 0))}, profile="legacy", source="fixture",
                                 mask=lambda seg, *args: ((seg[:, :, 0] >= 0).astype(np.uint8) * 6, seg[:, :, 0] >= 0))
        with TemporaryDirectory() as tmp, mujoco.Renderer(model, 48, 64) as renderer:
            path = Path(tmp) / "sensors"
            with SensorArchive(path, model, {"nav": 0}, 64, 48, 5, labels) as archive:
                archive.write(data, renderer)
            frame = read_camera_frame(path, "nav", 0)
            self.assertEqual(frame.semantic_ids[24, 32], 6)
            self.assertAlmostEqual(frame.depth_m[24, 32], 1.6, places=2)
            np.testing.assert_allclose(frame.world_from_optical, np.diag([1, -1, -1, 1]))
            np.testing.assert_equal(json.loads((path / "frames.jsonl").read_text())["poses"]["nav"]["rotation"],
                                    np.eye(3).tolist())


if __name__ == "__main__":
    unittest.main()
