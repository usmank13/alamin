"""Calibrated target, moving camera and stable classes on either engine.

For the Isaac half, run this file with Isaac's python.sh and ALAMIN_TEST_ISAAC=1.
"""
import atexit
import os
from pathlib import Path
import sys
import unittest
import xml.etree.ElementTree as ET

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sim_harness.camera_backends import (
    IsaacCameraAdapter, MujocoCameraAdapter, add_mujoco_cameras, add_usd_cameras,
)
from sim_harness.camera_rig import CameraRig, CameraSpec


def rig():
    return CameraRig.from_dict({"cameras": [
        dict(name="gimbal optical", width=96, height=72, fx=92., fy=76.,
             cx=42., cy=41., parent="mount", modalities=["rgb", "depth", "semantic"]),
        dict(name="fixed", width=73, height=61, fx=64., fy=64., cx=36., cy=30.,
             modalities=["depth"]),
    ]})


class CameraTests(unittest.TestCase):
    def test_invalid_rig(self):
        spec = rig().cameras[0]
        with self.assertRaises(ValueError):
            CameraRig((spec, spec))
        with self.assertRaises(ValueError):
            CameraSpec("sensor", 10, 10, 0., 9., 4., 4.)

    def check_motion(self, runtime, set_mount):
        previous_time = -1.
        for x in (0., .2):
            set_mount(x)
            runtime.step(3)
            frames = runtime.capture()
            moving, fixed = frames["gimbal optical"], frames["fixed"]
            self.assertGreater(moving.time_s, previous_time)
            previous_time = moving.time_s
            self.assertEqual(moving.time_s, fixed.time_s)
            self.assertIsNone(fixed.rgb)
            self.assertEqual(fixed.depth_m.shape, (61, 73))
            np.testing.assert_allclose(moving.world_from_optical[:3, 3], [x, 0, 0], atol=1e-6)
            np.testing.assert_allclose(fixed.world_from_optical, np.eye(4), atol=1e-6)
            self.assertEqual(moving.rgb.shape, (72, 96, 3))
            y, u = np.where(moving.semantic_ids == 16)
            self.assertGreater(len(u), 0)
            self.assertAlmostEqual(u.mean(), 42 + 92 * (.3 - x) / 2.1, delta=1.2)
            self.assertAlmostEqual(y.mean(), 41 + 76 * .1 / 2.1, delta=1.2)
            self.assertAlmostEqual(float(np.nanmedian(moving.depth_m[y, u])), 2., delta=.01)
            self.assertTrue(np.isnan(moving.depth_m[0, 0]))

    @unittest.skipIf(os.environ.get("ALAMIN_TEST_ISAAC") == "1", "runs in the MuJoCo environment")
    def test_mujoco(self):
        import mujoco as mj
        root = ET.fromstring('<mujoco><worldbody><body name="gimbal" mocap="true"/>'
                             '<geom name="rock" pos=".3 .1 2.1" size=".1 .1 .1" type="box"/>'
                             '</worldbody></mujoco>')
        add_mujoco_cameras(root, rig(), {"mount": "gimbal"})
        model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        data = mj.MjData(model)
        runtime = MujocoCameraAdapter(model, data, rig(), class_ids={"rock": 16})
        try:
            def set_mount(x):
                data.mocap_pos[0, 0] = x
            self.check_motion(runtime, set_mount)
        finally:
            runtime.close()

    @unittest.skipUnless(os.environ.get("ALAMIN_TEST_ISAAC") == "1", "requires headless Isaac Sim")
    def test_isaac(self):
        from isaacsim import SimulationApp
        app = SimulationApp({"headless": True, "multi_gpu": False})
        atexit.register(app.close)
        from pxr import UsdGeom, Gf
        import omni.usd
        import omni.replicator.core as rep
        from isaacsim.core.api import World
        from isaacsim.core.utils.semantics import add_update_semantics

        world = World(stage_units_in_meters=1.)
        stage = omni.usd.get_context().get_stage()
        mount = UsdGeom.Xform.Define(stage, "/World/Gimbal").AddTranslateOp()
        mount.Set(Gf.Vec3d(0.))
        cube = UsdGeom.Cube.Define(stage, "/World/Cube")
        cube.AddTranslateOp().Set(Gf.Vec3d(.3, .1, 2.1))
        cube.CreateSizeAttr(.2)
        add_update_semantics(cube.GetPrim(), "rock")
        rep.create.light(light_type="Dome", intensity=1500)
        parents = {"mount": "/World/Gimbal"}
        authored = add_usd_cameras(stage, rig(), parents)
        runtime = IsaacCameraAdapter(world, rig(), parents=parents, class_ids={"rock": 16})
        try:
            world.reset()
            self.check_motion(runtime, lambda x: mount.Set(Gf.Vec3d(x, 0, 0)))
        finally:
            runtime.close()
        self.assertTrue(all(camera.GetPrim().IsValid() for camera in authored.values()))


if __name__ == "__main__":
    unittest.main()
