import xml.etree.ElementTree as ET
import pytest
import numpy as np
from sim_harness.vehicles import resolve, catalog


def test_vehicle_profiles_share_calibration():
    pytest.importorskip("pxr.Usd")
    from pxr import Usd, UsdGeom

    truck = resolve("haul_tipper", "mujoco")
    isaac = resolve("haul_tipper", "isaac")
    assert truck.rig == isaac.rig
    assert truck.binding["asset"] == isaac.binding["asset"]
    mj = ET.fromstring('<mujoco><worldbody><body name="truck"/></worldbody></mujoco>')
    truck.author_cameras(mj, {"chassis": "truck"})
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.Xform.Define(stage, "/Truck")
    isaac.author_cameras(stage, {"chassis": "/Truck"})
    assert len(mj.findall(".//camera")) == len(truck.rig.cameras) == 5
    for cam in truck.rig.cameras:
        source = mj.find(f".//camera[@name='{cam.name}']")
        dest = next(
            p
            for p in stage.Traverse()
            if p.GetCustomDataByKey("alaminCameraName") == cam.name
        )
        assert np.allclose(
            np.fromstring(source.get("pos"), sep=" "),
            np.array(UsdGeom.Xformable(dest).GetLocalTransformation())[3, :3],
        )


def test_external_vehicle_can_select_backend_asset(tmp_path, monkeypatch):
    import json

    monkeypatch.setenv("ALAMIN_VEHICLE_PATH", str(tmp_path))
    spec = {
        "id": "test_tipper",
        "asset": "truck.xml",
        "backends": {
            "mujoco": {"adapter": "mjcf"},
            "isaac": {"asset": "truck.usd", "adapter": "usd"},
        },
    }
    (tmp_path / "example.json").write_text(json.dumps(spec))
    assert resolve("test_tipper", "isaac").binding["asset"] == "truck.usd"
    assert resolve("test_tipper", "mujoco").binding["asset"] == "truck.xml"
    assert "element_gen3" in catalog()
    with pytest.raises(ValueError):
        resolve("test_tipper", "missing")
