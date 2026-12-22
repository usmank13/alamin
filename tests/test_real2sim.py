"""Portable evidence contracts. No research checkout, private frames or Isaac required."""

from pathlib import Path
import shutil

import numpy as np
import pytest

from scene_pipeline.cli import main
from scene_pipeline.contracts import read_json, write_json
from scene_pipeline.real2sim.evidence import inspect

SITE = Path(__file__).resolve().parents[1] / "examples/cane-creek"


def test_cane_creek_registration_and_reload(tmp_path):
    pytest.importorskip("pxr")
    pytest.importorskip("pyproj")
    rasterio = pytest.importorskip("rasterio")
    scene = tmp_path / "site"
    assert main(["real2sim", "terrain", str(SITE / "site.json"), "--output", str(scene)]) == 0
    assert main(["validate", str(scene)]) == 0
    assert main(["inspect", str(scene), "--no-open"]) == 0
    assert "100+00.00 begin" in (scene / "index.html").read_text()
    record = inspect(scene)
    assert record["checks"][0]["usd_vertices"] == 240000
    assert record["checks"][0]["mujoco_rays"] == 81
    root = scene / "bundle"
    registration = read_json(root / "registration.json")
    assert len(registration["stations_xy_m"]) == 6
    np.testing.assert_allclose(
        registration["stations_xy_m"]["100+00.00 begin"], [-214.739, 88.827], atol=0.001
    )
    with rasterio.open(SITE / read_json(SITE / "site.json")["dem"]) as ds:
        raw = ds.read(1)
    with np.load(root / "terrain.npz") as data:
        np.testing.assert_allclose(data["elevation_m"] + record["frame"]["origin_m"][2], raw[::-1])
    assert read_json(root / "bundle.json")["terrain"]["bounds_m"] == [[-299.5, -199.5], [299.5, 199.5]]
    (root / "terrain.npz").write_bytes(b"changed")
    assert main(["validate", str(scene)]) == 2


@pytest.mark.parametrize(
    "field,value",
    [("dem_epsg", 4326), ("dem_sha256", "bad"), ("elevation_unit", "ft"), ("ground_to_grid", 0.9)],
)
def test_refuse_wrong_registration(tmp_path, field, value):
    pytest.importorskip("rasterio")
    pytest.importorskip("pyproj")
    shutil.copytree(SITE, tmp_path / "source")
    site = tmp_path / "source/site.json"
    write_json(site, {**read_json(site), field: value})
    dest = tmp_path / "out"
    assert main(["real2sim", "terrain", str(site), "--output", str(dest)]) == 2
    assert not dest.exists()


@pytest.fixture
def fit(tmp_path):
    pytest.importorskip("pxr")
    src = tmp_path / "plant001"
    src.mkdir()
    # Down-facing blade, plus a stem to give the mesh volume.
    (src / "flex.obj").write_text(
        "# Fitted Inicio asset in mm. Z is up.\n"
        "v -60 -60 80\nv 0 60 80\nv 60 -60 80\nv -60 -60 0\n"
        "o blade\nf 1 2 3\no stem\nf 1 4 2\n"
    )
    write_json(src / "flex.json", dict(i=1, level=0))
    k = [[500, 0, 255.5], [0, 500, 223.5], [0, 0, 1]]
    p = np.diag([1.0, -1, -1, 1])
    p[2, 3] = 400
    write_json(
        src / "camera.json",
        dict(K=k, P=p.tolist(), local_to_original=np.eye(4).tolist(), scores={"flex": [0, 1]}),
    )
    return src / "flex.obj", np.array(k), p


def test_plant_calibration_reload_and_score(tmp_path, fit):
    from sim_harness.runtime import main as simulate
    from scene_pipeline.sensor_archive import read_camera_frame

    source, k, p = fit
    scene, archive = tmp_path / "plant", tmp_path / "capture"
    assert main(["real2sim", "plant", str(source), "--output", str(scene)]) == 0
    assert main(["validate", str(scene)]) == 0
    assert main(["preview", str(scene)]) == 0
    assert (scene / "preview.png").is_file()
    assert "scores" not in read_json(scene / "bundle/camera.json")
    assert inspect(scene)["checks"][0]["plant_vertices"] == 4
    simulate([str(scene / "mujoco.json"), "--seconds", ".01", "--archive", str(archive)])
    frame = read_camera_frame(archive, "query", 0)
    assert frame.depth_m[224, 256] == pytest.approx(0.32, abs=0.001)
    assert frame.depth_m[0, 0] == pytest.approx(0.4, abs=0.001)
    assert frame.world_from_optical[2, 3] == pytest.approx(0.4)
    reference = tmp_path / "ref.npz"
    args = ["real2sim", "score", str(scene), str(archive), "--tolerance-mm", "5"]
    ref_args = args + ["--reference", str(reference)]
    np.savez(reference, K=k, world_from_optical=frame.world_from_optical, depth_m=frame.depth_m + 0.01)
    assert main(ref_args) == 1
    np.savez(reference, K=k, world_from_optical=np.eye(4), depth_m=frame.depth_m)
    assert main(ref_args) == 2
    study = tmp_path / "study"
    write_json(study / "results/test_assets/review_map.json", [dict(key="plant001", src="sample")])
    (study / "data/real").mkdir(parents=True)
    z = np.zeros((4, 448, 512), np.uint8)
    seg = np.zeros_like(z)
    seg[3, 210:238, 242:270] = 2
    z[3] = 80
    z[3, 210, 242] = 255
    np.savez(study / "data/real/sample.npz", K=[k] * 4, P=[p] * 4, z=z, seg=seg)
    report = tmp_path / "scores.json"
    assert main(args + ["--study", str(study), "--report", str(report)]) == 0
    assert read_json(report)["samples"] == 48
    assert read_json(report)["score_mm"] < 0.01
    meta = archive / "manifest.json"
    write_json(meta, dict(read_json(meta), stage_sha256="other"))
    assert main(ref_args) == 2


def test_views_are_separate_from_holdout(tmp_path, fit):
    source, k, p = fit
    views, dest = tmp_path / "input.npz", tmp_path / "scene"
    np.savez(views, K=[k] * 3, P=[p] * 3, z=np.full((2, 448, 512), 80, np.uint8))
    args = ["real2sim", "plant", str(source), "--output", str(dest), "--views", str(views)]
    assert main(args) == 2
    assert main(args + ["--kind", "simulated"]) == 0
    record = inspect(dest)
    assert record["query"] == "third"
    assert record["claims"][-1]["basis"] == "simulated"
    assert not list(dest.rglob("input.npz"))


def test_depth_errors():
    from scene_pipeline.real2sim.score import depth_errors

    z = np.ones((5, 5))
    with pytest.raises(ValueError, match="Insufficient"):
        depth_errors(z[:4], z[:4])
    with pytest.raises(ValueError, match="Missing"):
        depth_errors(z, z * np.nan)
    errors = depth_errors(z, z + 0.3, cap_mm=50)
    assert errors["score_mm"] == 50
    assert errors["mae_mm"] == pytest.approx(300)


def test_inventory_keeps_sources_separate(tmp_path):
    write_json(tmp_path / "program.json", {"objects": [dict(id="drawer", dimensions_m=[1, 2, 3])]})
    write_json(
        tmp_path / "dimension_sources.json",
        {
            "drawer": dict(
                basis="user_quoted_and_sourced", quoted_axes=["w"], sourced_axes=["d"], defaulted_axes=["h"]
            )
        },
    )
    assert [c["basis"] for c in inspect(tmp_path)["claims"]] == ["quoted", "sourced", "default"]
    write_json(
        tmp_path / "robot_profile.json",
        dict(provenance=dict(geometry="CAD", dynamics="prototype"), wheels=[dict(id="left", radius_m=0.2)]),
    )
    assert inspect(tmp_path)["claims"][-1]["basis"] == "estimated"
    path = tmp_path / "response.json"
    write_json(
        path,
        dict(
            scope="single_joint_response",
            joint="shaft",
            source="calculation",
            kind="analytic",
            rmse_rad=0.1,
            max_abs_error_rad=0.2,
            reference_sha256="a" * 64,
            passed=False,
        ),
    )
    assert inspect(path)["claims"][0]["basis"] == "analytic"
    assert main(["real2sim", "evidence", str(path)]) == 1
