"""Use the same portable field bundle for standalone replay and robot composition."""

from dataclasses import asdict
from pathlib import Path
import tempfile

import numpy as np

from sim_harness.camera_rig import CameraRig
from sim_harness.manifest import RuntimeManifest
from ..contracts import sha256, write_json


def check_geometry(output, z, bounds):
    """Compare *reloaded* collision surface samples against local source heights."""
    import mujoco
    from pxr import Usd, UsdGeom, UsdPhysics
    from sim_harness.scene import load_scene

    model, data = load_scene(RuntimeManifest.load(output / "mujoco.json").stage)
    mujoco.mj_forward(model, data)
    stage = Usd.Stage.Open(str(RuntimeManifest.load(output / "isaac.json").stage))
    mesh = UsdGeom.Mesh.Get(stage, "/World/Terrain")
    if (
        not mesh.GetPrim().HasAPI(UsdPhysics.CollisionAPI)
        or UsdGeom.GetStageMetersPerUnit(stage) != 1
        or UsdGeom.GetStageUpAxis(stage) != "Z"
    ):
        raise ValueError("Invalid USD terrain frame or collision")
    points = np.asarray(mesh.GetPointsAttr().Get()).reshape(*z.shape, 3)
    ny, nx = z.shape
    x, y = np.meshgrid(np.linspace(*bounds[:, 0], nx), np.linspace(*bounds[:, 1], ny))
    usd_error = np.max(np.abs(points - np.stack([x, y, z], axis=-1)))
    top = float(z.max()) + 1
    errors = []

    # Sample interior vertices to avoid grazing the outer walls of the heightfield.
    def indices(n):
        return np.unique(np.linspace(1, n - 2, 9, dtype=int)) if n > 2 else [0]

    for j in indices(ny):
        for i in indices(nx):
            geom = np.array([-1], dtype=np.int32)
            distance = mujoco.mj_ray(
                model,
                data,
                np.array([x[j, i], y[j, i], top]),
                np.array([0.0, 0.0, -1.0]),
                np.array([1, 0, 0, 0, 0, 0], np.uint8),
                1,
                -1,
                geom,
            )
            if distance < 0 or geom[0] != model.geom("terrain").id:
                raise ValueError("No ground at source sample")
            errors.append(abs(top - distance - z[j, i]))
    tolerance = 0.0001
    report = dict(
        scope="geometry_export_only",
        mujoco_rays=len(errors),
        usd_vertices=z.size,
        mujoco_max_error_m=float(max(errors)),
        usd_max_error_m=float(usd_error),
        tolerance_m=tolerance,
        passed=bool(max(*errors, usd_error) <= tolerance),
    )
    if (output / "bundle/plant.npz").exists():
        with np.load(output / "bundle/plant.npz") as plant:
            expected = plant["vertices"]
        geom = data.geom("plant_0")
        mj = model.mesh_vert[: len(expected)] @ geom.xmat.reshape(3, 3).T + geom.xpos
        shape = UsdGeom.Mesh.Get(stage, "/World/Field/i0_plant/mesh_0")
        usd = np.asarray(shape.GetPointsAttr().Get())
        error = float(max(np.max(np.abs(mj - expected)), np.max(np.abs(usd - expected))))
        report.update(
            plant_vertices=len(expected),
            plant_max_error_m=error,
            passed=report["passed"] and error <= tolerance,
        )
    return report


def export(output, root, camera):
    import mujoco
    from sim_harness.camera_backends import add_usd_cameras
    from sim_harness.export import export_mujoco
    from ..agriculture import compile_environment, load_bundle
    from ..inicio_usd import author_environment

    bundle = load_bundle(root)
    rig = CameraRig((camera,))
    spec, _ = compile_environment(bundle, root, rig=rig)
    model = spec.compile()
    export_mujoco(spec, mujoco.MjData(model), output / "scene.mjz")
    stage, _ = author_environment(output, root, bundle, model.opt.timestep, model.geom("terrain").friction[0])
    add_usd_cameras(stage, rig)
    stage.GetRootLayer().Save()
    common = dict(schema_version=1, timestep_s=model.opt.timestep, rig=asdict(rig))
    write_json(
        output / "mujoco.json",
        dict(
            common, engine="mujoco", stage="scene.mjz", render=bundle["input_config"]["simulation"]["render"]
        ),
    )
    write_json(
        output / "isaac.json",
        dict(common, engine="isaac", stage="scene.usdc", render={"app": {"fast_shutdown": True}}),
    )


def build(adapter, source, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        work = Path(temp) / "scene"
        root = work / "bundle"
        root.mkdir(parents=True)
        z, bounds, instances, camera, ledger = adapter(Path(source), root)
        bounds = np.asarray(bounds)
        np.savez_compressed(root / "terrain.npz", elevation_m=z)
        write_json(
            root / "bundle.json",
            dict(
                schema_version=1,
                kind="inicio_sim_bundle",
                units="metres",
                up_axis="Z",
                terrain=dict(file="terrain.npz", bounds_m=bounds.tolist()),
                instances=instances,
                rows=[],
                class_names={"0": "ground", "2": "crop", "4": "robot"},
                input_config={"simulation": {"render": {"double_sided": bool(instances)}}},
                sha256={p.name: sha256(p) for p in sorted(root.iterdir())},
                provenance=ledger,
                limitations=ledger["unresolved"],
            ),
        )
        export(work, root, camera)
        report = check_geometry(work, z, bounds)
        write_json(work / "validation.json", report)
        artifacts = {str(p.relative_to(work)): sha256(p) for p in sorted(work.rglob("*")) if p.is_file()}
        write_json(
            work / "evidence.json",
            dict(ledger, artifacts=artifacts, checks=[report], passed=report["passed"]),
        )
        work.rename(output)
    return dict(report, output=str(output), model=ledger["scope"])


def validate(path):
    from ..agriculture import load_bundle, terrain_data
    from .evidence import inspect

    inspect(path)
    root = path / "bundle"
    return check_geometry(path, *terrain_data(load_bundle(root), root))
