"""Register north-up metric DEM cells with plan stations in ground US survey feet."""

import numpy as np

from sim_harness.camera_rig import CameraSpec
from ..agriculture import checked_path
from ..contracts import sha256, read_json, write_json
from .evidence import claim, inventory


def terrain(path, root):
    import rasterio
    from pyproj import CRS, Transformer

    cfg = read_json(path)
    if cfg["schema_version"] != 1 or cfg["elevation_unit"] != "m" or not cfg["vertical_datum"]:
        raise ValueError("Expected site v1, elevations in m and explicit vertical datum")
    dem = checked_path(path.parent, cfg["dem"])
    if sha256(dem) != cfg["dem_sha256"]:
        raise ValueError("DEM checksum mismatch")
    source = checked_path(path.parent, cfg["source"])
    plan = read_json(source)
    with rasterio.open(dem) as ds:
        crs = CRS.from_epsg(cfg["dem_epsg"])
        t = ds.transform
        if (
            ds.crs != crs
            or not crs.is_projected
            or crs.axis_info[0].unit_name != "metre"
            or t.a <= 0
            or t.e >= 0
            or t.b
            or t.d
            or ds.count != 1
            or ds.scales != (1.0,)
            or ds.offsets != (0.0,)
            or ds.units[0] not in (None, "m", "metre", "meter")
        ):
            raise ValueError("Expected matching projected CRS and north-up single-band metric DEM")
        raw = ds.read(1, masked=True)
        if min(raw.shape) < 2 or np.ma.is_masked(raw) or not np.isfinite(raw).all():
            raise ValueError("DEM has missing cells or insufficient coverage")
        origin = [
            (ds.bounds.left + ds.bounds.right) / 2,
            (ds.bounds.bottom + ds.bounds.top) / 2,
            float(np.median(raw.data)),
        ]
        half = np.array([(ds.width - 1) * t.a, (ds.height - 1) * -t.e]) / 2
    z = raw.data[::-1].astype(float) - origin[2]
    grid = CRS.from_epsg(cfg["plan_grid_epsg"])
    factor = float(cfg["ground_to_grid"])
    if not grid.is_projected or grid.axis_info[0].unit_name != "metre" or not 0 < factor < 2:
        raise ValueError("Expected a metric projected plan grid and positive ground-to-grid factor")
    project = Transformer.from_crs(grid, crs, always_xy=True)
    stations = {}
    for name, (north, east) in plan["coordinates"]["alignment_ne_ft"].items():
        # US survey foot is exactly 1200/3937 m. Project easting first.
        scale = factor * 1200 / 3937
        xy = np.asarray(project.transform(east * scale, north * scale)) - origin[:2]
        if not np.all(np.abs(xy) <= half):
            raise ValueError(f"Station {name} outside DEM cell centres. Check CRS, axis order and units")
        stations[name] = xy.tolist()
    if not stations:
        raise ValueError("No plan stations")
    frame = dict(
        axes="east, north, up", epsg=cfg["dem_epsg"], origin_m=origin, vertical_datum=cfg["vertical_datum"]
    )
    write_json(
        root / "registration.json",
        dict(
            frame=frame,
            stations_xy_m=stations,
            grid_factor=factor,
            plan_epsg=cfg["plan_grid_epsg"],
            pixel_to_grid=list(t)[:6],
        ),
    )
    ledger = inventory(
        "terrain",
        frame,
        {"site": path, "dem": dem, "plan": source},
        [
            claim("elevation_range", [float(raw.min()), float(raw.max())], "m", "measured", "dem"),
            claim("spacing_xy", [t.a, -t.e], "m", "sourced", "dem"),
            claim("plan_stations_ne", plan["coordinates"]["alignment_ne_ft"], "ftUS", "sourced", "plan"),
            claim("ground_to_grid", factor, "ratio", "sourced", "site"),
            claim("stations_xy", stations, "m", "derived", "plan"),
        ],
        [
            "Check horizontal and vertical registration against independent survey controls.",
            "Design stations carry no elevations. Bare earth omits bridge decks and structures.",
            "Measure surface friction and soil response before traction studies.",
        ],
    )
    ledger["project"] = plan.get("project")
    ledger["source_url"] = plan.get("terrain", {}).get("source_url")
    # Local inspection patch within the archive's 65.535 m depth range.
    camera = CameraSpec(
        "ground",
        512,
        384,
        400,
        400,
        255.5,
        191.5,
        position=(0, 0, float(z.max()) + 30),
        quaternion_wxyz=(0, 1, 0, 0),
    )
    return z, [-half, half], [], camera, ledger
