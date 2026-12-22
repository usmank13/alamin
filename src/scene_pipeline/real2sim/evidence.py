"""A common, per-model inventory. Never pool unrelated studies or infer accuracy."""

from pathlib import Path

from ..contracts import canonical, read_json, sha256


def claim(name, value, unit, basis, source, *, uncertainty=None):
    if basis not in {
        "measured",
        "sourced",
        "quoted",
        "fitted",
        "default",
        "analytic",
        "simulated",
        "assumed",
        "derived",
        "estimated",
    }:
        raise ValueError(f"Unknown evidence basis {basis}")
    return dict(property=name, value=value, unit=unit, basis=basis, source=source, uncertainty=uncertainty)


def inventory(scope, frame, inputs, claims, gaps):
    record = dict(
        schema_version=1,
        scope=scope,
        frame=frame,
        sources={key: dict(file=path.name, sha256=sha256(path)) for key, path in inputs.items()},
        claims=claims,
        unresolved=gaps,
    )
    for entry in claims:
        if entry["source"] not in inputs:
            raise ValueError(f"Unknown source {entry['source']}")
    canonical(record)  # Reject nonfinite values even in nested matrices or metadata.
    return record


def inspect(path):
    """Read a reconstruction or adapt an existing Alamin output without modifying it."""
    path = Path(path)
    if path.is_file():
        report = read_json(path)
        if report.get("scope") != "single_joint_response":
            raise ValueError("Expected a single_joint_response report or scene directory")
        return inventory(
            report["scope"],
            report["joint"],
            {"report": path},
            [
                claim("reference", report["source"], "description", report["kind"], "report"),
                claim("position_rmse", report["rmse_rad"], "rad", "derived", "report"),
                claim("max_abs_error", report["max_abs_error_rad"], "rad", "derived", "report"),
            ],
            ["Other joints, coupled motion and contact response remain untested."],
        ) | {"passed": report["passed"], "reference_sha256": report["reference_sha256"]}
    if (path / "evidence.json").exists():
        record = read_json(path / "evidence.json")
        required = {
            "bundle/bundle.json",
            "mujoco.json",
            "isaac.json",
            "scene.mjz",
            "scene.usdc",
            "validation.json",
        }
        if record["schema_version"] != 1 or not required.issubset(record.get("artifacts", {})):
            raise ValueError("Expected reconstruction evidence v1")
        for key, expected in record["artifacts"].items():
            target = (path / key).resolve()
            if not target.is_relative_to(path.resolve()) or sha256(target) != expected:
                raise ValueError(f"Reconstruction artifact changed: {key}")
        bundled = read_json(path / "bundle/bundle.json")
        if (
            any(record.get(k) != v for k, v in bundled["provenance"].items())
            or record["checks"] != [read_json(path / "validation.json")]
            or record["passed"] != record["checks"][0]["passed"]
        ):
            raise ValueError("Evidence disagrees with bundled provenance or validation")
        return record
    if (path / "reconstruction.json").exists():
        source = path / "reconstruction.json"
        report = read_json(source)
        scale = report["scale"]
        return inventory(
            "floorplan",
            "local XY",
            {"plan": path / "reference.json", "report": source},
            [
                claim(
                    "metres_per_svg_unit",
                    scale["metres_per_svg_unit"],
                    "m/unit",
                    "quoted" if scale["kind"] == "user_supplied_scale" else "assumed",
                    "report",
                ),
                claim(
                    "floor_boundary_error", report["floor"]["boundary_hausdorff_m"], "m", "derived", "report"
                ),
            ],
            ["Verify scale independently and measure heights."],
        ) | {"passed": report["passed"]}
    if (path / "robot_profile.json").exists():
        source = path / "robot_profile.json"
        profile = read_json(source)
        prov = profile["provenance"]
        claims = [claim("geometry", prov["geometry"], "description", "sourced", "profile")]
        if "track_width_m" in profile:
            claims.append(claim("track_width", profile["track_width_m"], "m", "sourced", "profile"))
        for wheel in profile.get("wheels", []):
            claims.append(claim(wheel["id"] + ".radius", wheel["radius_m"], "m", "sourced", "profile"))
        if "dynamics" in prov:
            claims.append(claim("dynamics", prov["dynamics"], "description", "estimated", "profile"))
        record = inventory(
            "robot",
            "chassis",
            {"profile": source},
            claims,
            ["Check installed geometry, optics and dynamics on hardware."],
        )
        record["provenance"] = prov
        if (path / "bundle/bundle.json").is_file():
            from ..agriculture import load_bundle

            record["environment"] = load_bundle(path / "bundle")["provenance"]
        return record
    if (path / "dimension_sources.json").exists():
        inputs = {"dimensions": path / "dimension_sources.json", "program": path / "program.json"}
        records = read_json(inputs["dimensions"])
        claims = []
        for item in read_json(inputs["program"])["objects"]:
            record = records.get(item["id"], {})
            for axis, value in zip("wdh", item.get("dimensions_m", [])):
                basis = "estimated"
                if axis in record.get("defaulted_axes", []):
                    basis = "default"
                elif record.get("basis") == "user_quoted" or axis in record.get("quoted_axes", []):
                    basis = "quoted"
                elif record.get("basis") == "sourced" or axis in record.get("sourced_axes", []):
                    basis = "sourced"
                claims.append(
                    claim(f"{item['id']}.{axis}", value, "m", basis, "dimensions" if record else "program")
                )
        return inventory(
            "explicit_dimensions",
            "object width/depth/height",
            inputs,
            claims,
            ["Only explicit program dimensions are listed. Check catalog defaults and placed sizes."],
        )
    raise ValueError("Expected a reconstruction, generated scene, robot scene or joint report")
