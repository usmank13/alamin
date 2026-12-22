"""Local tools, no model access or private dataset dependency at import time."""

from pathlib import Path

from ..contracts import PipelineError, write_json


def add_commands(sub):
    group = sub.add_parser("real2sim", help="Build and audit measurement-grounded models")
    commands = group.add_subparsers(dest="action", required=True)
    for name, desc in [
        ("terrain", "Site descriptor with DEM and plan coordinates"),
        ("plant", "Curved Inicio OBJ, adjacent fit JSON and camera.json"),
    ]:
        p = commands.add_parser(name, help=desc)
        p.add_argument("source", type=Path)
        p.add_argument("--output", type=Path, required=True)
        if name == "plant":
            p.add_argument(
                "--views", type=Path, help="Portable plant_fit.py input NPZ instead of camera.json"
            )
            p.add_argument("--kind", choices=("measured", "simulated"), help="Origin of --views")
    p = commands.add_parser("evidence", help="Inspect a scene directory or joint response report")
    p.add_argument("source", type=Path)
    p = commands.add_parser("score", help="Compare static capture with independent registered depth")
    p.add_argument("scene", type=Path)
    p.add_argument("archive", type=Path)
    ref = p.add_mutually_exclusive_group(required=True)
    ref.add_argument("--study", type=Path, help="Cauliflower study root with fourth-view observations")
    ref.add_argument("--reference", type=Path, help="NPZ with K, world_from_optical and depth_m")
    p.add_argument(
        "--tolerance-mm",
        type=float,
        required=True,
        help="Maximum mean absolute axial error (study uses 50 mm cap)",
    )
    p.add_argument("--report", type=Path)


def run_command(args):
    try:
        if args.action == "evidence":
            from .evidence import inspect

            return inspect(args.source)
        if args.action == "score":
            from .score import score

            result = score(
                args.scene, args.archive, args.tolerance_mm, study=args.study, reference=args.reference
            )
            if args.report:
                if args.report.exists():
                    raise FileExistsError(args.report)
                write_json(args.report, result)
            return result
        from .build import build

        if args.action == "terrain":
            from .terrain import terrain

            return build(terrain, args.source, args.output)
        from .plant import plant
        from functools import partial

        if bool(args.views) != bool(args.kind):
            raise ValueError("Supply --views and --kind together")
        return build(partial(plant, views=args.views, kind=args.kind), args.source, args.output)
    except ImportError as exc:
        raise PipelineError("DEPENDENCY", f"Install the real2sim extra ({exc})") from exc
    except (KeyError, IndexError, AttributeError, TypeError, OverflowError, StopIteration) as exc:
        raise PipelineError("REAL2SIM_INPUT", f"Invalid or incomplete {args.action} input ({exc})") from exc
