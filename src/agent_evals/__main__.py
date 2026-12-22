"""`python -m agent_evals run|report|tasks` — see docs/agent_evals.md."""

import argparse
from pathlib import Path

from . import report, runner, spec


def main() -> None:
    parser = argparse.ArgumentParser(prog="agent_evals", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run a matrix of episodes (resumes if OUT has results)")
    run.add_argument("out", type=Path)
    run.add_argument("--suite", default="all", help="suite name, 'all', or comma-separated task ids")
    run.add_argument("--arms", default="node,stock", help="node, stock, stock-sdk, oracle, null")
    run.add_argument("--seeds", default="dev", help="dev, heldout, practice, or comma-separated seeds")
    run.add_argument("--trials", type=int, default=1)
    run.add_argument("--model", default="sonnet", help="alias (opus, sonnet) or model id, for every arm")
    run.add_argument("--variant", default="default", choices=["default", "vague", "specific"])
    run.add_argument("--retries", type=int, default=1, help="reruns after an infrastructure or provider failure")
    run.add_argument("--jobs", type=int, default=1, help="episodes to run at once")
    run.add_argument("--gpus", default="", help="comma-separated render GPUs to spread episodes over")
    rep = sub.add_parser("report", help="aggregate OUT into report.json and report.md")
    rep.add_argument("out", type=Path)
    rep.add_argument("--include-scaffold", action="store_true")
    sub.add_parser("tasks", help="list the tasks")
    args = parser.parse_args()
    if args.command == "tasks":
        for t in spec.all_tasks():
            print(f"{t.id:28} {t.family:12} tier {t.tier}  {t.backend:8} {t.status}")
    elif args.command == "run":
        runner.matrix(spec.suite(args.suite), args.arms.split(","), args.out.resolve(), seeds=args.seeds,
                      trials=args.trials, model=args.model, variant=args.variant, retries=args.retries,
                      jobs=args.jobs, gpus=[int(g) for g in args.gpus.split(",") if g] or None)
        print(report.markdown(report.write(args.out.resolve(), include_scaffold=True)))
    else:
        print(report.markdown(report.write(args.out.resolve(), args.include_scaffold)))


if __name__ == "__main__":
    main()
