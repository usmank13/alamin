"""Run episodes: start the task's simulator, attach an arm, score, record, trace.

    <out>/<task>/<arm>/seed<seed>-<variant>-t<trial>/
        episode.json  result.json  sim-result.json  calls.jsonl  frames/
        reply.txt  trace/  runtime/ (the arm's Claude config dir and journal)

An episode whose `result.json` exists is skipped, so an interrupted matrix
resumes where it stopped. Episodes that failed for infrastructure or provider
reasons are run again (up to `retries`) and the failed attempt is kept beside it.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from . import protocol, record, spec as specs, trace

SRC = Path(__file__).resolve().parents[1]
# Taken before any arm is imported: alamin's scene_pipeline sets MUJOCO_GL on
# import, which a simulator started afterwards must not inherit.
BASE_ENV = dict(os.environ)
REPO = SRC.parent


def _oracle(run, model, spec, describe):
    return {"reply": protocol.request(run, "oracle")["reply"], "error": None, "stop_reason": None}


def _null(run, model, spec, describe):
    """Does nothing and claims the job is done: every task must fail this arm."""
    protocol.call_tool(run, protocol.REPORT_TOOL, {"outcome": "completed", "notes": "null agent"})
    return {"reply": "Done.", "error": None, "stop_reason": None}


def arms() -> dict:
    from functools import partial

    from .arms import node, stock

    switched = {name: partial(node.run, harness=value) for name, value in specs.harness_arms().items()}
    return {**switched, "node": node.run, "stock": node.stock, "stock-sdk": stock.run, "oracle": _oracle,
            "null": _null}


def _unsupported(run, model, spec, describe):
    return {"reply": None, "error": "this arm is not built for native rover tasks yet", "stop_reason": "unsupported"}


def launch(arm: str, describe: dict):
    """The arm's launcher for this task. A native rover task runs the node, full
    or stock, inside its whole stack; the other arms have nothing to call there."""
    if describe.get("native"):
        from .arms import native_rover

        from functools import partial

        switched = {name: partial(native_rover.run, harness=value) for name, value in specs.harness_arms().items()}
        return {**switched, "node": native_rover.run, "stock": native_rover.stock,
                "oracle": native_rover.oracle}.get(arm, _unsupported)
    return arms()[arm]


def run_dir(out: Path, spec, arm: str, seed: int, variant: str, trial: int) -> Path:
    return out / spec.id / arm / f"seed{seed}-{variant}-t{trial}"


def episode(spec, arm: str, seed: int, out: Path, *, model: str = "sonnet", variant: str = "default",
            trial: int = 0, gpu: int | None = None) -> dict:
    run = run_dir(out, spec, arm, seed, variant, trial)
    earlier = specs.earlier_visit(run) if specs.visits(arm) else None
    while earlier is not None and earlier.exists() and not (earlier / "result.json").exists():
        time.sleep(5)  # this visit starts from what the one before it stored
    run.mkdir(parents=True)
    repos = {"alamin": record.git_state(REPO), "rhizome": record.git_state(specs.rhizome_root())}
    record.save(run / "episode.json", record.episode(spec, seed, arm, model, variant, trial, repos))
    env = {**BASE_ENV, "PYTHONPATH": f"{SRC}:{BASE_ENV.get('PYTHONPATH', '')}".rstrip(":")}
    if gpu is not None:
        env["ISAAC_RENDER_GPU"] = str(gpu)
    wanted = spec.sim.get("arm_params") or []
    if wanted:  # what the arm decides about the task, e.g. the obstacle reflex (spec.arm_params)
        chosen = specs.arm_params(arm)
        record.save(run / "arm-params.json", {k: chosen[k] for k in wanted})
    started = time.time()
    with (run / "sim.log").open("w") as log:
        sim = subprocess.Popen([sys.executable, "-u", "-m", "agent_evals.sim", spec.id, str(seed), str(run), variant],
                               stdout=log, stderr=subprocess.STDOUT, env=env, cwd=run)
    arm_out = {"reply": None, "error": None, "stop_reason": None}
    sim_result = None
    try:
        deadline = time.time() + spec.sim.get("ready_s", 120)
        while not (run / protocol.SOCKET).exists():
            if sim.poll() is not None:
                raise RuntimeError("simulator exited during startup; see sim.log")
            if time.time() > deadline:
                raise TimeoutError("simulator did not come up; see sim.log")
            time.sleep(0.2)
        describe = protocol.request(run, "describe")
        (run / "mission.txt").write_text(describe["mission"] + "\n")
        arm_out = launch(arm, describe)(run, model, spec, describe)
        sim_result = protocol.request(run, "finish", reply=arm_out.get("reply") or "",
                                      stop_reason=arm_out.get("stop_reason"))
        if "error" in sim_result and "success" not in sim_result:
            raise RuntimeError("scoring failed: " + sim_result["error"])
        sim.wait(600)
    except Exception as e:
        sim_result = None
        arm_out = {**arm_out, "error": arm_out.get("error") or f"{type(e).__name__}: {e}",
                   "stop_reason": arm_out.get("stop_reason") or "infrastructure"}
    finally:
        if sim.poll() is None:
            sim.terminate()
            try:
                sim.wait(20)
            except subprocess.TimeoutExpired:
                sim.kill()
    calls = run / "calls.jsonl"
    tool_calls = sum(1 for _ in calls.open()) if calls.exists() else None
    result = record.result(run, sim_result, arm_out, time.time() - started, tool_calls)
    result["model_requested"] = model
    result["model_as_requested"] = record.model_matches(model, result["models_served"])
    journal = record.journal(run)
    if journal is not None:
        meta = {"task": spec.id, "family": spec.family, "tier": spec.tier, "seed": seed, "arm": arm,
                "variant": variant, "success": result["success"], "progress": result["progress"],
                "safety": result["safety"], "failure_class": result["failure_class"]}
        result["trace"] = trace.normalize(journal, run, meta)
        # Every tool call the main agent made, from its own journal. A native rover task
        # serves no tools (no calls.jsonl), so its tool_calls are these.
        result["metrics"]["agent_tool_calls"] = result["trace"]["tool_calls"]
        if result["metrics"]["tool_calls"] is None:
            result["metrics"]["tool_calls"] = result["trace"]["tool_calls"]
    record.save(run / "result.json", result)
    return result


def matrix(tasks, arm_names, out: Path, *, seeds: str = "dev", trials: int = 1, model: str = "sonnet",
           variant: str = "default", retries: int = 1, jobs: int = 1, gpus: list[int] | None = None,
           echo=print) -> list[dict]:
    """Run every (task, seed, trial, arm) not yet done, `jobs` at a time. Arms
    alternate within a case, so drift over a session falls on both."""
    from concurrent.futures import ThreadPoolExecutor

    cases = [(spec, seed, trial, arm) for spec in tasks for seed in spec.seed_list(seeds)
             for trial in range(trials) for arm in arm_names
             if not (run_dir(out, spec, arm, seed, variant, trial) / "result.json").exists()]

    def one(indexed):
        index, (spec, seed, trial, arm) = indexed
        run = run_dir(out, spec, arm, seed, variant, trial)
        gpu = gpus[index % len(gpus)] if gpus else None
        earlier = []  # attempts set aside before the one that counts: never a silent retry
        for attempt in range(retries + 1):
            if run.exists():  # a crashed or retried attempt is set aside, not overwritten
                aside = run.with_name(f"{run.name}.failed{int(time.time())}")
                shutil.move(run, aside)
                if earlier:
                    earlier[-1]["kept_at"] = aside.name
            result = episode(spec, arm, seed, out, model=model, variant=variant, trial=trial, gpu=gpu)
            if result["failure_class"] not in ("infrastructure", "provider"):
                break
            earlier.append({"failure_class": result["failure_class"],
                            "error": result["error"] or result["stop_reason"]})
        if result["failure_class"] in ("infrastructure", "provider"):
            earlier.pop()  # the last attempt is the result itself
        if earlier:
            result["earlier_attempts"] = earlier
            record.save(run / "result.json", result)
        m = result["metrics"]
        echo(f"{spec.id} {arm} seed={seed} t{trial}: success={result['success']} "
             f"progress={result['progress']} calls={m['model_calls']} usd={m['estimated_usd']} "
             f"sim={m['sim_time_s']}s wall={m['wall_s']}s"
             + (f" [{result['failure_class']}: {result['error'] or result['stop_reason']}]"
                if result["failure_class"] else "")
             + (f" [after {len(earlier)} failed attempt(s): {earlier[0]['error']}]" if earlier else ""))
        return result

    with ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        return list(pool.map(one, enumerate(cases)))
