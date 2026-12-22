"""Aggregate a results directory into `report.json` and `report.md`.

Rates are over scored episodes only: infrastructure and provider failures are
counted beside them, not in them. Intervals are Wilson (per task and arm) and a
bootstrap over tasks (per family and overall), since the task is the unit that
was sampled. The node-versus-stock comparison is paired on (task, seed, variant, trial).

Practice seeds are where an agent's memory is written, so episodes on them are
never part of the headline tables: they are listed in a section of their own.
"""

from __future__ import annotations

import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path

from . import record
from . import spec as specs

EXCLUDED = ("infrastructure", "provider")


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    if n == 0:
        return None
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (round(max(0.0, centre - half), 3), round(min(1.0, centre + half), 3))


def bootstrap(per_task: list[float], draws: int = 2000, seed: int = 0) -> tuple[float, float] | None:
    """95% interval of the mean of per-task rates, resampling tasks."""
    if len(per_task) < 2:
        return None
    rng = random.Random(seed)
    means = sorted(statistics.fmean(rng.choices(per_task, k=len(per_task))) for _ in range(draws))
    return (round(means[int(0.025 * draws)], 3), round(means[int(0.975 * draws)], 3))


def load(out: Path) -> list[dict]:
    rows = []
    for path in sorted(out.glob("*/*/*/result.json")):
        if ".failed" in path.parent.name:
            continue
        rows.append({**json.loads((path.parent / "episode.json").read_text()),
                     **json.loads(path.read_text()), "run": str(path.parent.relative_to(out))})
    return rows


def _median(values):
    values = [v for v in values if v is not None]
    return round(statistics.median(values), 4) if values else None


def _calls(row: dict, out: Path | None, key: str) -> dict | None:
    """Per-call token spread of one episode: as recorded, or read again from the
    run's journal for results written before it was recorded."""
    found = row["metrics"].get(key)
    if found is None and out is not None and key not in row["metrics"]:
        found = record.usage(out / row["run"]).get(key)
    return found


def usage_cell(scored: list[dict], out: Path | None = None) -> dict:
    """Cache use and tokens per model call over the scored episodes of a cell.
    The cache hit rate is a ratio of sums, so long episodes weigh as they cost."""
    tokens = [r["metrics"]["tokens"] for r in scored if None not in (r["metrics"].get("tokens") or {None: None}).values()]
    total = {k: sum(t[k] for t in tokens) for k in record.TOKEN_FIELDS} if tokens else {}
    per_call = [c for c in (_calls(r, out, "tokens_per_call") for r in scored) if c]
    context = [c for c in (_calls(r, out, "context_tokens_per_call") for r in scored) if c]
    calls = sum(c["n"] for c in per_call)
    return {
        "cache_hit_rate": record.cache_hit_rate(total) if total else None,
        "tokens_per_call_mean": round(sum(c["mean"] * c["n"] for c in per_call) / calls, 1) if calls else None,
        # The median episode's 90th percentile: a typical run's heavy call, not the worst run's.
        "tokens_per_call_p90": _median(c["p90"] for c in per_call),
        "context_tokens_per_call_mean": round(sum(c["mean"] * c["n"] for c in context) / sum(c["n"] for c in context), 1)
        if context else None,
        "context_tokens_per_call_p90": _median(c["p90"] for c in context),
        # Median over episodes of the mean tokens per leg; None unless the arm ran a session per leg.
        "tokens_per_leg": _median((r["metrics"].get("tokens_per_leg") or {}).get("mean") for r in scored),
        "legs": _median(r["metrics"].get("sessions") for r in scored),
    }


def _dig(data, dotted: str):
    for part in dotted.split("."):
        data = data.get(part) if isinstance(data, dict) else None
    return data if isinstance(data, (int, float)) and not isinstance(data, bool) else None


def measures(scored: list[dict]) -> dict:
    """The task's own graded measures (its `measures:`), over the episodes that have a value:
    what separates arms on a task every arm passes."""
    try:
        wanted = specs.load(scored[0]["task"]).measures if scored else {}
    except (OSError, ValueError, KeyError):
        return {}
    out = {}
    for label, key in wanted.items():
        values = sorted(v for v in (_dig(r.get("task_result") or {}, key) for r in scored) if v is not None)
        if values:
            out[label] = {"median": round(statistics.median(values), 3), "min": round(values[0], 3),
                          "max": round(values[-1], 3), "n": len(values)}
    return out


def cell(rows: list[dict], out: Path | None = None) -> dict:
    scored = [r for r in rows if r["failure_class"] not in EXCLUDED]
    wins = sum(r["success"] for r in scored)
    claims = [r for r in scored if r["claimed_success"] is not None]
    metric = lambda key: _median(r["metrics"][key] for r in scored)
    return {
        "episodes": len(rows), "scored": len(scored), "successes": wins,
        "success_rate": round(wins / len(scored), 3) if scored else None,
        "success_ci95": wilson(wins, len(scored)),
        "mean_progress": round(statistics.fmean(r["progress"] or 0 for r in scored), 3) if scored else None,
        "safety_events": sum(r["safety_events"] for r in scored),
        "claimed_done_but_failed": sum(1 for r in claims if r["claimed_success"] and not r["success"]),
        "claims": len(claims),
        "failures": {k: sum(1 for r in rows if r["failure_class"] == k)
                     for k in ("policy", "eval_artifact", "infrastructure", "provider")},
        "median": {"usd": metric("estimated_usd"), "total_tokens": metric("total_tokens"),
                   "model_calls": metric("model_calls"), "tool_calls": metric("tool_calls"),
                   "primitive_actions": metric("primitive_actions"), "sim_time_s": metric("sim_time_s"),
                   "wall_s": metric("wall_s"), "reasoning_s": metric("reasoning_s"),
                   "executing_s": metric("executing_s"), "acting_share": acting_share(scored)},
        "total_usd": round(sum(r["metrics"]["estimated_usd"] or 0 for r in rows), 3),
        "usage": usage_cell(scored, out),
        "measures": measures(scored),
        "splits": sorted({r.get("split", "adhoc") for r in rows}),
        "models_served": sorted({m for r in rows for m in r.get("models_served") or []}),
        "served_other_than_requested": sum(1 for r in rows if r.get("model_as_requested") is False),
    }


def build(out: Path, include_scaffold: bool = False) -> dict:
    everything = [r for r in load(out) if include_scaffold or r.get("status") != "scaffold"]
    counts = defaultdict(int)
    for r in everything:
        counts[r.get("split", "adhoc")] += 1

    def table(selected):
        by = defaultdict(list)
        for r in selected:
            by[(r["task"], r["arm"])].append(r)
        return {f"{task}/{arm}": {"task": task, "arm": arm, "family": rs[0]["family"], "tier": rs[0]["tier"],
                                  **cell(rs, out)} for (task, arm), rs in sorted(by.items())}

    # Never average tuning and held-out episodes, even when resuming in one directory.
    primary = next((s for s in ("heldout", "dev", "adhoc") if counts.get(s)), None)
    rows = [r for r in everything if r.get("split", "adhoc") == primary]
    diagnostics = {s: table([r for r in everything if r.get("split", "adhoc") == s])
                   for s in sorted(counts) if s not in (primary, "practice")}
    tasks = table(rows)
    practice = table([r for r in everything if r.get("split") == "practice"])
    arms = sorted({r["arm"] for r in rows})
    groups = {}
    for arm in arms:
        for family in ["overall"] + sorted({r["family"] for r in rows}):
            rates = [t["success_rate"] for t in tasks.values()
                     if t["arm"] == arm and t["success_rate"] is not None
                     and (family == "overall" or t["family"] == family)]
            if rates:
                groups[f"{family}/{arm}"] = {"family": family, "arm": arm, "tasks": len(rates),
                                              "mean_task_success": round(statistics.fmean(rates), 3),
                                              "ci95_over_tasks": bootstrap(rates)}
    paired = {}
    if {"node", "stock"} <= set(arms):
        key = lambda r: (r["task"], r["seed"], r["variant"], r["trial"])
        scored = lambda arm: {key(r): r for r in rows if r["arm"] == arm and r["failure_class"] not in EXCLUDED}
        node, stock = scored("node"), scored("stock")
        both = sorted(set(node) & set(stock))
        paired = {
            "pairs": len(both),
            "node_only": sum(node[k]["success"] and not stock[k]["success"] for k in both),
            "stock_only": sum(stock[k]["success"] and not node[k]["success"] for k in both),
            "both": sum(node[k]["success"] and stock[k]["success"] for k in both),
            "neither": sum(not node[k]["success"] and not stock[k]["success"] for k in both),
            "mean_progress_difference_node_minus_stock": round(statistics.fmean(
                (node[k]["progress"] or 0) - (stock[k]["progress"] or 0) for k in both), 3) if both else None,
        }
    # Every other arm against stock on the same cases: what one harness addition changes.
    against = {}
    if "stock" in arms:
        key = lambda r: (r["task"], r["seed"], r["variant"], r["trial"])
        scored = lambda arm: {key(r): r for r in rows if r["arm"] == arm and r["failure_class"] not in EXCLUDED}
        base = scored("stock")
        for arm in arms:
            mine = scored(arm)
            both = sorted(set(mine) & set(base))
            if arm == "stock" or not both:
                continue

            def ratio(name):
                pairs = [(mine[k]["metrics"].get(name), base[k]["metrics"].get(name)) for k in both]
                pairs = [(a, b) for a, b in pairs if a is not None and b]
                return round(statistics.median(a / b for a, b in pairs), 2) if pairs else None

            against[arm] = {
                "pairs": len(both),
                "arm_only": sum(mine[k]["success"] and not base[k]["success"] for k in both),
                "stock_only": sum(base[k]["success"] and not mine[k]["success"] for k in both),
                "both": sum(mine[k]["success"] and base[k]["success"] for k in both),
                "neither": sum(not mine[k]["success"] and not base[k]["success"] for k in both),
                "mean_progress_difference": round(statistics.fmean(
                    (mine[k]["progress"] or 0) - (base[k]["progress"] or 0) for k in both), 3),
                # Median over pairs of this arm's value divided by stock's.
                "ratio_to_stock": {name: ratio(name) for name in
                                   ("model_calls", "total_tokens", "estimated_usd", "wall_s", "reasoning_s")},
            }
    # How much signal the suite gives: tasks nobody fails or nobody passes separate nothing.
    spread = defaultdict(list)
    for t in tasks.values():
        if t["success_rate"] is not None and t["arm"] in ("node", "stock"):
            spread[t["task"]].append(t["success_rate"])
    bands = {"saturated": [], "discriminating": [], "unsolved": []}
    for task, rates in sorted(spread.items()):
        mean = statistics.fmean(rates)
        bands["saturated" if mean > 0.9 else "unsolved" if mean < 0.1 else "discriminating"].append(task)
    # An arm with site memory runs its trials as successive visits to the site.
    visits = {}
    for arm in arms:
        if specs.visits(arm):
            for trial in sorted({r["trial"] for r in rows if r["arm"] == arm}):
                for key, value in table([r for r in rows if r["arm"] == arm and r["trial"] == trial]).items():
                    visits[f"{key}/visit{trial + 1}"] = {**value, "arm": f"{arm}, visit {trial + 1}"}
    return {"episodes": len(rows), "splits": dict(sorted(counts.items())), "tasks": tasks, "groups": groups,
            "visits": visits,
            "paired_node_vs_stock": paired, "against_stock": against, "difficulty_bands": bands,
            "practice": practice, "primary_split": primary, "diagnostics": diagnostics}


def markdown(report: dict) -> str:
    splits = report.get("splits", {})
    primary = report.get("primary_split")
    scope = "Held-out results" if primary == "heldout" else f"Diagnostic only ({primary or 'no scored split'})"
    lines = ["# Agent eval report", "",
             f"{scope}. The main tables cover {report['episodes']} episodes."
             + (f" A further {splits['practice']} practice episodes are listed separately and are in no "
                "headline figure." if splits.get("practice") else ""),
             "", "## Per task and arm", ""]
    lines += _task_table(report["tasks"])
    if any(t.get("measures") for t in report["tasks"].values()):
        lines += ["", "## Task measures", "",
                  "Each task's own graded measures, over the scored episodes that have a value.", "",
                  "| Task | Arm | Measure | Median | Lowest | Highest | Episodes |", "|---|---|---|---|---|---|---|"]
        for t in report["tasks"].values():
            for label, m in t.get("measures", {}).items():
                lines.append(f"| {t['task']} | {t['arm']} | {label} | {m['median']} | {m['min']} | {m['max']} | {m['n']} |")
    lines += ["", "## Tokens and cache", "",
              "Cache hit rate is cache-read tokens over all prompt tokens. Per-call figures are for the main agent; "
              "context is the prompt alone.", "",
              "| Task | Arm | Model served | Cache hit rate | Tokens per call, mean | p90 | Context per call, mean | p90 | Legs | Tokens per leg |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for t in report["tasks"].values():
        u = t["usage"]
        served = ", ".join(t["models_served"]) or "–"
        if t["served_other_than_requested"]:
            served += f" ({t['served_other_than_requested']} episodes not as requested)"
        rate = "–" if u["cache_hit_rate"] is None else f"{u['cache_hit_rate']:.1%}"
        lines.append(f"| {t['task']} | {t['arm']} | {served} | {rate} | {u['tokens_per_call_mean']} | "
                     f"{u['tokens_per_call_p90']} | {u['context_tokens_per_call_mean']} | "
                     f"{u['context_tokens_per_call_p90']} | {u.get('legs') or '–'} | "
                     f"{u.get('tokens_per_leg') or '–'} |")
    lines += ["", "## By family", "", "| Family | Arm | Tasks | Mean task success | 95% CI over tasks |", "|---|---|---|---|---|"]
    for g in report["groups"].values():
        ci = "–" if not g["ci95_over_tasks"] else f"{g['ci95_over_tasks'][0]:.2f}–{g['ci95_over_tasks'][1]:.2f}"
        lines.append(f"| {g['family']} | {g['arm']} | {g['tasks']} | {g['mean_task_success']} | {ci} |")
    p = report["paired_node_vs_stock"]
    if p:
        lines += ["", "## Node versus stock, same cases", "",
                  f"{p['pairs']} pairs: node only {p['node_only']}, stock only {p['stock_only']}, "
                  f"both {p['both']}, neither {p['neither']}. Mean progress difference (node minus stock): "
                  f"{p['mean_progress_difference_node_minus_stock']}."]
    if report.get("against_stock"):
        lines += ["", "## Each arm against stock, same cases", "",
                  "Ratios are the median over pairs of the arm's value divided by stock's.", "",
                  "| Arm | Pairs | Arm only | Stock only | Both | Neither | Progress diff | Model calls | Tokens | Cost "
                  "| Wall time | Reasoning time |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        show = lambda v: "–" if v is None else f"{v}x"
        for arm, a in report["against_stock"].items():
            r = a["ratio_to_stock"]
            lines.append(f"| {arm} | {a['pairs']} | {a['arm_only']} | {a['stock_only']} | {a['both']} | {a['neither']} "
                         f"| {a['mean_progress_difference']:+} | {show(r['model_calls'])} | {show(r['total_tokens'])} "
                         f"| {show(r['estimated_usd'])} | {show(r['wall_s'])} | {show(r['reasoning_s'])} |")
    b = report["difficulty_bands"]
    lines += ["", "## Difficulty", "", f"- Saturated (above 90%): {', '.join(b['saturated']) or 'none'}",
              f"- Discriminating: {', '.join(b['discriminating']) or 'none'}",
              f"- Unsolved (below 10%): {', '.join(b['unsolved']) or 'none'}"]
    for split, tasks in report.get("diagnostics", {}).items():
        lines += ["", f"## Diagnostics ({split})", ""] + _task_table(tasks)
    if report.get("practice"):
        lines += ["", "## Practice seeds (not results)", "",
                  "Episodes on practice seeds, where memory is written. They are in none of the figures above.", ""]
        lines += _task_table(report["practice"])
    if report.get("visits"):
        lines += ["", "## Site memory, by visit", "",
                  "Trial n of an arm with site memory is its nth visit to the site, starting from what the "
                  "visits before it stored.", ""]
        lines += _task_table(report["visits"])
    return "\n".join(lines) + "\n"


def acting_share(scored: list) -> float | None:
    """Median share of the mission the machine spent acting rather than standing while the model
    reasoned. Where simulated time is paused for the model, the mission as it would run on a
    machine lasts the simulated time plus the reasoning time. Where deliberation is charged to
    the simulation (`charged`), it already lasts the simulated time, of which `charged_s` was
    deliberation."""
    shares = []
    for r in scored:
        sim, think = r["metrics"].get("sim_time_s"), r["metrics"].get("reasoning_s")
        if r.get("time_convention") == "paused" and sim and think is not None:
            shares.append(sim / (sim + think))
        elif r.get("time_convention") == "charged" and sim and r.get("charged_s") is not None:
            shares.append(max(0.0, sim - r["charged_s"]) / sim)
    return round(statistics.median(shares), 3) if shares else None


def _task_table(tasks: dict) -> list[str]:
    lines = ["| Task | Tier | Split | Arm | Success | 95% CI | Progress | Safety | Claimed done, failed | $ | Model calls | Actions | Sim s | Reasoning s | Acting share | Not scored |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for t in tasks.values():
        m, f = t["median"], t["failures"]
        ci = "–" if not t["success_ci95"] else f"{t['success_ci95'][0]:.2f}–{t['success_ci95'][1]:.2f}"
        lines.append(
            f"| {t['task']} | {t['tier']} | {'+'.join(t['splits'])} | {t['arm']} | {t['successes']}/{t['scored']} | {ci} | "
            f"{t['mean_progress']} | {t['safety_events']} | {t['claimed_done_but_failed']}/{t['claims']} | "
            f"{m['usd']} | {m['model_calls']} | {m['primitive_actions']} | {m['sim_time_s']} | {m['reasoning_s']} | "
            f"{m.get('acting_share')} | "
            f"{f['infrastructure'] + f['provider']} |")
    return lines


def write(out: Path, include_scaffold: bool = False) -> dict:
    report = build(out, include_scaffold)
    text = markdown(report)
    # Episodes whose result is a repeat: an earlier attempt ended on an infrastructure or
    # provider failure and was set aside (runner.matrix). Listed so a retry is never silent.
    retried = [r for r in load(out) if r.get("earlier_attempts")]
    report["retried"] = [dict(run=r["run"], earlier_attempts=r["earlier_attempts"]) for r in retried]
    if retried:
        text += "\n## Retried episodes\n\nThe result counted is a repeat; the earlier attempt is kept beside it.\n\n"
        text += "| Run | Earlier attempts | First failure |\n|---|---|---|\n"
        for r in retried:
            first = r["earlier_attempts"][0]
            text += f"| {r['run']} | {len(r['earlier_attempts'])} | {first['failure_class']}: {str(first['error'])[:160]} |\n"
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    (out / "report.md").write_text(text)
    return report
