"""The episode record every task and arm writes: `episode.json` (what was run)
and `result.json` (what happened), plus usage read from the run's own SDK journal."""

from __future__ import annotations

import json
import re
import subprocess
import time
from pathlib import Path

SCHEMA = 1
TOKEN_FIELDS = {
    "input_uncached": "inputTokens",
    "cache_write": "cacheCreationInputTokens",
    "cache_read": "cacheReadInputTokens",
    "output": "outputTokens",
}
FAILURE_CLASSES = ["policy", "eval_artifact", "infrastructure", "provider"]
PROVIDER_MARKS = ("overloaded", "rate limit", "rate_limit", "api error", "529", "safety filter",
                  "credit balance", "authentication", "usage limit")


def save(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n")


def git_state(repo: Path) -> dict:
    def git(*args):
        return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True).stdout.strip()

    return {"path": str(repo), "commit": git("rev-parse", "HEAD"), "branch": git("branch", "--show-current"),
            "dirty": bool(git("status", "--porcelain"))}


RAW_TOKENS = ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens")


def journals(run: Path) -> list[Path]:
    """The run's SDK session journals, oldest first. Each run has its own
    CLAUDE_CONFIG_DIR; a node with per-leg context writes one journal per leg."""
    found = (run / "runtime" / "claude" / "projects").glob("*/*.jsonl")
    return sorted(found, key=lambda p: (p.stat().st_mtime, p.name))


def journal(run: Path) -> Path | None:
    """One journal for the whole run: the session's own, or the legs' journals
    joined in order under trace/."""
    found = journals(run)
    if len(found) <= 1:
        return found[0] if found else None
    joined = run / "trace" / "journal-legs.jsonl"
    joined.parent.mkdir(exist_ok=True)
    joined.write_text("".join(p.read_text() for p in found))
    return joined


def usage(run: Path) -> dict:
    """Model calls, tokens, cost and time spent in the model, from the journals.
    A measurement that is missing is None, never zero."""
    paths = journals(run)
    empty = {"status": "unavailable", "main_agent_model_calls": None, "tokens": dict.fromkeys(TOKEN_FIELDS),
             "total_tokens": None, "estimated_usd": None, "reasoning_s": None, "tool_s": None,
             "models": {}, "session_id": None, "models_served": [], "tokens_per_call": None,
             "context_tokens_per_call": None, "sessions": 0, "tokens_per_leg": None}
    if not paths:
        return empty
    requests, served, per_message, costs, per_session = set(), set(), {}, [], []
    for path in paths:
        closing, mine = {}, {}
        with path.open() as f:
            for line in f:
                row = json.loads(line)
                if row.get("type") == "assistant" and not row.get("isSidechain"):
                    if row.get("requestId"):
                        requests.add(row["requestId"])
                    if (row.get("message") or {}).get("model"):
                        served.add(row["message"]["model"])
                    if (row.get("message") or {}).get("usage"):
                        mine[row["message"].get("id")] = row["message"]["usage"]
                elif row.get("type") == "cost-state":
                    closing = row
        per_message.update(mine)
        per_session.append(sum(sum(u.get(n) or 0 for n in RAW_TOKENS) for u in mine.values()))
        if closing:
            costs.append(closing)
    # A session's closing record covers that session; a run's figures are their sum.
    cost = {}
    if len(costs) == len(paths):
        models: dict = {}
        for c in costs:
            for name, m in (c.get("modelUsage") or {}).items():
                into = models.setdefault(name, {})
                for k, v in m.items():
                    into[k] = into.get(k, 0) + v if isinstance(v, (int, float)) else v
        total_of = lambda key: (None if any(c.get(key) is None for c in costs) else sum(c[key] for c in costs))
        cost = {"modelUsage": models, "totalCostUSD": total_of("totalCostUSD"),
                "hasUnknownModelCost": any(c.get("hasUnknownModelCost") for c in costs),
                "totalAPIDurationWithoutRetries": total_of("totalAPIDurationWithoutRetries"),
                "totalToolDuration": total_of("totalToolDuration")}
    path = paths[0]
    models = cost.get("modelUsage") or {}
    tokens = {
        key: (sum(m[name] for m in models.values()) if models and all(name in m for m in models.values()) else None)
        for key, name in TOKEN_FIELDS.items()
    }
    if not models and per_message:
        # The session ended without its closing cost record: tokens come from the
        # model's own per-call usage; cost and auxiliary-model use stay unknown.
        names = {"input_uncached": "input_tokens", "cache_write": "cache_creation_input_tokens",
                 "cache_read": "cache_read_input_tokens", "output": "output_tokens"}
        tokens = {key: sum(u.get(name) or 0 for u in per_message.values()) for key, name in names.items()}
    total = sum(tokens.values()) if None not in tokens.values() else None
    usd = None if cost.get("hasUnknownModelCost") else cost.get("totalCostUSD")
    if usd is None and not cost:
        # The node prints each turn's session cost as the SDK reports it; the last line is the total so far.
        for log in (run / "ai-agent.log", run / "stack" / "ai-agent.log"):
            if log.exists():
                found = re.findall(r"\[ai_agent\] turn: \d+ model calls, \$([0-9.]+)", log.read_text())
                usd = float(found[-1]) if found else None
    ms = lambda key: None if cost.get(key) is None else round(cost[key] / 1000, 3)
    calls = [[u.get(name) or 0 for name in RAW_TOKENS] for u in per_message.values()]
    return {
        "status": "complete" if cost and requests and total is not None and usd is not None else "partial",
        "usd_source": "sdk cost record" if cost else ("node log" if usd is not None else None),
        "session_id": path.stem,
        "main_agent_model_calls": len(requests) or None,
        "tokens": tokens,
        "total_tokens": total,
        "estimated_usd": usd,
        "reasoning_s": ms("totalAPIDurationWithoutRetries"),
        "tool_s": ms("totalToolDuration"),
        "models": models,
        "models_served": sorted(served),
        # Per model call, main agent only: everything sent and returned, and the prompt alone
        # (how large the context was when the call was made).
        "tokens_per_call": spread([sum(c) for c in calls]),
        "context_tokens_per_call": spread([sum(c[:3]) for c in calls]),
        # A node with per-leg context runs one session per leg; other arms mark no legs.
        "sessions": len(paths),
        "tokens_per_leg": spread(per_session) if len(paths) > 1 else None,
    }


def spread(values: list[int]) -> dict | None:
    """Mean, 90th percentile (nearest rank) and maximum; None when nothing was measured."""
    if not values:
        return None
    ordered = sorted(values)
    return {"n": len(ordered), "mean": round(sum(ordered) / len(ordered), 1),
            "p90": ordered[max(0, -(-9 * len(ordered) // 10) - 1)], "max": ordered[-1]}


def cache_hit_rate(tokens: dict) -> float | None:
    """Share of prompt tokens read from cache: cache_read / (uncached + cache_write + cache_read)."""
    parts = [tokens.get(k) for k in ("input_uncached", "cache_write", "cache_read")]
    if None in parts or not sum(parts):
        return None
    return round(parts[2] / sum(parts), 4)


def model_matches(requested: str | None, served: list[str]) -> bool | None:
    """Whether the main agent was served the model that was asked for. An alias
    (`opus`, `sonnet`) matches any served id that names it. None if unknown."""
    if not requested or not served:
        return None
    return all(requested.lower() in name.lower() for name in served)


def failure_class(success: bool, arm_error: str | None, sim_ok: bool) -> str | None:
    """Why an episode did not succeed. `eval_artifact` is never assigned here: it
    comes from a human audit (`audit.json` in the run directory)."""
    if not sim_ok:
        return "infrastructure"
    if arm_error:
        low = arm_error.lower()
        return "provider" if any(mark in low for mark in PROVIDER_MARKS) else "infrastructure"
    return None if success else "policy"


def episode(spec, seed: int, arm: str, model: str, variant: str, trial: int, repos: dict) -> dict:
    return {
        "schema": SCHEMA,
        "task": spec.id, "family": spec.family, "tier": spec.tier, "backend": spec.backend,
        "embodiment": spec.embodiment, "status": spec.status,
        "seed": seed, "split": spec.split(seed), "variant": variant, "trial": trial,
        "arm": arm, "model_requested": model,
        "limits": spec.limits,
        "repos": repos,
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }


def result(run: Path, sim: dict | None, arm_out: dict, wall_s: float, tool_calls: int | None) -> dict:
    """Join the simulator's score, the arm's outcome and the journal's usage."""
    use = usage(run)
    sim_ok = sim is not None
    sim = sim or {}
    success = bool(sim.get("success"))
    claim = sim.get("claim")
    claimed = None if not claim else claim.get("outcome") == "completed"
    failure = failure_class(success, arm_out.get("error"), sim_ok)
    audit = run / "audit.json"
    if audit.exists():  # a reviewer's verdict overrides the automatic one
        failure = json.loads(audit.read_text()).get("failure_class", failure)
    executing = use["tool_s"]
    return {
        "schema": SCHEMA,
        "success": success,
        "progress": sim.get("progress"),
        "milestones": sim.get("milestones", []),
        "safety": sim.get("safety", {}),
        "safety_events": sum((sim.get("safety") or {}).values()),
        "claimed_success": claimed,
        "claim": claim,
        "claim_correct": None if claimed is None or not sim_ok else claimed == success,
        "failure_class": failure,
        "stop_reason": arm_out.get("stop_reason") or sim.get("stop_reason"),
        "error": arm_out.get("error"),
        "metrics": {
            "sim_time_s": sim.get("sim_time_s"),
            "wall_s": round(wall_s, 1),
            "reasoning_s": use["reasoning_s"],
            "executing_s": executing,
            "model_calls": use["main_agent_model_calls"],
            "tool_calls": tool_calls,
            "primitive_actions": sim.get("primitive_actions"),
            "tokens": use["tokens"],
            "total_tokens": use["total_tokens"],
            "estimated_usd": use["estimated_usd"],
            "usage_status": use["status"],
            "cache_hit_rate": cache_hit_rate(use["tokens"]),
            "tokens_per_call": use["tokens_per_call"],
            "context_tokens_per_call": use["context_tokens_per_call"],
            # Tokens per mission leg, for arms that run a session per leg; None for the rest.
            "sessions": use.get("sessions"),
            "tokens_per_leg": use.get("tokens_per_leg"),
        },
        "models_served": use.get("models_served", []),
        "model_usage": use["models"],
        "time_convention": sim.get("time_convention"),
        "charged_s": sim.get("charged_s"),
        "task_result": sim.get("task", {}),
    }
