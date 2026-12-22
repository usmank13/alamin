"""Write session usage for one isolated Claude evaluation from its local SDK journal."""
import argparse
import json
import os
from pathlib import Path
import re
import sys

TOKEN_FIELDS = {
    "input_uncached": "inputTokens",
    "cache_write": "cacheCreationInputTokens",
    "cache_read": "cacheReadInputTokens",
    "output": "outputTokens",
}

def collect(run, journal=None):
    if journal is None:
        node_projects = run / "runtime/claude/projects"
        if node_projects.is_dir():
            journals = list(node_projects.glob("*/*.jsonl"))
        else:
            root = Path(os.environ.get("CLAUDE_CONFIG_DIR", Path.home() / ".claude"))
            project = re.sub(r"[^a-zA-Z0-9]", "-", str(run.resolve()))
            journals = list((root / "projects" / project).glob("*.jsonl"))
        if len(journals) != 1:
            return {"status": "unavailable", "reason": f"Expected one SDK session, found {len(journals)}. Supply --journal for the evaluated session."}
        journal = journals[0]
    requests = set()
    cost = {}
    with journal.open() as f:
        for line in f:
            row = json.loads(line)
            if row.get("type") == "assistant" and not row.get("isSidechain"):
                request = row.get("requestId")
                if request:
                    requests.add(request)
            elif row.get("type") == "cost-state":
                cost = row
    models = cost.get("modelUsage") or {}
    tokens = {key: sum(m[field] for m in models.values()) if models and all(field in m for m in models.values()) else None
              for key,field in TOKEN_FIELDS.items()}
    total = sum(tokens.values()) if None not in tokens.values() else None
    estimate = None if cost.get("hasUnknownModelCost") else cost.get("totalCostUSD")
    return dict(status="complete" if requests and total is not None and estimate is not None else "partial",
                session_id=journal.stem,main_agent_model_calls=len(requests) if requests else None,
                tokens=tokens,total_tokens=total,estimated_usd=estimate,model_usage=models)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("--journal",type=Path)
    args=parser.parse_args()
    data=collect(args.run,args.journal)
    (args.run/"usage.json").write_text(json.dumps(data,indent=2)+"\n")
    if data["status"]!="complete":
        print(f"Evaluation usage {data['status']}: {args.run}",file=sys.stderr)
