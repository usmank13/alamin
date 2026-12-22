"""Recreate a recorded truck dispatch, checking every action and the independent score."""

import argparse
import json
from pathlib import Path
from haul_mission import Haul


def replay(run, field, out):
    out.mkdir(parents=True, exist_ok=False)
    sim = Haul(out, field)
    for event in json.loads((run / "events.json").read_text()):
        answer = sim.command(event["op"], event["args"])
        if (
            answer["result"] != event["result"]
            or abs(sim.d.time - event["time"]) > 1e-6
        ):
            raise RuntimeError(f"Replay diverged at {event}")
    score = sim.finish()
    if score != json.loads((run / "score.json").read_text()):
        raise ValueError("Independent score differs from original")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ["run", "field", "out"]:
        p.add_argument(arg, type=Path)
    a = p.parse_args()
    replay(a.run, a.field, a.out)
