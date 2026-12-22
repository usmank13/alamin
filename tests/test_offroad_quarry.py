"""Regression checks for actual geometric task boundaries and scorer finalization."""
import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from offroad_quarry import design,oracle
from offroad_suite import evaluate


@pytest.mark.parametrize("id",["Q1","Q2","Q3","Q4"])
@pytest.mark.parametrize("seed",[1,2,3])
def test_reference_and_contact_after_completion(id,seed):
    task=design(id,seed)
    trace,events=oracle(task)
    assert evaluate(task,trace,events)["success"]
    events += [{"type":"agent_final","t":trace[-1]["t"]},{"type":"collision","t":trace[-1]["t"]+1}]
    assert not evaluate(task,trace,events)["success"]


def test_fork_and_unreported_truck():
    task=design("Q1",1)
    trace,events=oracle(task)
    trace[100].update(zip(("x","y"),task["fork"][-1]))
    assert not evaluate(task,trace,events)["success"]
    task=design("Q2",1)
    trace,events=oracle(task)
    assert not evaluate(task,trace,[])["success"]
    # Move the truck's approach into the time occupied by the physical footprint on the road.
    crossing=next(r["t"] for r in trace if r["y"]>=-1.)
    events[0]["t"]=crossing-98/3
    out=evaluate(task,trace,events)
    assert not out["success"] and out["right_of_way_violation_s"]>0


def test_footprint_and_lap():
    task=design("Q3",1)
    trace,events=oracle(task)
    west=min(p[0] for p in task["zone"])
    trace[100].update(x=west-.6,y=0,yaw=np.pi/4)
    assert evaluate(task,trace,events)["primary"]["penetration_m"]>0
    task=design("Q4",1)
    trace,events=oracle(task)
    assert not evaluate(task,trace[:2],events)["success"]
    events[0]["report"]["width_m"]*=1.4
    assert not evaluate(task,trace,events)["success"]
