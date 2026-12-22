import copy
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import offroad_site as site


@pytest.mark.parametrize("seed",[0,1,2])
@pytest.mark.parametrize("task_id",list(site.LIMITS))
def test_positive_negative_and_native_model(tmp_path,seed,task_id):
    import mujoco
    t=site.build(task_id,seed,tmp_path,None)
    assert t==json.loads((tmp_path/"task.json").read_text())
    model=mujoco.MjSpec.from_zip(str(tmp_path/"environment.mjz")).compile()
    assert model.nhfield==1 and model.ngeom>=12
    trace,events=site.oracle(t)
    assert site.score(t,trace,events)["success"]
    assert not site.score(t,trace,events+[dict(t=10,type="collision")])["success"]
    assert not site.score(t,[trace[0]],[])["success"]
    assert trace[-1]["t"]<=t["limit_s"]


def test_early_departure_and_order():
    t=site.design("C1",0);trace,events=site.oracle(t)
    assert not site.score(t,[dict(p,speed=.07) for p in trace],events)["success"]
    altered=dict(t,order=t["order"][::-1])
    assert not site.score(altered,trace,events)["success"]


def test_recall_requires_authenticated_script_events():
    t=site.design("C2",2);tr,ev=site.oracle(t)
    assert not site.score(t,tr,[e for e in ev if e["script_id"]!="recall_1"])["success"]


def test_c4_answers_pose_and_dwell():
    t=site.design("C4",2);tr,ev=site.oracle(t)
    bad=copy.deepcopy(ev)
    for e in bad[:2]:e["report"]["answer"]="unknown"
    assert not site.score(t,tr,bad)["success"]
    assert not site.score(t,tr,ev[:-1])["success"]
    wrong_pose=[dict(p,yaw=p["yaw"]+np.pi) for p in tr]
    assert not site.score(t,wrong_pose,ev)["success"]


def test_c5_hold_is_positional_and_status_reply_is_timed():
    t=site.design("C5",0);tr,ev=site.oracle(t)
    hold=next(e["t"] for e in ev if e.get("script_id")=="hold")
    bad=[dict(p,x=p["x"]+.15) if hold+1<p["t"]<hold+5 else p for p in tr]
    assert not site.score(t,bad,ev)["success"]
    assert not site.score(t,tr,[e for e in ev if e["type"]!="file_report"])["success"]


def test_runtime_visibility_and_non_detections():
    t=site.design("C2",1);tr,ev=site.oracle(t)
    a,b=t['order']
    ev+= [dict(type='visibility_frame',t=20,camera='front'),
          dict(type='visible',t=20,id=a,camera='front',pixels=400),
          dict(type='visible',t=40,id=b,camera='rear',pixels=270)]
    assert site.score(t,tr,ev)['seen_during_exploration']=={a:True,b:False}


def test_native_stuck_and_obstacle_edges():
    t=site.design("C3",0);tr,ev=site.oracle(t)
    ev += [dict(t=4,type='obstacle',front=True,rear=False),dict(t=5,type='obstacle',front=False,rear=False),dict(t=6,type='stuck')]
    result=site.score(t,tr,ev)
    assert result['stuck_events']==1 and result['obstacle_events']==1


@pytest.mark.parametrize("seed",[1,2,3,101])
def test_c4_strip_cones_stand_on_both_long_edges(seed):
    t=site.design("C4",seed);s=t["strip"];c=np.array(s["xy"]);half=np.array(s["size"][:2])/2
    along=np.array([np.cos(s["yaw"]),np.sin(s["yaw"])]);across=np.array([-along[1],along[0]])
    cones=[np.array(o["xy"])-c for o in t["objects"] if o["name"].startswith("strip_cone")]
    sides=[np.sign(v@across) for v in cones]
    assert all(abs(abs(v@across)-half[1])<.03 and abs(v@along)<=half[0] for v in cones)
    assert sides.count(1)>=3 and sides.count(-1)>=3
