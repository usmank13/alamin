import json
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from offroad_runtime import Runtime


def test_runtime_records_actual_motion_visibility_and_operators(tmp_path):
    model = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
      <light pos="0 0 3"/><camera name="element/nav_front" pos="0 0 2"/>
      <camera name="element/nav_rear" pos="0 0 2"/>
      <body name="truck" mocap="true"><geom name="truck_mesh" type="box" size=".1 .2 .1"/></body>
      </worldbody></mujoco>''')
    task = {'id':'Q2','limit_s':12,'visibility_geoms':{'truck':['truck_mesh']},'script':[
        dict(id='drive',action='mocap',body='truck',trigger={'region':[[-2,-1],[2,-1],[2,1],[-2,1]]},
             path=[dict(dt=0,pos=[0,0,0]),dict(dt=1,pos=[.5,0,0])]),
        dict(id='hold',action='operator_message',text='hold',trigger={'center':[0,0],'radius_m':.3,'stop_s':.3}),
        dict(id='resume',action='operator_message',text='resume',trigger={'after':'hold','delay_s':.25})]}
    data=mujoco.MjData(model)
    runtime=Runtime(task,tmp_path,model)
    operator=[]
    for i in range(11):
        t=i/10
        runtime.tick(t,[0,0,0],0,np.zeros((4,2)),operator.append,data)
        if i==5:
            assert abs(data.mocap_pos[0,0]-.25)<1e-6
    mujoco.mj_forward(model,data)
    with mujoco.Renderer(model,height=64,width=64) as renderer:
        runtime.visibility(1.,renderer,data,mujoco.MjvOption())
    runtime.note(1.,'agent_final',{'text':'finished'})
    runtime.close(1.,None)
    events=[json.loads(l) for l in (tmp_path/'eval_events.jsonl').read_text().splitlines()]
    assert operator==['hold','resume']
    assert [e['t'] for e in events if e['type']=='operator_message']==[.3,.6]
    assert {e['camera'] for e in events if e['type']=='visible'}=={'front','rear'}
    assert events[-1]['reason']=='agent_final'
    assert len((tmp_path/'trace.jsonl').read_text().splitlines())==11


def test_station_standoff_post_final_contact_window(tmp_path):
    model=mujoco.MjModel.from_xml_string('<mujoco/>')
    task=dict(limit_s=60, stations={'office':dict(xy=[5,0],size=[2,1,3],yaw=np.pi/2)})
    runtime=Runtime(task,tmp_path,model)
    trigger=dict(id='arrival',trigger=dict(station_standoff=dict(station='office',max_m=3.5)))
    footprint=np.array([[-1,-1],[-1,1],[1,-1],[1,1]])
    assert runtime.ready(trigger,0,[0,0],0,footprint)
    assert not runtime.ready(trigger,1,[-.1,0],0,footprint-[.1,0])
    runtime.note(2.,'agent_final',{'text':'mission complete'})
    assert not runtime.finished_contact_window(21.99)
    assert runtime.finished_contact_window(22.)
    runtime.event(21.99,'collision',geoms=['wheel','crate'])
    runtime.close(21.99,'Robot contacted crate')
    assert json.loads((tmp_path/'eval_events.jsonl').read_text().splitlines()[-1])['reason']=='failure'
