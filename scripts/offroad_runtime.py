"""Private scenario instrumentation for the native navigation run's simulation clock."""
import json
from pathlib import Path
import threading

import numpy as np


def source_revision(repo):
    import subprocess
    def git(*args):
        return subprocess.check_output(['git','-C',str(repo),*args], text=True).strip()
    return dict(commit=git('rev-parse','HEAD'), dirty=bool(git('status','--porcelain')))


def inside(point, polygon):
    x, y = point
    hit = False
    for a, b in zip(polygon, polygon[1:] + polygon[:1]):
        if (a[1] > y) != (b[1] > y) and x < (b[0]-a[0])*(y-a[1])/(b[1]-a[1])+a[0]:
            hit = not hit
    return hit


def polygon_gap(a, b):
    """Distance between two convex polygons with vertices in edge order."""
    def edges(poly):
        return np.roll(poly, -1, axis=0) - poly

    for axis in np.vstack((edges(a), edges(b)))[:, ::-1] * [-1, 1]:
        if (a @ axis).max() < (b @ axis).min() or (b @ axis).max() < (a @ axis).min():
            break
    else:
        return 0.

    def vertex_edge_gap(points, polygon):
        segments = edges(polygon)
        offset = points[:, None, :] - polygon
        weight = np.clip((offset * segments).sum(2) / (segments ** 2).sum(1), 0, 1)
        return np.linalg.norm(offset - weight[:, :, None] * segments, axis=2).min()
    return min(vertex_edge_gap(a, b), vertex_edge_gap(b, a))


def task_options(args):
    file = args.scene.expanduser() / 'task.json'
    args.offroad_task = json.loads(file.read_text()) if file.is_file() else None
    task = args.offroad_task or {}
    if args.mission is None:
        args.mission = task.get('mission','Drive forward along the row you are in for about 4 metres, then stop and report where you ended up.')
    if args.seconds is None:
        args.seconds = float(task.get('limit_s', 180))
    if task:
        if args.llm != 'sdk':
            raise ValueError('Suite arm comparisons use the shared Claude Agent SDK')
        args.harness = 'stock' if args.offroad_arm == 'S' else 'ai_agent'
        if args.offroad_arm in ('S','H'):
            args.decision = {**args.decision, 'backend':'off'}
        elif not args.decision.get('backend'):
            args.decision = {**args.decision, 'backend':'rules'}
        if not 0 < args.seconds <= float(task['limit_s']):
            raise ValueError('Offroad duration must be positive and within the task time limit')
        args.weed = args.weed or task.get('id') in ('A1','A2')
    return args


class Runtime:
    def __init__(self, task, directory, model):
        self.task = task
        self.model = model
        self.lock = threading.Lock()
        self.trace = (Path(directory)/'trace.jsonl').open('x', buffering=1)
        self.events = (Path(directory)/'eval_events.jsonl').open('x', buffering=1)
        self.closed = False
        self.fired = {}
        self.stopped = {}
        self.movers = {}
        self.handover = set()
        self.visible_ids = {}
        self.final_at = None
        self.final = threading.Event()
        for label, names in task.get('visibility_geoms', {}).items():
            self.visible_ids[label] = np.array([model.geom(name).id for name in names],dtype=int)
        entries = task.get('script', [])
        if len({s['id'] for s in entries}) != len(entries):
            raise ValueError('Scenario script ids must be unique')
        for s in entries:
            if s['action'] not in ('operator_message','mark','mocap'):
                raise ValueError(f'Unknown scenario action {s["action"]}')
            if s['action'] == 'mocap':
                track = s['path']
                dt = [w['dt'] for w in track]
                if not track or dt[0] != 0 or any(t <= p for p,t in zip(dt,dt[1:])):
                    raise ValueError('Mocap paths must start at zero with increasing dt')
                if model.body_mocapid[model.body(s['body']).id] < 0:
                    raise ValueError(f'Actor {s["body"]} is not a mocap body')

    def event(self,t,kind,**values):
        with self.lock:
            if not self.closed:
                self.events.write(json.dumps(dict(t=round(float(t),6),type=kind,**values),allow_nan=False)+'\n')

    def note(self,t,kind,data):
        alias = {'agent_says':'message','agent_final':'message','operator':'operator','goals':'goals',
                 'field_map':'field_map','nav_source':'nav_source','nav_model':'nav_model',
                 'tool_call':'tool_call','file_report':'file_report','progress':'progress',
                 'edge_stop':'edge_stop','obstacle':'obstacle','stuck':'stuck','says':'message'}
        if kind == 'agent_final' and not self.final.is_set():
            self.final_at = float(t)
            self.event(t,'agent_final',text=str(data.get('text','')))
            self.final.set()
        if kind in alias:
            data = dict(data)
            if kind == 'nav_source':
                data['source'] = data['text']
                self.handover.add(data['source'])
            self.event(t,alias[kind],**data)

    def ready(self,s,t,xy,speed,footprint=None):
        trigger = s['trigger']
        if 'fallback_s' in trigger and t >= trigger['fallback_s']:
            return True
        if t < trigger.get('time_s',0):
            return False
        if 'after' in trigger:
            at = self.fired.get(trigger['after'])
            if at is None or t < at+trigger.get('delay_s',0):
                return False
        if 'handover' in trigger and trigger['handover'] not in self.handover:
            return False
        where = True
        if 'center' in trigger:
            where = np.linalg.norm(np.subtract(xy,trigger['center'])) <= trigger['radius_m']
        if 'region' in trigger:
            where = inside(xy,trigger['region'])
        if 'station_standoff' in trigger:
            from offroad_site import CORNERS, rotate
            boundary = trigger['station_standoff']
            station = self.task['stations'][boundary['station']]
            station_corners = station['xy'] + rotate(CORNERS * np.array(station['size'][:2]) / 2, station['yaw'])
            rover = footprint[[0,1,3,2]]
            where = polygon_gap(rover, station_corners) <= boundary['max_m']
        if trigger.get('outside'):
            where = not where
        if 'stop_s' in trigger:
            if not where or speed >= .05:
                self.stopped.pop(s['id'],None)
                return False
            return t-self.stopped.setdefault(s['id'],t)+1e-8 >= trigger['stop_s']
        return where

    def tick(self,t,pose,speed,footprint,operator,data):
        """Sample measured pose/speed at 10 Hz, fire one-shot scripted actions."""
        self.trace.write(json.dumps(dict(t=round(t,6),x=pose[0],y=pose[1],yaw=pose[2],
                                         speed=float(speed),footprint=footprint.tolist()))+'\n')
        for s in self.task.get('script',[]):
            key=s['id']
            if key in self.fired or not self.ready(s,t,pose[:2],speed,footprint):
                continue
            self.fired[key]=t
            action=s['action']
            if action=='operator_message':
                operator(s['text'])
                self.event(t,action,script_id=key,text=s['text'])
            elif action=='mocap':
                self.movers[key]=s
                self.event(t,'mocap_start',script_id=key,body=s['body'])
            else:
                self.event(t,'mark',script_id=key)
        self.advance(t,data,sample=True)

    def advance(self,t,data,sample=False):
        for key,s in list(self.movers.items()):
            mid=self.model.body_mocapid[self.model.body(s['body']).id]
            track=s['path']
            dt=[w['dt'] for w in track]
            pos=np.asarray([w['pos'] for w in track])
            elapsed=t-self.fired[key]
            xyz=[float(np.interp(elapsed,dt,axis)) for axis in pos.T]
            data.mocap_pos[mid]=xyz
            if sample:
                self.event(t,'mocap_pose',script_id=key,body=s['body'],pos=xyz)
            if elapsed+1e-8>=dt[-1]:
                self.event(t,'mocap_end',script_id=key,body=s['body'],pos=xyz)
                del self.movers[key]

    def visibility(self,t,renderer,data,option):
        if not self.visible_ids:
            return
        import mujoco
        renderer.enable_segmentation_rendering()
        try:
            for camera in ('front','rear'):
                renderer.update_scene(data,'element/nav_'+camera,scene_option=option)
                raw=renderer.render()
                geom_ids=raw[:,:,0][raw[:,:,1]==int(mujoco.mjtObj.mjOBJ_GEOM)]
                self.event(t,'visibility_frame',camera=camera)
                counts=np.bincount(geom_ids,minlength=self.model.ngeom)
                for label, ids in self.visible_ids.items():
                    pixels=int(counts[ids].sum())
                    if pixels>=self.task.get('visibility_min_pixels',8):
                        self.event(t,'visible',id=label,camera=camera,pixels=pixels)
        finally:
            renderer.disable_segmentation_rendering()

    def finished_contact_window(self,t):
        return self.final.is_set() and t + 1e-8 >= self.final_at + 20.

    def close(self,t,failure):
        reason = 'failure' if failure else 'agent_final' if self.final.is_set() else 'timeout'
        self.event(t,'end',failure=failure,reason=reason,clock='mujoco_data.time',limit_s=self.task['limit_s'])
        with self.lock:
            self.closed=True
            self.events.close()
            self.trace.close()


def report_tool(log):
    async def submit(ctx, report):
        if not isinstance(report,dict):
            return 'Pass a JSON object in report.'
        log('file_report',report=report)
        return 'Report filed.'
    return (dict(name='file_report', description='File a structured mission report for the operator. Positions are [x,y] in metres in the odometry frame (the simulation world frame). Use the fields requested in the work order.',
                 input_schema=dict(type='object',properties={'report':{'type':'object'}},required=['report'],additionalProperties=False)), submit)
