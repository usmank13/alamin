"""Build native Alamin offroad eval scenes, verify reference traces, or score a run."""
import argparse
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import zipfile

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
DOMAINS={"A":"offroad_farm","C":"offroad_site","Q":"offroad_quarry"}
IDS=tuple(f"{prefix}{i}" for prefix,count in (("A",4),("C",6),("Q",4)) for i in range(1,count+1))


def domain(task_id):
    if task_id not in IDS:
        raise ValueError(f"Unknown offroad task {task_id!r}")
    return importlib.import_module(DOMAINS[task_id[0]])


def evaluate(task,trace,events):
    """Only post-run code may load the private task specification and ground truth."""
    def failed(reason):
        return dict(success=False,primary=None,reason=reason)
    if any(e.get("type") in ("collision","failure") or
           (e.get("type")=="end" and (e.get("failure") or e.get("reason") in ("timeout","interrupted","failure","error"))) for e in events):
        return failed("Simulator failure, collision, interruption or deadline")
    if not trace:return failed("No observations")
    values=np.array([[r[k] for k in ("t","x","y","yaw","speed")] for r in trace])
    if not np.isfinite(values).all() or np.any(np.diff(values[:,0])<0):
        return failed("Invalid or out-of-order trajectory")
    final=next((e["t"] for e in events if e["type"]=="agent_final"),None)
    if final is not None:
        trace=[r for r in trace if r["t"]<=final+.0001]
        events=[e for e in events if e["t"]<=final+.0001]
    if not trace or trace[-1]["t"]>task["limit_s"]+.1:return failed("Time limit exceeded")
    result=domain(task["id"]).score(task,trace,events)
    result.update(id=task["id"],seed=task["seed"],duration_s=round(trace[-1]["t"],3))
    return result


def portability_robot(out):
    """Use Alamin's four-wheel Raptor chassis for scene acceptance without CAD downloads."""
    from scene_pipeline.agriculture import build_robot
    wheels=[dict(id=f"{end}_{side}",center_m=[x,y,-.6667],radius_m=.1714,half_width_m=.06,meshes=[])
            for end,x in (("front",.4155),("rear",-.4155)) for side,y in (("left",.8382),("right",-.8382))]
    spec,profile=build_robot({"robot":dict(type="RAPTOR_30",wheels=wheels,cameras={},meshes=[],track_width_m=1.6764)},out,
        profile=dict(arms=[],footprint_xy_m=[[-1.02,-1.08],[1.02,1.08]],
                     provenance={"geometry":"Alamin RAPTOR chassis and nominal wheel envelope","purpose":"navigation and scene acceptance"}))
    # Make existing collision shapes visible from overview cameras without duplicating contacts.
    for geom in spec.geoms:
        geom.group=1
        geom.rgba=[.2,.22,.22,1] if "rail" not in geom.name else [.80,.80,.78,1]
    spec.to_zip(str(out/"robot.mjz"))
    (out/"robot_profile.json").write_text(json.dumps(profile,indent=2))


def scene_hash(out):
    h=hashlib.sha256()
    names=["environment.mjz","robot.mjz","task.json","generation.json","manifest.json","robot_profile.json"]
    if (out/"site-check.md").exists():names.append("site-check.md")
    for name in names:
        h.update(name.encode())
        if name.endswith(".mjz"):
            with zipfile.ZipFile(out/name) as z:
                for member in sorted(z.namelist()):
                    h.update(member.encode()); h.update(z.read(member))
        else:h.update((out/name).read_bytes())
    return h.hexdigest()


def build(task_id,seed,out,robot_scene=None):
    out=Path(out)
    if out.exists():raise FileExistsError(out)
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        stage=Path(temp)/"build";stage.mkdir()
        if robot_scene:
            for name in ("robot.mjz","robot_profile.json"):shutil.copyfile(Path(robot_scene)/name,stage/name)
        elif task_id in ("A1","A2"):
            from offroad_weed_rover import make
            rover=Path(temp)/"four-arm-rover"
            make(rover,Path(os.environ.get("RHIZOME_ROOT",ROOT.parent/"rhizome")))
            for name in ("robot.mjz","robot_profile.json"):shutil.copyfile(rover/name,stage/name)
        else:portability_robot(stage)
        if task_id in ("A1","A2") and not json.loads((stage/"robot_profile.json").read_text()).get("arms"):
            raise ValueError("Weeding tasks need an articulated rover with physical arm profiles")
        domain(task_id).build(task_id,seed,stage,robot_scene or stage)
        (stage/"scene.sha256").write_text(scene_hash(stage)+"\n")
        stage.rename(out)


def inspect_scene(scene,render=False):
    import mujoco as mj
    from scene_pipeline.agriculture import compose_robot
    from scene_pipeline.navigation import add_cameras
    from sim_harness.scene import _read_spec
    manifest=json.loads((scene/"manifest.json").read_text())
    spawn=json.loads((scene/"generation.json").read_text())["spawn"]
    profile=json.loads((scene/"robot_profile.json").read_text())
    robot=_read_spec(scene/"robot.mjz")
    profile=add_cameras(robot,profile,dict(cameras=["front","rear"]))
    bounds=np.array(manifest["terrain"]["bounds_m"])
    _,m,d=compose_robot(_read_spec(scene/"environment.mjz"),robot,profile,spawn,bounds)
    mj.mj_step(m,d,nstep=100)
    if not np.isfinite(d.qpos).all() or any(d.warning.number):raise ValueError("Physics did not settle at spawn")
    if render:
        from PIL import Image
        m.vis.global_.offwidth=720; m.vis.global_.offheight=480
        opt=mj.MjvOption(); opt.geomgroup[3:]=0
        cam=mj.MjvCamera();cam.lookat[:]=[*bounds.mean(0),0];cam.distance=max(np.diff(bounds,axis=0)[0])*1.00
        cam.azimuth=90;cam.elevation=-70
        with mj.Renderer(m,480,720) as r:
            for name,camera in (("overview",cam),("nav_front","element/nav_front")):
                r.update_scene(d,camera=camera,scene_option=opt);Image.fromarray(r.render()).save(scene/(name+".jpg"))
    return dict(geoms=m.ngeom,physics_smoke_s=round(d.time,3))


def main():
    p=argparse.ArgumentParser(description=__doc__);subs=p.add_subparsers(dest="op",required=True)
    b=subs.add_parser("build")
    b.add_argument("id",choices=IDS);b.add_argument("out",type=Path)
    b.add_argument("--seed",type=int,default=1);b.add_argument("--robot-scene",type=Path)
    all_cases=subs.add_parser("batch",help="Build every task on three paired seeds and the extra A2 fault variants")
    all_cases.add_argument("out",type=Path)
    all_cases.add_argument("--robot-scene",type=Path)
    all_cases.add_argument("--render",action="store_true",help="Save overview and forward camera for seed 1 of each task")
    v=subs.add_parser("verify");v.add_argument("scene",type=Path);v.add_argument("--render",action="store_true")
    s=subs.add_parser("score");s.add_argument("scene",type=Path);s.add_argument("run",type=Path)
    args=p.parse_args()
    if args.op=="batch":
        args.out.mkdir(parents=True,exist_ok=False)
        records=[]
        for task_id in IDS:
            for seed in range(1,7 if task_id=="A2" else 4):
                scene=args.out/f"{task_id}-{seed}"
                build(task_id,seed,scene,args.robot_scene)
                spec=json.loads((scene/"task.json").read_text())
                trace,events=domain(task_id).oracle(spec)
                result=evaluate(spec,trace,events)
                if not result["success"]:raise RuntimeError(f"{scene}: {result}")
                record=dict(id=task_id,seed=seed,scene_sha256=scene_hash(scene),reference_fixture=result,
                            **inspect_scene(scene,args.render and seed==1))
                records.append(record)
                print(f"{scene} verified",flush=True)
        (args.out/"index.json").write_text(json.dumps(records,indent=2,allow_nan=False))
        return
    if args.op=="build":
        build(args.id,args.seed,args.out,args.robot_scene);return
    task=json.loads((args.scene/"task.json").read_text())
    if args.op=="verify":
        if scene_hash(args.scene)!=(args.scene/"scene.sha256").read_text().strip():raise ValueError("Scene archive changed")
        health=inspect_scene(args.scene,args.render)
        trace,events=domain(task["id"]).oracle(task)
        result=evaluate(task,trace,events)
        result.update(health,execution="reference trajectory and task-event fixture plus native spawn smoke")
        if not result["success"]:raise RuntimeError(json.dumps(result))
    else:
        def load_lines(name):
            return [json.loads(l) for l in (args.run/name).read_text().splitlines() if l.strip()]
        result=evaluate(task,load_lines("trace.jsonl"),load_lines("eval_events.jsonl"))
    print(json.dumps(result,allow_nan=False))


if __name__=="__main__":
    os.environ.setdefault("MUJOCO_GL","egl")
    main()
