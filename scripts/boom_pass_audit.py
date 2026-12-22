"""Summarize measured tracking error, native targets, and root contacts in an archived boom pass."""
import argparse
from pathlib import Path
import json

import mujoco
import numpy as np


def audit(folder):
    def load(n):return json.loads((folder/n).read_text())
    params=load('run.json'); score=load('score.json')
    field=Path(params['scene'])
    plants=json.loads((field/'manifest.json').read_text())['instances']
    def rows(name):
        with (folder/name).open() as fp:
            for line in fp:yield json.loads(line)
    seen={n for frame in rows('observations.jsonl') for n in frame['visible']}
    contacts=list(rows('contacts.jsonl'))
    verified={r['plant'] for r in contacts if r['category']=='weed' and r['seen_by_arm'] and
              r.get('s_since_matched_target_lock') is not None and r['s_since_matched_target_lock']<=.5}
    assert len(verified)==score['unique_tracked_weed_contacts']
    data=np.load(folder/'trace.npz',allow_pickle=False)
    model=mujoco.MjSpec.from_zip(str(folder/'scene.mjz')).compile();d=mujoco.MjData(model)
    chassis=model.body('element/chassis').id
    xy=[]; angle=[]; tips=[]
    profile=load('robot_profile.json')
    geoms=[model.geom('element/'+a['pitch_joint']+'_tool_collision').id for a in profile['arms']]
    for q in data['qpos']:
        d.qpos[:]=q
        mujoco.mj_kinematics(model,d)
        xy.append(d.xpos[chassis,:2].copy());r=d.xmat[chassis].reshape(3,3)
        angle.append(float(np.arctan2(r[1,0],r[0,0]))); tips.append(d.geom_xpos[geoms].copy())
    xy=np.asarray(xy)
    lateral=xy[:,1]-params['goal_xy'][1]
    out=dict(sim_s=score['sim_s'],replay_samples=len(xy),replay_tip_max_error_m=float(np.max(np.linalg.norm(np.asarray(tips)-data['tip_xyz'],axis=-1))),
             signed_lateral_extent_m=[float(min(lateral)),float(max(lateral))],
             rms_lateral_error_m=float(np.sqrt(np.mean(lateral**2))),
             peak_abs_heading_deg=float(np.max(np.abs(np.rad2deg(angle)))),
             seen_by_any_camera={k:sum(plants[n]['category']==k for n in seen) for k in ['weed','crop']},
             unique_force_contacts=score['physical_root_contacts'], unique_proximate_lock_contacts=len(verified),
             confirmed_by_species={s:sum(plants[n]['species']==s for n in verified) for s in sorted({p['species'] for p in plants.values() if p.get('category')=='weed'})},
             counts=score['counts'],max_force_N=score['max_normal_force_N'], warnings=score['warnings'])
    if out['replay_tip_max_error_m']>1e-5:raise ValueError('Recorded tool geometry and replayed qpos disagree')
    (folder/'pass_audit.json').write_text(json.dumps(out,indent=2)+'\n')
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('folder',type=Path)
    print(json.dumps(audit(parser.parse_args().folder),indent=2))
