"""Import the genuine Blender/L-Py Inicio boom field into an Alamin MJCF archive.

Generate the input with the pinned Inicio branch's src/tools/export_sim_bundle.py
and scripts/boom_soybean_inicio.json; keep the full input bundle for provenance.
"""
import argparse
from collections import Counter
import json
import shutil
from pathlib import Path
import sys

import mujoco as mj
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from scene_pipeline.agriculture import compile_environment,load_bundle,sha256


def build(source,output):
    cfg=Path(__file__).with_name('boom_soybean_inicio.json')
    b=load_bundle(source)
    if json.loads(cfg.read_text())!=b['input_config']:raise ValueError('Input field differs from the boom soybean work order')
    output.mkdir(parents=True,exist_ok=False)
    env,m=compile_environment(b,source)
    shutil.copy2(source/b['terrain']['file'],output/b['terrain']['file'])
    width=.70;track=2.44631;root_radius=.008;root_height=.025
    spawn=[-6.5,0.];goal=[12.,0.];centres=np.array([-track/2,track/2])
    semantics={name:int(i) for i,name in b['class_names'].items()}
    category=Counter();species=Counter();swept={'crop':[],'weed':[]}
    for k,obj in m['instances'].items():
        if obj.get('category') not in ('crop','weed'):continue
        kind=obj['category'];category[kind]+=1;species[obj['species']]+=1
        x,y,z=obj['position_m']
        # Each root is a dedicated collision proxy. Only blade geoms with bit
        # eight in their conaffinity see it. No wheel or foliage forces are added.
        name=k+'_root_contact'
        env.worldbody.add_geom(name=name,type=mj.mjtGeom.mjGEOM_CYLINDER,
             pos=[x,y,z+root_height/2],size=[root_radius,root_height/2,0],group=3,
             contype=8,conaffinity=0,mass=0,rgba=[0,0,0,0])
        m['geom_labels'][name]={'instance':k,'class_id':semantics[kind+'_stem']}
        obj['root_geom']=name
        if spawn[0]<=x<=goal[0] and float(np.min(abs(y-centres)))<=width/2+root_radius:
            swept[kind].append(k)
    env.add_texture(name='field_sky',type=mj.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mj.mjtBuiltin.mjBUILTIN_GRADIENT,rgb1=[.35,.57,.8],rgb2=[.86,.88,.83],width=256,height=1536)
    archive=output/'environment.mjz'
    env.to_zip(str(archive))
    model=mj.MjSpec.from_zip(str(archive)).compile()
    rows=sorted((r for r in b['rows'] if r['id'].startswith('soybean')),key=lambda r:r['endpoints_m'][0][1])
    row_y=[r['endpoints_m'][0][1] for r in rows]
    if len(rows)!=8 or max(abs(np.diff(row_y)-.762))>.015:raise ValueError(f'Unexpected measured row centres {row_y}')
    roots=[k for k,n in m['instances'].items() if 'root_geom' in n]
    if len(roots)!=sum(category.values()) or not all(model.geom(k+'_root_contact').contype==8 for k in roots):
        raise ValueError('Plant-to-contact mapping failed MuJoCo reload')
    track_exposure=dict(track_centres_y_m=centres.tolist(),track_width_m=width,root_radius_m=root_radius,
        sweep_centerline_x_m=[spawn[0],goal[0]],crop_roots=len(swept['crop']),weed_roots=len(swept['weed']),
        crop_rows=dict(Counter(m['instances'][k]['row_id'] for k in swept['crop'])),instance_ids=swept,
        method='Straight centred drive. A root cylinder overlaps a swept lateral strip at a track edge or inside. This is geometric exposure, distinct from measured blade contact or plant mortality.')
    task=dict(id='boom_soy_8x30',seed=b['resolved_config']['seed'],spawn=dict(position_m=spawn,yaw_rad=0.),goal_xy=goal,
        units='metres',direction='+X',row_pitch_m=.762,rows=rows)
    field_geometry=dict(plants_by_category=dict(category),plants_by_species=dict(species),row_centres_y_m=row_y,
        median_measured_pitch_m=float(np.median(np.diff(row_y))),row_extent_x_m=[min(r['endpoints_m'][0][0] for r in rows),max(r['endpoints_m'][1][0] for r in rows)],
        metric_input_bounds=b['terrain']['bounds_m'],terrain_cell_m=b['terrain']['cell_m'],native_geoms=model.ngeom,
        native_meshes=model.nmesh,root_radius_m=root_radius,root_height_m=root_height,
        nominal_track_exposure=track_exposure)
    m.update(domain='soybean',field_geometry=field_geometry,producer_revision=b['provenance']['inicio_revision'])
    producer=dict(input_bundle_sha256=sha256(source/'bundle.json'),environment_sha256=sha256(archive),
                  config_sha256=sha256(cfg),inicio_revision=b['provenance']['inicio_revision'],blender=b['provenance']['blender_version'],
                  exporter_sha256=b['provenance']['exporter_sha256'],workers=b['provenance']['generation_workers'],
                  geometry_reproducibility=b['provenance']['geometry_reproducibility'],seed=task['seed'],
                  source_assets_verified=len(b['sha256']),scale_conversion='Inicio exporter converts world-space Blender vertices to metres by dividing by 10.',
                  adapter='Alamin scene_pipeline.agriculture.compile_environment preserves each exported terrain, plant mesh, ID and class. Added root sensor cylinders and sky only.')
    for filename,payload in [('manifest',m),('task',task),('generation',dict(domain='soybean',spawn=task['spawn'],seed=task['seed'])),
                             ('field_audit',dict(**field_geometry,provenance=producer))]:
        (output/(filename+'.json')).write_text(json.dumps(payload,indent=2)+'\n')
    print(json.dumps(dict(counts=dict(category),species=dict(species),row_y=row_y,crop_exposure=len(swept['crop']),geoms=model.ngeom)),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('source',type=Path);parser.add_argument('output',type=Path)
    args=parser.parse_args();build(args.source,args.output)
