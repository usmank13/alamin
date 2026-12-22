import json
import os
from pathlib import Path

os.environ.setdefault('MUJOCO_GL','osmesa')

import h5py
import mujoco
import numpy as np
import pytest

from scene_pipeline.agriculture import (build_robot, compile_bundle, compile_environment,
    compose_robot, load_bundle, sha256)
from scene_pipeline.agriculture_drive import drive_config, run, wheel_targets
from scene_pipeline.contracts import PipelineError, write_json
from sim_harness.scene import load_scene


@pytest.fixture
def bundle(tmp_path):
    root=tmp_path/'source';root.mkdir();(root/'meshes').mkdir()
    np.savez_compressed(root/'terrain.npz',elevation_m=np.zeros((41,61),dtype=np.float32))
    # A visible crop under the first camera with separate semantic identity.
    points=np.array([[-.4,.4,0],[.1,.4,0],[-.2,.9,0],[-.2,.62,.25]])
    faces=np.array([[0,2,1],[0,1,3],[1,2,3],[2,0,3]])
    np.savez_compressed(root/'meshes/plant.npz',vertices=points,faces=faces)
    mesh=dict(file='meshes/plant.npz',rgba=[.1,.8,.1,1],class_id=2,bounds_m=[points.min(0).tolist(),points.max(0).tolist()])
    wheels=[]
    for x,fore in ((.4155,'front'),(-.4155,'rear')):
        for y,side in ((.8382,'left'),(-.8382,'right')):
            wheels.append(dict(id=f'{fore}_{side}',center_m=[x,y,-.6667],radius_m=.1714,half_width_m=.06,meshes=[]))
    cameras={f'raptor_30_{i+1}':dict(position_m=[-.18,y,-.299],quaternion_wxyz=[1,0,0,0],
                                  optics=dict(sensor_width_mm=36,sensor_height_mm=20.25,lens_mm=18.97))
             for i,y in enumerate((.622,.1397,-.1397,-.622))}
    record=dict(schema_version=1,kind='inicio_sim_bundle',units='metres',up_axis='Z',
                robot=dict(type='RAPTOR_30',track_width_m=1.6764,wheels=wheels,cameras=cameras,meshes=[]),
                terrain=dict(file='terrain.npz',bounds_m=[[-3,-2],[3,2]]),
                instances=[dict(id='plant_0',category='crop',species='soybean',growth_stage=.3,
                                meshes=[mesh],position_m=[-.2,.62,0])],
                rows=[dict(id='soybean_row_0',endpoints_m=[[-2,.62],[2,.62]])],
                class_names={'0':'background','2':'crop_foliage','4':'occlusion'},
                input_config={},resolved_config={},provenance={'inicio_revision':'fixture'},limitations=[])
    record['sha256']={str(p.relative_to(root)):sha256(p) for p in root.rglob('*.npz')}
    write_json(root/'bundle.json',record)
    return root,record


def composed(bundle, spawn=None):
    root,record=bundle
    environment,_=compile_environment(record,root)
    robot,profile=build_robot(record,root)
    spec,model,data=compose_robot(environment,robot,profile,spawn or {},np.asarray(record['terrain']['bounds_m']))
    return spec,model,data,profile


@pytest.mark.parametrize('v,w',[(.25,0),(-.25,0),(0,.35)])
def test_wheels_move_physical_base_and_stop(bundle,v,w):
    _,model,data,profile=composed(bundle)
    mujoco.mj_step(model,data,nstep=500)
    initial=data.body('element/chassis').xpos.copy()
    target,_=wheel_targets(profile,v,w)
    data.ctrl[:]=target
    mujoco.mj_step(model,data,nstep=1000)
    position=data.body('element/chassis').xpos.copy()
    if v:
        assert (position[0]-initial[0])*np.sign(v)>.15
        assert abs(position[1]-initial[1])<.03
    else:
        rotation=data.body('element/chassis').xmat.reshape(3,3)
        # Skid steering has slip; this prototype checks direction and a visible
        # turn, not calibrated chassis yaw-rate tracking.
        assert np.arctan2(rotation[1,0],rotation[0,0])>np.radians(5)
    data.ctrl[:]=0
    mujoco.mj_step(model,data,nstep=1000)
    assert np.linalg.norm(data.qvel[:3])<.025
    assert np.isfinite(data.qpos).all()
    assert not any(w.number for w in data.warning)


def test_asymmetric_heightfield_matches_ray_queries(bundle):
    root,record=bundle
    z=np.arange(15,dtype=np.float32).reshape(3,5)*.01-.12
    np.savez_compressed(root/'terrain.npz',elevation_m=z)
    record['terrain']['bounds_m']=[[-2,-1],[2,1]]
    spec,_=compile_environment(record,root)
    model=spec.compile();data=mujoco.MjData(model);mujoco.mj_forward(model,data)
    for x,y,expected in ((-1,-.5,-.085),(1,.5,-.015),(0,0,-.05)):
        distance=mujoco.mj_ray(model,data,np.array([x,y,2.]),np.array([0.,0.,-1.]),
                               np.array([1,0,0,0,0,0],dtype=np.uint8),1,-1,np.array([-1],dtype=np.int32))
        assert 2-distance==pytest.approx(expected,abs=1e-6)


def test_portable_capture_masks_intrinsics_and_replay_state(bundle,tmp_path):
    root,_=bundle
    scene=tmp_path/'scene';compile_bundle(root,scene)
    # Neither producer assets nor the exporter are needed after compilation.
    root.rename(tmp_path/'unavailable')
    output=tmp_path/'capture'
    result=run(scene,output,config={'seconds':.2,'commands':[{'time':0,'forward_mps':0,'yaw_rate_rps':0}],
                                   'camera':{'width':160,'height':90}},video=False)
    assert result['passed']
    rig=json.loads((output/'rig.json').read_text())
    with h5py.File(output/'data.h5') as f:
        assert len(f['state/time'])==21
        for name in rig['cameras']:
            camera=f['camera_'+name]
            np.testing.assert_allclose(camera['time'][:],[0,.1,.2],atol=1e-9)
            assert camera['rgb'].shape==(3,90,160,3)
            assert np.isfinite(camera['depth'][:]).all()
            assert set(np.unique(camera['semantic'][:]))<={0,2,4}
        first=f['camera_raptor_30_1']
        crop=first['semantic'][0]==2
        assert crop.sum()>20
        assert (first['instance'][0][crop]==1).all()
        # Crop is within 0.6m, rather than Inicio's tenfold Blender units.
        assert first['depth'][0][crop].max()<.65
        model,data=load_scene(output/'rollout_scene.mjz')
        data.qpos[:]=f['state/qpos'][-1];data.qvel[:]=f['state/qvel'][-1]
        mujoco.mj_forward(model,data)
        np.testing.assert_allclose(data.body('element/chassis').xpos,f['state/chassis_position'][-1],atol=1e-8)
    fx=rig['cameras']['raptor_30_1']['K'][0][0]
    assert fx==pytest.approx(18.97/36*160)
    # Post-rollout replay can reuse the compiled field without loading another
    # potentially large copy. Removing the archive makes that guarantee real.
    if __import__('shutil').which('ffmpeg'):
        from scene_pipeline.replay import video
        (output/'rollout_scene.mjz').rename(output/'unavailable_scene.mjz')
        replay=video(output,model=model)
        assert (output/'replay.mp4').stat().st_size>0
        assert replay['source_sha256']==sha256(output/'data.h5')


def test_bundle_integrity_and_placement_failures(bundle):
    root,record=bundle
    load_bundle(root)
    with pytest.raises(PipelineError,match='outside terrain'):
        composed(bundle,{'position_m':[2.8,0]})
    with (root/'terrain.npz').open('ab') as f:f.write(b'corruption')
    with pytest.raises(PipelineError) as exc:load_bundle(root)
    assert exc.value.code=='AGRICULTURE_CHECKSUM'
    record['sha256']={'../outside.npz':'x'};write_json(root/'bundle.json',record)
    with pytest.raises(PipelineError) as exc:load_bundle(root)
    assert exc.value.code=='AGRICULTURE_ASSET'


@pytest.mark.parametrize('config',[{'seconds':float('nan')},{'seconds':.011},
    {'commands':[{}]}, {'commands':{}}, [],
    {'commands':[dict(time=1,forward_mps=0,yaw_rate_rps=0)]},
    {'commands':[dict(time=0,forward_mps=float('inf'),yaw_rate_rps=0)]},
    {'camera':{'width':320,'height':240}}])
def test_invalid_drive_configs(config):
    with pytest.raises(PipelineError):drive_config(config)


def test_commands_clipped_and_capture_does_not_change_physics(bundle,tmp_path):
    root,_=bundle;scene=tmp_path/'scene';compile_bundle(root,scene)
    config={'seconds':.12,'camera':{'width':64,'height':36},'commands':[dict(time=0,forward_mps=10,yaw_rate_rps=-10)]}
    for tier in ('full','state'):
        run(scene,tmp_path/tier,config=config,tier=tier,video=False)
    with h5py.File(tmp_path/'full/data.h5') as a,h5py.File(tmp_path/'state/data.h5') as b:
        np.testing.assert_array_equal(a['state/qpos'][:],b['state/qpos'][:])
        np.testing.assert_allclose(a['commands/applied_twist'][0],[1,-1])


def test_render_recipe_has_field_bounds_and_contact_surface(bundle,tmp_path):
    from scene_pipeline.render import render_recipe
    root,_=bundle;scene=tmp_path/'scene';compile_bundle(root,scene)
    recipe=json.loads(render_recipe(scene).read_text())
    assert recipe['bounds_m']==[[-3,-2],[3,2]]
    assert 'rooms' not in recipe
    terrain=next(g for g in recipe['geoms'] if g['name']=='terrain')
    assert len(terrain['vertices'])==41*61
    assert len(terrain['faces'])==40*60*2
    assert all('collision' not in g['name'] for g in recipe['geoms'])


def test_packaged_prop_composes_and_survives_bundle_import(bundle,tmp_path):
    root,record=bundle
    xml='<mujoco><worldbody><body name="crate" pos="2 0 .15"><geom type="box" size=".15 .15 .15"/></body></worldbody></mujoco>'
    prop=mujoco.MjSpec.from_string(xml)
    (root/'props').mkdir();prop.to_zip(str(root/'props/crate.mjz'))
    record['sha256']['props/crate.mjz']=sha256(root/'props/crate.mjz')
    record['input_config']['simulation']={'props':[dict(name='crate',model='props/crate.mjz')]}
    write_json(root/'bundle.json',record)
    scene=tmp_path/'scene';compile_bundle(root,scene)
    manifest=json.loads((scene/'manifest.json').read_text())
    assert manifest['geom_labels']['crate/geom_0']==dict(instance='crate',class_id=9)
    second=tmp_path/'second';compile_bundle(scene/'bundle',second)
    model,_=load_scene(second/'scene.mjz')
    assert model.geom('crate/geom_0').id>=0


def test_wall_budget_produces_inspectable_failed_rollout(bundle,tmp_path):
    root,_=bundle;scene=tmp_path/'scene';compile_bundle(root,scene)
    report=run(scene,tmp_path/'capture',tier='state',video=False,timeout=1e-12)
    assert not report['passed']
    assert report['failure']=='Wall-clock budget exceeded'
    assert (tmp_path/'capture/index.html').exists()


def test_large_camera_frames_have_independent_compression_chunks(tmp_path):
    from scene_pipeline.dataset import Recorder,load_stream,inspect
    path=tmp_path/'capture.h5';recorder=Recorder(path,{})
    frame=np.random.default_rng(2).integers(0,256,(360,640,3),dtype=np.uint8)
    try:
        recorder.append('camera',0.,rgb=frame)
        recorder.append('camera',.1,rgb=255-frame)
    finally:recorder.close()
    with h5py.File(path) as f:
        assert f['camera/rgb'].chunks[0]==1
    np.testing.assert_array_equal(load_stream(path,'camera',1,2)['rgb'][0],255-frame)
    assert inspect(path)['camera']['samples']==2


def test_parallel_export_shares_custom_rig_and_physical_robot(bundle, tmp_path):
    pytest.importorskip('pxr.Usd')
    from pxr import Usd, UsdPhysics, UsdGeom
    from sim_harness.camera_rig import CameraSpec, CameraRig
    from sim_harness.runtime import open_runtime
    source, _ = bundle
    scene = tmp_path/'parallel'
    cameras = CameraRig((
        CameraSpec('mast', 81, 51, 70, 65, 35, 22, parent='chassis', modalities=('depth',)),
        CameraSpec('yard', 120, 64, 90, 90, 59.5, 31.5, position=(0,0,2), modalities=('rgb',)),
    ))
    compile_bundle(source, scene, engine='both', rig=cameras)
    isaac = json.loads((scene/'isaac.json').read_text())
    muj = json.loads((scene/'mujoco.json').read_text())
    assert isaac['rig'] == muj['rig'] and isaac['palette'] == muj['palette']
    assert isaac['palette']['4'] == ['occlusion', [255,255,255]]
    stage = Usd.Stage.Open(str(scene/isaac['stage']))
    assert UsdGeom.GetStageMetersPerUnit(stage) == 1
    assert len([p for p in stage.Traverse() if p.IsA(UsdGeom.Camera)]) == 2
    assert len([p for p in stage.Traverse() if p.IsA(UsdPhysics.RevoluteJoint)]) == 4
    assert UsdPhysics.ArticulationRootAPI.Get(stage,isaac['articulation'])
    with open_runtime(scene/'mujoco.json') as (runtime, _, _):
        frames = runtime.capture()
        assert frames['mast'].depth_m.shape == (51,81)
        assert frames['yard'].rgb.shape == (64,120,3)
        assert frames['mast'].rgb is None


def test_invalid_isaac_rig_leaves_output_retriable(bundle,tmp_path):
    pytest.importorskip('pxr.Usd')
    from sim_harness.camera_rig import CameraRig, CameraSpec
    source, _ = bundle
    scene = tmp_path/'retry'
    rig = CameraRig((CameraSpec('bad',8,8,5,5,4,4,parent='unknown'),))
    with pytest.raises(ValueError,match='mount'):
        compile_bundle(source,scene,engine='isaac',rig=rig)
    assert not scene.exists()


def test_vehicle_registry_selects_factory_for_both_exports(bundle, tmp_path, monkeypatch):
    from scene_pipeline import embodiments
    pytest.importorskip('pxr.Usd')
    root, record = bundle
    class Plugin:
        name = 'test_vehicle'

        def load(self):
            def build(bundle, source):
                spec, profile = build_robot(bundle, source)
                profile['test_source'] = 'registered plugin'
                return spec, profile
            return build

    monkeypatch.setattr(embodiments, 'entry_points', lambda group: [Plugin()])
    scene = tmp_path/'custom'
    compile_bundle(root, scene, simulation={'embodiment':'test_vehicle'}, engine='both')
    for filename in ('isaac.json','mujoco.json','robot_profile.json','generation.json'):
        assert json.loads((scene/filename).read_text())['embodiment'] == 'test_vehicle'
    assert json.loads((scene/'robot_profile.json').read_text())['test_source'] == 'registered plugin'
    with pytest.raises(PipelineError, match='unregistered'):
        compile_bundle(root,tmp_path/'missing',simulation={'embodiment':'test_vehicle'},embodiment='unregistered')
    assert not (tmp_path/'missing').exists()


def test_gen3_registry_on_terrain_without_embedded_vehicle(bundle, tmp_path, monkeypatch):
    from scene_pipeline.agriculture import validate
    pytest.importorskip('pxr.Usd')
    pytest.importorskip('dataclasses_json')
    from scene_pipeline.rhizome_gen3 import __file__ as builder
    from pxr import Usd, UsdPhysics

    checkout = Path(os.environ.get('RHIZOME_ROOT', Path(builder).resolve().parents[3]/'rhizome'))
    if not (checkout/'src/robot_description/viz/meshes/gen-3.0/body.bin').is_file():
        pytest.skip('Requires a Rhizome checkout with Gen 3 mesh assets')
    monkeypatch.setenv('RHIZOME_ROOT', str(checkout))
    source, record = bundle
    del record['robot']
    write_json(source/'bundle.json',record)
    scene = tmp_path/'gen3'
    compile_bundle(source,scene,engine='both')
    assert validate(scene)['passed']
    config = json.loads((scene/'isaac.json').read_text())
    assert config['embodiment'] == 'element_gen3'
    assert len(config['joints']) == 14
    assert len(config['rig']['cameras']) == 6
    stage = Usd.Stage.Open(str(scene/config['stage']))
    hinge = UsdPhysics.RevoluteJoint.Get(stage,config['joint_paths']['element/front_left'])
    assert str(hinge.GetBody0Rel().GetTargets()[0]) == config['parents']['rocker_left']
    group = UsdPhysics.CollisionGroup.Get(stage,'/World/Robot/filters/mask_2_1')
    assert group.GetPath() in group.GetFilteredGroupsRel().GetTargets()
    # Each arm has a tube and a flathead, both in the payload collision group.
    assert len(group.GetCollidersCollectionAPI().GetIncludesRel().GetTargets()) == 8
    arms = json.loads((scene/'robot_profile.json').read_text())['arms']
    assert np.allclose([a['position_chassis_m'][1] for a in arms],[.5461,.1397,-.1397,-.5461])
    assert all(len(a['blade_edge_pitch_frame_m']) == 4 for a in arms)
