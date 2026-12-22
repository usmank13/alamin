#!/usr/bin/env python3
"""Build a portable two-plot soybean navigation environment from local Inicio assets.

MUJOCO_GL=egl .venv/bin/python scripts/build_two_fields.py --output outputs/two_fields_corner
"""
import argparse
import copy
import json
import math
import os
from pathlib import Path
import shutil
import sys

os.environ.setdefault('MUJOCO_GL', 'egl')
import mujoco
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'src'))
from scene_pipeline import polyhaven
from scene_pipeline.agriculture import compile_environment, compose_robot, load_bundle, sha256
from scene_pipeline.navigation import add_cameras
from scene_pipeline.robot_skin import reskin
from scene_pipeline.inspection import scene_page
from sim_harness.export import export_mujoco
from sim_harness.scene import _read_spec, load_scene
from build_outdoor_scene import glb_prop, yawq
from john_deere_asset import TRACTOR as JOHN_DEERE, METADATA as JOHN_DEERE_METADATA, prepare as prepare_john_deere

# 10 m of headland west of the west plot: a 3.5 m K-turn fits past its end.
BOUNDS = np.array([[-28., -14.], [14., 36.]])
PLOTS = [dict(id='west', centre_m=[-14., 0.], yaw_deg=0,
              bounds_m=[[-18., -2.7], [-10., 2.7]]),
         dict(id='east', centre_m=[5., 23.], yaw_deg=90,
              bounds_m=[[2.3, 19.], [7.7, 27.]])]
ROAD_WIDTH = 3.6
PLOT_GAP = float(np.linalg.norm(np.array(PLOTS[1]['bounds_m'][0]) - PLOTS[0]['bounds_m'][1]))


def rotation(yaw):
    angle = math.radians(yaw)
    return np.array([[math.cos(angle), -math.sin(angle)],
                     [math.sin(angle), math.cos(angle)]])


def plot_coordinates(x, y, plot):
    r = rotation(plot['yaw_deg'])
    dx, dy = x-plot['centre_m'][0], y-plot['centre_m'][1]
    return r[0,0]*dx+r[1,0]*dy, r[0,1]*dx+r[1,1]*dy


def reference_route():
    # Tangent straight segments and a 4 m radius left turn, sampled at <= 0.1 m.
    horizontal = np.column_stack((np.linspace(-16.5, 1, 176), np.zeros(176)))
    angle = np.linspace(-np.pi/2, 0, 64)
    corner = np.column_stack((1+4*np.cos(angle), 4+4*np.sin(angle)))
    vertical = np.column_stack((np.full(216, 5.), np.linspace(4, 25.5, 216)))
    return np.concatenate((horizontal, corner[1:], vertical[1:]))


def road_distance(x, y):
    horizontal = np.hypot(x-np.clip(x, -10.4, 1), y)
    angle = np.clip(np.arctan2(y-4, x-1), -np.pi/2, 0)
    corner = np.hypot(x-(1+4*np.cos(angle)), y-(4+4*np.sin(angle)))
    vertical = np.hypot(x-5, y-np.clip(y, 4, 19.4))
    return np.minimum(np.minimum(horizontal, corner), vertical)


def road_fade(x, y):
    return np.clip((x+10.4)/.8, 0, 1) * np.clip((19.4-y)/.8, 0, 1)


def surface(x, y):
    """Continuous soil surface; rotated furrows and ruts follow the curved road."""
    x, y = np.broadcast_arrays(np.asarray(x), np.asarray(y))
    z = .012 * np.sin(.7*x) * np.sin(.8*y) + .005 * np.sin(3*x+2*y)
    for plot in PLOTS:
        along, across = plot_coordinates(x, y, plot)
        weight = np.clip((4.15-abs(along))/.3, 0, 1) * np.clip((2.85-abs(across))/.3, 0, 1)
        z += weight * .025 * (np.cos(2*np.pi*(across-.381)/.762)-1)
    distance = road_distance(x, y)
    road = np.clip((ROAD_WIDTH/2+.2-distance)/.4, 0, 1) * road_fade(x, y)
    return z - road * .018 * np.exp(-((distance-.85)/.18)**2)


def samples(axis, step):
    return int(round((BOUNDS[1, axis]-BOUNDS[0, axis])/step)) + 1


SKY, SKY_YAW = 'meadow_2', math.radians(251)  # puts the sun in the south-west, behind a camera following the route


def grass_colour(panorama):
    """The sky panorama's meadow, just below its horizon: the scene's grass is tinted to it so the two meet."""
    h = panorama.shape[0]
    return panorama[int(h*.55):int(h*.66)].reshape(-1, 3).mean(0)


def tinted(asset, x, y, panorama, cm_per_px=1.):
    """A grass texture's detail in the panorama's grass colour."""
    rgb = polyhaven.tiled(asset, x, y, cm_per_px)
    return rgb * (grass_colour(panorama)/rgb.reshape(-1, 3).mean(0)).astype(np.float32)


def landscape_texture(path, panorama):
    """Ground colour at 1 cm/px, from scanned textures laid in world metres."""
    rng = np.random.default_rng(19)
    x, y = np.meshgrid(np.linspace(*BOUNDS[:, 0], samples(0, .01), dtype=np.float32),
                       np.linspace(*BOUNDS[::-1, 1], samples(1, .01), dtype=np.float32))
    # Patchiness a few metres across hides the textures' repeat.
    broad = gaussian_filter(rng.normal(0, 1, (x.shape[0]//10+1, x.shape[1]//10+1)), 25)
    broad = np.kron(broad/broad.std(), np.ones((10, 10)))[:x.shape[0], :x.shape[1], None].astype(np.float32)
    turned = rotation(37).astype(np.float32)
    mix = np.clip(.5+.35*broad, 0, 1)
    rgb = (tinted('leafy_grass', x, y, panorama)*mix
           + tinted('sparse_grass', turned[0, 0]*x+turned[0, 1]*y, turned[1, 0]*x+turned[1, 1]*y, panorama)*(1-mix)) * (1+.06*broad)
    soil = polyhaven.tiled('farm_soil', x, y)
    for plot in PLOTS:
        along, across = plot_coordinates(x, y, plot)
        mask = (np.clip((4.1-abs(along))/.2, 0, 1) * np.clip((2.8-abs(across))/.2, 0, 1))[..., None]
        furrow = 1 + .1*np.cos(2*np.pi*(across-.381)/.762)[..., None]
        rgb = rgb*(1-mask) + soil*furrow*mask
    distance = road_distance(x, y)
    edge_noise = .055 * np.sin(9*x+7*y) + .035 * np.sin(23*x+19*y)
    road = (np.clip((ROAD_WIDTH/2 + edge_noise-distance)/.16, 0, 1) * road_fade(x, y))[..., None]
    # Pale compacted wheel tracks with a darker centre strip.
    tracks = np.exp(-((distance-.85)/.28)**2)[..., None]
    rgb = rgb*(1-road) + polyhaven.tiled('park_dirt', x, y)*(1.08+.14*tracks)*road
    # Gravel parking pull-off joins the south shoulder.
    pull_off = np.clip((1-np.sqrt(((x+1)/5.5)**2 + ((y+5.5)/6.)**2))/.06, 0, 1)[..., None]
    rgb = rgb*(1-pull_off) + polyhaven.tiled('gravel_ground_01', x, y)*pull_off
    Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).save(path)


def add_surroundings(spec, out, panorama):
    """Grass to the horizon, the panorama as the sky, and its sun as the light."""
    side = 8.  # one repeat of the outer grass: both grasses, mixed in patches that wrap
    x, y = np.meshgrid(np.linspace(0, side, 2048, endpoint=False, dtype=np.float32), np.linspace(0, side, 2048, endpoint=False, dtype=np.float32))
    mix = (.5+.35*np.sin(2*np.pi*x/side)*np.sin(2*np.pi*y/side))[..., None]
    grass = tinted('leafy_grass', x, y, panorama, .4)*mix + tinted('sparse_grass', x+.7, y+1.3, panorama, .4)*(1-mix)
    Image.fromarray(np.clip(grass, 0, 255).astype(np.uint8)).save(out/'outer_grass.png')
    Image.fromarray(polyhaven.skybox(panorama, SKY_YAW)).save(out/'sky.png')
    for name in ('outer_grass.png', 'sky.png'):
        spec.assets[name] = (out/name).read_bytes()
    spec.add_texture(name='outer_grass', type=mujoco.mjtTexture.mjTEXTURE_2D, file='outer_grass.png')
    material = spec.add_material(name='outer_grass', specular=0, shininess=0, texrepeat=[600/side, 600/side])
    material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = 'outer_grass'
    # Visual only, under the terrain's deepest furrow; the terrain is still all that carries the rover.
    spec.worldbody.add_geom(name='outer_grass', type=mujoco.mjtGeom.mjGEOM_PLANE, size=[300, 300, 1],
                            pos=[*BOUNDS.mean(0), -.1], material='outer_grass', contype=0, conaffinity=0, group=2)
    spec.add_texture(name='sky', type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, file='sky.png',
                     gridsize=[4, 3], gridlayout='.U..LFRB.D..')
    azimuth, elevation = polyhaven.sun(panorama)
    azimuth += SKY_YAW
    sun = next(iter(spec.lights))
    sun.dir = [-math.cos(elevation)*math.cos(azimuth), -math.cos(elevation)*math.sin(azimuth), -math.sin(elevation)]
    sun.diffuse = [.95, .9, .8]
    spec.visual.headlight.ambient = [.4, .43, .47]  # sky fill
    spec.visual.headlight.diffuse = [.1, .1, .1]
    spec.visual.headlight.specular = [0, 0, 0]


def add_ground_visual(spec, xs, ys, z, texture):
    x, y = np.meshgrid(xs, ys)
    vertices = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
    a = np.arange(z.size).reshape(z.shape)[:-1, :-1].ravel()
    n = len(xs)
    faces = np.concatenate((np.column_stack((a, a+1, a+n)), np.column_stack((a+1, a+n+1, a+n))))
    uv = np.column_stack(((x.ravel()-xs[0])/(xs[-1]-xs[0]), (y.ravel()-ys[0])/(ys[-1]-ys[0])))
    spec.add_mesh(name='ground_visual', uservert=vertices.ravel(), userface=faces.ravel(),
                  usertexcoord=uv.ravel(), userfacetexcoord=faces.ravel(),
                  inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL, maxhullvert=64)
    spec.assets['ground.png'] = texture.read_bytes()
    spec.add_texture(name='ground_color', type=mujoco.mjtTexture.mjTEXTURE_2D,
                     file='ground.png', vflip=True)
    material = spec.add_material(name='ground_material', specular=0, shininess=0)
    material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = 'ground_color'
    spec.worldbody.add_geom(name='ground_visual', type=mujoco.mjtGeom.mjGEOM_MESH,
                            meshname='ground_visual', material='ground_material',
                            contype=0, conaffinity=0, group=2, mass=0)
    next(g for g in spec.geoms if g.name == 'terrain').group = 3


def add_plants(spec, manifest, bundle, root):
    """Share source mesh assets across four tiles, retaining individual plant IDs."""
    crops, source_manifest = compile_environment(bundle, root)
    crops.delete(next(g for g in crops.geoms if g.name == 'terrain'))
    for light in list(crops.lights):
        crops.delete(light)
    spec.attach(crops, prefix='crops/', frame=spec.worldbody.add_frame())
    source_geoms = {g.name.removeprefix('crops/'): g for g in spec.geoms if g.name.startswith('crops/')}
    for tile in range(4):
        layout = PLOTS[tile//2]
        plot = layout['id']
        r = rotation(layout['yaw_deg'])
        centre = np.asarray(layout['centre_m']) + r @ [-2 if tile%2 == 0 else 2, 0]
        for item in bundle['instances']:
            identity = f'{plot}_{tile%2}_{item["id"]}'
            old = np.asarray(item['position_m'])
            xy = r @ old[:2] + centre
            new = np.array([*xy, surface(*xy)])
            shift = new - np.array([*(r @ old[:2]), old[2]])
            record = copy.deepcopy(source_manifest['instances'][item['id']])
            record.update(id=identity, position_m=new.tolist(), plot_id=plot)
            if record.get('row_id'):
                record['row_id'] = f'{plot}_{record["row_id"]}'
            manifest['instances'][identity] = record
            for i, _ in enumerate(item['meshes']):
                original_name = f'{item["id"]}_{i}'
                geom = source_geoms[original_name]
                name = f'{identity}_{i}'
                if tile == 0:
                    geom.name = name
                    geom.pos = shift
                else:
                    geom = spec.worldbody.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_MESH,
                        meshname=geom.meshname, rgba=geom.rgba, pos=shift, quat=yawq(layout['yaw_deg']),
                        contype=0, conaffinity=0, mass=0, group=2)
                manifest['geom_labels'][name] = dict(instance=identity, class_id=item['meshes'][i].get('class_id', 0))
    for layout in PLOTS:
        for row in bundle['rows']:
            ends = np.array(row['endpoints_m'], dtype=float)
            ends[0, 0] -= 2
            ends[1, 0] += 2
            ends = ends @ rotation(layout['yaw_deg']).T + layout['centre_m']
            manifest['rows'].append(dict(id=f"{layout['id']}_{row['id']}",
                                        plot_id=layout['id'], endpoints_m=ends.tolist()))


def vegetation(tree, seed):
    """Irregular leafy crowns and visible woody branches; rigid navigation proxies."""
    rng = np.random.default_rng(seed)
    spec = mujoco.MjSpec()
    body = spec.worldbody.add_body(name='root')
    height = 5.8 if tree else 1.25
    if tree:
        body.add_geom(name='trunk', type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                      fromto=[0, 0, 0, .12, 0, 3.8], size=[.19, 0, 0], rgba=[.25, .18, .11, 1])
        for i in range(9):
            angle = i * 2.4
            end = [1.2*math.cos(angle), 1.2*math.sin(angle), 3.5 + rng.uniform(0, 1)]
            body.add_geom(name=f'branch_{i}', type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                          fromto=[.08, 0, 2.3 + .12*i, *end], size=[.055, 0, 0],
                          rgba=[.28, .21, .13, 1], contype=0, conaffinity=0, group=2)
    else:
        body.add_geom(name='bush_collision', type=mujoco.mjtGeom.mjGEOM_ELLIPSOID,
                      pos=[0, 0, .5], size=[.85, .7, .55], group=3, rgba=[0, 0, 0, 0])
    # Each crown combines many small leaf sprays instead of smooth green spheres.
    for shade in range(4):
        verts, faces = [], []
        for _ in range(900 if tree else 250):
            p = rng.normal(size=3)
            p /= max(1, np.linalg.norm(p))
            p *= [2, 1.7, 1.55] if tree else [.95, .8, .65]
            p += [0, 0, height-1.55 if tree else .65]
            u = rng.normal(size=3); u /= np.linalg.norm(u)
            v = np.cross(u, rng.normal(size=3)); v /= np.linalg.norm(v)
            length = rng.uniform(.10, .24) if tree else rng.uniform(.06, .13)
            u *= length; v *= length * .6
            start = len(verts)
            verts.extend([p-u, p+v, p+u, p-v, p+[0, 0, .025]])
            faces.extend([[start+j, start+(j+1)%4, start+4] for j in range(4)])
        spec.add_mesh(name=f'leaves_{shade}', uservert=np.asarray(verts).ravel(),
                      userface=np.asarray(faces).ravel(), maxhullvert=32,
                      inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
        body.add_geom(name=f'leaves_{shade}', type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f'leaves_{shade}',
                      rgba=[.16+.025*shade, .25+.035*shade, .065+.015*shade, 1],
                      contype=0, conaffinity=0, group=2)
    return spec


def add_prop(spec, manifest, child, name, xy, yaw=0):
    z = float(surface(*xy))
    for i, geom in enumerate(child.geoms):
        geom.name = f'geom_{i}'
        manifest['geom_labels'][f'{name}/geom_{i}'] = dict(instance=name, class_id=9)
    spec.attach(child, prefix=name+'/', frame=spec.worldbody.add_frame(pos=[*xy, z], quat=yawq(yaw)))
    manifest['instances'][name] = dict(id=name, category='obstruction', position_m=[*xy, z])


def check_scene(model, data, profile, route):
    """Check full robot footprint along the route and passive stability at spawn."""
    initial = data.qpos.copy()
    root = model.joint('element/root').qposadr[0]
    hits = set()
    low, high = np.asarray(profile['footprint_xy_m'])
    radius = float(np.max(np.linalg.norm([[x,y] for x in (low[0],high[0]) for y in (low[1],high[1])], axis=1)))
    # A swept enclosing disc gives a conservative XY clearance for all headings.
    for geom in range(model.ngeom):
        name = model.geom(geom).name or ''
        if name.startswith('element/') or name == 'terrain' or not (model.geom_contype[geom] or model.geom_conaffinity[geom]):
            continue
        centre = data.geom_xpos[geom, :2]
        # Bounding sphere is intentionally conservative for the parked tractor.
        clearance = np.linalg.norm(np.asarray(route) - centre, axis=1) - radius - model.geom_rbound[geom]
        if np.any(clearance < .15):
            hits.add(name)
    if hits:
        raise ValueError(f'Route clearance failed: {sorted(hits)}')
    mujoco.mj_step(model, data, nstep=1500)
    stable = bool(np.isfinite(data.qpos).all() and not any(w.number for w in data.warning)
                  and data.body('element/chassis').xmat.reshape(3,3)[2,2] > .98)
    drift = float(np.linalg.norm(data.qpos[root:root+2]-initial[root:root+2]))
    if not stable or drift > .15:
        raise ValueError(f'Robot settling failed: stable={stable}, drift={drift}')
    data.qpos[:] = initial
    data.qvel[:] = 0
    data.time = 0
    mujoco.mj_forward(model, data)
    return dict(passed=True, physics_seconds=3, spawn_drift_m=drift,
                route_samples=len(route), route_obstacle_clearance_passed=True,
                physics_warnings=0, autonomous_navigation_tested=False)


def previews(out, model, data):
    option = mujoco.MjvOption(); option.geomgroup[3:] = 0
    with mujoco.Renderer(model, height=720, width=1280) as renderer:
        for name, lookat, distance, azimuth, elevation in (
                ('overview', [-3, 10, 0], 49, 115, -62),
                ('road', [1, 5, 1], 27, 145, -40),
                ('tractor', [-1, -8, 1.5], 16, 210, -25),
                ('west_plot', [-14, 0, 0], 10, 135, -42)):
            camera = mujoco.MjvCamera(); camera.lookat[:] = lookat
            camera.distance, camera.azimuth, camera.elevation = distance, azimuth, elevation
            renderer.update_scene(data, camera, scene_option=option)
            Image.fromarray(renderer.render()).save(out/f'{name}.png')
        renderer.update_scene(data, 'element/nav_front', scene_option=option)
        Image.fromarray(renderer.render()).save(out/'nav_front.png')
    shutil.copy(out/'overview.png', out/'preview.png')


def build(source, tractor, out, rhizome):
    source, tractor, out = Path(source), Path(tractor), Path(out)
    john_deere = tractor.resolve() == JOHN_DEERE.resolve()
    if john_deere:
        prepare_john_deere()
    bundle = load_bundle(source/'bundle')
    profile = json.loads((source/'robot_profile.json').read_text())
    if not tractor.is_file():
        raise FileNotFoundError(tractor)
    out.mkdir(parents=True, exist_ok=False)
    xs, ys = np.linspace(*BOUNDS[:,0], samples(0, .1)), np.linspace(*BOUNDS[:,1], samples(1, .1))
    x, y = np.meshgrid(xs, ys); z = surface(x, y)
    np.savez_compressed(out/'terrain.npz', elevation_m=z)
    empty = dict(terrain=dict(file='terrain.npz', bounds_m=BOUNDS.tolist()), instances=[],
                 rows=[], class_names={**bundle['class_names'], '9': 'obstruction'})
    spec, manifest = compile_environment(empty, out)
    panorama = polyhaven.sky(SKY)
    landscape_texture(out/'ground.png', panorama)
    skirt = z.copy()  # the drawn ground dips to the outer grass at its rim, so no lip shows
    skirt[[0, -1]] = skirt[:, [0, -1]] = -.1
    add_ground_visual(spec, xs, ys, skirt, out/'ground.png')
    add_surroundings(spec, out, panorama)
    add_plants(spec, manifest, bundle, source/'bundle')
    # Nothing collides within a plot's K-turn reach: 6 m past the row ends, 4.5 m to the sides.
    props = [('oak_inside_corner', True, [-1, 5]), ('oak_north', True, [12.5, 9]),
             ('bush_1', False, [-7, 8]), ('bush_2', False, [-7, -8.5]),
             ('bush_3', False, [0, 10]), ('bush_4', False, [13, 17]),
             ('bush_5', False, [-19, 8]), ('bush_6', False, [-4, 27])]
    for i, (name, tree, xy) in enumerate(props):
        add_prop(spec, manifest, vegetation(tree, 40+i), name, xy)
    tractor_mjz = Path(glb_prop(tractor, JOHN_DEERE_METADATA['length_m'] if john_deere else 4.2, out/'props/tractor.mjz'))
    add_prop(spec, manifest, _read_spec(tractor_mjz), 'parked_tractor', [-1, -8], 75)
    license_file = tractor.parent/'tractor_LICENSE.txt' if john_deere else tractor.parents[2]/'License.txt'
    shutil.copy(license_file, out/'props/tractor_LICENSE.txt')
    if john_deere:
        shutil.copy(tractor.with_suffix('.json'), out/'props/tractor.json')
        manifest['instances']['parked_tractor'].update(JOHN_DEERE_METADATA)
    spec.visual.quality.shadowsize = 4096
    spawn = dict(position_m=[-16.5, 0.], yaw_rad=0.)
    # Keep the robot-only bundle free of navigation cameras so run_legacy_agent_nav can add its own rig.
    reskin(_read_spec(source/'robot.mjz'), rhizome).to_zip(str(out/'robot.mjz'))
    (out/'robot_profile.json').write_text(json.dumps(profile, indent=2)+'\n')
    robot = _read_spec(out/'robot.mjz')
    add_cameras(robot, profile, dict(cameras=['front', 'rear']))
    composed, model, data = compose_robot(spec, robot, profile, spawn, BOUNDS)
    route = reference_route()
    report = check_scene(model, data, profile, route)
    export_mujoco(composed, data, out/'scene.mjz')
    spec.to_zip(str(out/'environment.mjz'))
    # Exercise the portable archive loader, including its saved initial state.
    portable, restored = load_scene(out/'scene.mjz')
    # MJCF serializes state floats to six significant digits.
    np.testing.assert_allclose(restored.qpos, data.qpos, atol=1e-6)
    assert portable.ngeom == model.ngeom
    del portable, restored
    manifest.update(plots=PLOTS, road=dict(width_m=ROAD_WIDTH, centreline_m=route.tolist()))
    mission = dict(start=spawn, goal=dict(position_m=[5, 25.5], yaw_rad=math.pi/2, tolerance_m=.6),
                   plot_gap_m=PLOT_GAP, road_width_m=ROAD_WIDTH,
                   reference_waypoints_m=np.concatenate((route[::10], route[-1:])).tolist(),
                   instruction='Leave the west soybean plot, follow the dirt road past the parked tractor and turn left around the tree, enter the northeast soybean plot with north-south rows, and stop near its far end. Stay on the road between plots and avoid vegetation and equipment.')
    reference_drive = dict(seconds=240, controller=dict(
        perception='none', waypoints=[dict(xy=xy) for xy in mission['reference_waypoints_m']],
        parameters=dict(auto_speed_max_ms=.3, arrival_distance=.15)))
    provenance = dict(source=str(source.resolve()), bundle_sha256=sha256(source/'bundle/bundle.json'),
                      tractor_sha256=sha256(tractor),
                      tractor_license='CC BY 4.0, Daan van Leeuwen' if john_deere else 'Kenney Car Kit, CC0', seed=19)
    generation = dict(domain='agriculture', spawn=spawn, provenance=provenance,
                      limitations=['Rigid soil and tires; uncalibrated robot dynamics.',
                                   'Crops and foliage are visual; tree trunks, bush envelopes and tractor hull collide.',
                                   'Scanned ground textures and sky (Poly Haven, CC0); procedural trees.',
                                   'Tractor appearance uses RGB only; collision is one conservative hull, with no tractor drivetrain.',
                                   'Repeated source plant tiles; terrain outside the supplied bounds is undefined.'])
    report.update(plots=2, rows=len(manifest['rows']), crop_count=sum(v.get('category')=='crop' for v in manifest['instances'].values()),
                  plot_edge_gap_m=PLOT_GAP, road_width_m=ROAD_WIDTH, archive_reload_passed=True, geoms=model.ngeom)
    for filename, value in [('manifest.json', manifest), ('generation.json', generation),
                            ('mission.json', mission), ('reference_drive.json', reference_drive),
                            ('validation.json', report)]:
        (out/filename).write_text(json.dumps(value, indent=2)+'\n')
    previews(out, model, data)
    scene_page(out)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=REPO/'outputs/soybean30_early_gen3')
    parser.add_argument('--tractor', type=Path, default=JOHN_DEERE)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--rhizome', type=Path, default=os.environ.get('RHIZOME_ROOT'), required='RHIZOME_ROOT' not in os.environ,
                        help='rhizome checkout: the robot wears its production meshes and colours')
    args = parser.parse_args()
    build(args.source, args.tractor, args.output, args.rhizome)
