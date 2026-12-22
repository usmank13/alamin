# MuJoCo and Isaac Sim backends

Alamin accepts the versioned Inicio simulation bundle produced by the Blender exporter. A single import can build MuJoCo and Isaac assets with a shared spawn, camera parameters, semantic IDs, terrain, plant meshes, wheel geometry and inertias. USD export requires the optional `usd` extra alongside the usual pipeline dependencies. The reference Isaac runtime is Isaac Sim 5.1 on Linux.

For a self-contained check without Inicio or Rhizome, use the
[rotor example](../README.md#run-a-physics-check). See the
[runtime contracts](contracts.md) for portable controllers and frame timing.

## Export and capture

From the Alamin checkout, use an Alamin Python environment for export and MuJoCo and the Isaac installation's Python for PhysX and RTX.

```sh
export PYTHONPATH="$PWD/src"
export MUJOCO_GL=egl
python -m scene_pipeline.cli agriculture import /path/to/inicio-bundle --embodiment element_gen3 --engine both --output /tmp/soybean
python -m scene_pipeline.cli validate /tmp/soybean
MUJOCO_GL=egl python -m sim_harness.runtime /tmp/soybean/mujoco.json --seconds 1 --archive /tmp/mj-capture
"$HOME/isaacsim/python.sh" -m sim_harness.runtime /tmp/soybean/isaac.json --seconds 1 --archive /tmp/isaac-capture
```

Both `agriculture import` and `agriculture generate` accept `--engine mujoco|isaac|both` and `--rig PATH`. MuJoCo is the default. Isaac writes a portable binary USD stage and a runtime manifest. List vehicle IDs with `pipeline agriculture embodiments`. Select one with `--embodiment` or the field configuration's `simulation.embodiment`. An explicit CLI selection wins. Without either setting, an existing bundle keeps its declared robot type. Terrain-only bundles default to `element_gen3`.

The Gen 3 factory uses the Rhizome checkout next to Alamin or one selected with `RHIZOME_ROOT`. Install the pipeline, rhizome and usd extras for export. It resolves `gen-3.0` with `raptor_4x_30in_gen3` and uses its four arm mounts, wheel geometry, front and rear navigation cameras, and four crop camera frames. Camera intrinsics and dynamics are nominal. Select `raptor_30` to use the assembly embedded in an older Inicio field bundle.

To add a wheeled vehicle, publish a Python factory under the `alamin.embodiments` entry-point group. The entry-point name is the selectable ID. The callable accepts the parsed bundle and bundle directory and returns a MuJoCo MjSpec and the vehicle profile. The agricultural field composer expects a floating root named `chassis`, wheel IDs, wheel centers, radii, half widths, track width, friction, provenance and camera definitions. The USD exporter walks the assembled link tree and derives joint frames and drives from the compiled model. The current agricultural adapter supports revolute joints and the geometry types used by these two vehicles. Supplemental MJZ props currently require the MuJoCo export. The construction and forestry mission scripts have separate scene builders.

## Cross-simulator vehicle registry

Run `pipeline vehicles` to list vehicle IDs and their backends. Inspect one with
`pipeline vehicles haul_tipper --backend isaac`. Built-ins live in
`src/sim_harness/vehicle_configs/`. Additional directories of JSON profiles can be
supplied through the path-separated `ALAMIN_VEHICLE_PATH` variable. IDs must be unique.

For an articulated tipper the profile specifies the shared model asset, logical
links and actuator names, wheelbase, and mounted cameras. The selected backend
binding chooses the asset adapter and can override the asset path. Camera
calibration uses the optical frame described below. A scene owns the terrain,
load, excavator and exterior observer. A new mounting layout or compatible
tipper variant can reuse the family controller and bindings by supplying a
profile and asset. A different drive mechanism or payload tool requires an adapter
for its controls. Agricultural profiles continue to obtain their link and camera
definitions from the existing field factory.

On the construction workstation, `run-soil-dispatch isaac OUTPUT haul_tipper`
and `run-soil-dispatch mixed OUTPUT haul_tipper` select the same vehicle for the
two runtimes. The Isaac path runs the Newton rigid and granular solvers in Kit,
authors the asset link poses in USD and obtains the agent's RGB-D input through
the Alamin RTX camera adapter.

## Embodiment-defined cameras

By default the exporter reads the selected vehicle's camera names, optics and poses. A rig JSON can override the selection on either engine. Each camera declares its size, intrinsics, mount-relative translation and quaternion, and any combination of `rgb`, `depth` and `semantic`. The optical frame uses X right, Y down and Z forward. Position is in metres. Quaternions use wxyz. An omitted parent selects the world frame.

```json
{"cameras":[
  {"name":"inspection","parent":"chassis","position":[0.3,0,0.4],
   "quaternion_wxyz":[0.5,-0.5,0.5,-0.5],"width":640,"height":480,
   "fx":410,"fy":405,"cx":319.5,"cy":239.5,"modalities":["rgb","depth"]},
  {"name":"overhead","position":[0,0,6],"quaternion_wxyz":[0,1,0,0],
   "width":320,"height":200,"fx":180,"fy":180,"cx":159.5,"cy":99.5,"modalities":["semantic"]}
]}
```

A custom metre-based USD embodiment can use its own manifest with `schema_version: 1`, `engine: "isaac"`, `stage`, `timestep_s`, `rig`, and a `parents` mapping logical mounts to absolute prim paths. Supply `class_ids` mapping USD semantic class names to integer labels and an optional indexed `palette` mapping IDs to label and RGB color. For motor control also supply the `articulation` prim path, a `joints` mapping logical joint names to DOF names, and `joint_paths` for joints with calibrated limits. MuJoCo accepts XML/MJZ scenes, `class_ids` keyed by geom name and an optional `camera_names` mapping rig names to authored cameras.

The recorder writes per-camera RGB videos, optical-axis depth in millimetres, indexed semantic PNGs, timestamps, calibration and camera poses. A capture uses simulation time. An archive can contain cameras with different dimensions and modalities. To retrieve a frame use `scene_pipeline.sensor_archive.read_camera_frame(root, name, index)`. Noncentral principal points and unequal focal lengths are sampled on the closest rendered ray. The rig models pinhole optics.

## Rhizome hardware bridge

Pass `--bridge bridge.json --socket-dir /absolute/run/sockets --realtime` to the same runtime command. Each device opens a native `motors-N.sock` Unix packet endpoint. Both engines share motor command handling, sign conventions, load offsets, limits, feedback and watchdog. Applied physical torque is in Nm and measured joint angles are in radians. Native wheel and payload IDs can be resolved in the matching Rhizome host Python using `pipeline rhizome-bridge --launch launch.json --output bridge.json`. Add camera routes by their rig names.

```json
{"motors":[{"device":0,"interface":0,"motor_id":1,"binding":{"joint":"element/front_left","sign":1}}],
 "cameras":{"inspection":"nav/front/shm"}}
```

Each published camera needs RGB and depth. The publisher uses the existing Rhizome RGBA plus little-endian GRAY16 wire format with a timestamp and 0.1 mm depth units. Install GStreamer, its SHM plugin and PyGObject in the simulator environment or system Python. For an isolated Isaac Python, `ALAMIN_GST_PYTHON` can select a system interpreter with those dependencies. Use the frame rate expected by the receiving Rhizome node.

The native packet connection, joint movement, encoder response and camera transport have been exercised on a local soybean scene. Tire dynamics, grasp contacts and end-to-end agent mission scores require per-embodiment validation.

## Reference-controller weeding experiment in Isaac

Run the physical wheel and arm pass with an Isaac runtime manifest, its matching Gen 3 field export, and a new output directory. The script uses the four crop cameras in the registry profile.

```sh
"$HOME/isaacsim/python.sh" scripts/isaac_payload_pass.py run/isaac.json field/ run/learned --model /path/to/soybean-grid-package
```

With a model package, the controller receives RGB and optical depth and runs the soybean-conditioned Rhizome core and its stateful 3D keypoint postprocessor. The optional `--mask-only` flag uses connected components of the core’s segmentation output for comparison. Without a model package it uses simulator semantic labels as a perception baseline. Both modes use simulated chassis pose for odometry, a straight wheel-speed command, and a reference inverse-kinematics policy for arm targets. The physical blade outline comes from the Rhizome tool catalog. An independent evaluator sweeps its measured leading edge against plant bases and records weed and crop strikes. Plants that intersect the blade within the scoring band disappear. Per-camera RGB, depth, and semantic streams, joint targets and measurements, and scored events are written to the output directory. This experiment measures simulated cutting geometry. Soil failure, root pullout, and regrowth require separate models.

## Native Gen 3 waypoint and weeding test

The Isaac launcher uses Rhizome's `sim-camera-weeding` simulation task. A simulated operator selects autonomy through both payload muxes and the drive mux and publishes a waypoint 3 m ahead. LocalControl follows it. The navigation model observes the front and rear RGB-D streams and supplies obstacle health. Each payload runs two crop inference, tracker, and physics planner instances. The actuator bridge consumes the selected `/drive` and `/arm/<slot>` commands, applies wheel velocity and arm position targets, and returns joint measurements and arm geometry. Odometry integrates wheel samples on the 100 Hz simulation clock. The live nodes use wall time for message freshness, with a 1.2 s timeout for tracker and arm planner inputs in the staged run config.

Use a matching Rhizome native host build, the soybean and navigation model packages, a native Python environment with PyGObject, Torch, SciPy and Rhizome's other host dependencies, and the GStreamer SHM plugin. `RHIZOME_PYTHON` selects the native interpreter and `ISAAC_PYTHON` selects Isaac's python.sh. The input scene is the post-export soybean field with the Gen 3 and four blade meshes.

```sh
export RHIZOME_ROOT=/path/to/rhizome
export RHIZOME_HOST_BUILD=/path/to/host
export CROP_MODEL=/path/to/soybean-grid-package
export NAV_MODEL=/path/to/navigation-package
export RHIZOME_PYTHON=/path/to/native/python
export ISAAC_PYTHON=/path/to/isaacsim/python.sh
scripts/run_isaac_weeding.sh /absolute/path/to/new-run /path/to/isaac.json /path/to/gen3-field
```

The field directory supplies `robot_profile.json` and `bundle/bundle.json`. The scorer uses measured blade motion against plant bases. The node trace, measured articulation trace, individual contact events, and pass summary are written to the run directory. Waypoint arrival, native detections and tracks, selected commands, and sustained autonomy are integration checks. Weed and crop contacts are reported separately.

For the plant-observation comparison, prefix the same launcher command with
`ALAMIN_PLANT_OBSERVATIONS=ground-truth` and choose a fresh output directory.
At each RGB-D capture, Isaac projects the field's surviving crop and weed roots
into each crop camera's frustum and expresses them in its arm frame. This ideal
visibility model includes occluded roots. The test substitutes those classes
and positions at the crop node's detection output, with unit confidence and the
MuJoCo oracle's nominal 2 cm size. It retains the model's foliage and row
profile, capture timestamp, native trackers, arm planners, and contact scoring.
The capture-keyed root lists are in `ground-truth/`.


### Isaac Sim 6.1 physics selection

On a 6.1 installation the Isaac manifest accepts `"physics_backend": "physx"` or
`"physics_backend": "newton"`. PhysX is the default. For the native mission
launcher set `ALAMIN_ISAAC_PHYSICS` to override the input manifest. Each run
records the Isaac version, selected engine, and physics timestep in
`physics-runtime.json`. For 5.1 archives the source manifest and articulation
trace can be reused directly.

To isolate dynamics on 6.1, replay an archived 100 Hz wheel and arm trace on
the matching scene and profile. The comparison includes measured chassis
position and arm angles for the entire trace.

```sh
"$ISAAC_PYTHON" scripts/isaac_replay_setpoints.py scene.json robot_profile.json old-run/articulation.jsonl comparison.json
```

Set `ALAMIN_AGENT_SMOKE=1` for the separate agent drive. On a signed-in
workstation, `ALAMIN_AGENT_AUTH=local_cli` selects the Claude Code login.
The agent and the navigation node share the rover camera stream. The simulator
sizes each RGB-D ring for two seconds of frames, following the hardware camera.

Newton 1.5 assigns different positive collision IDs to the exported wheel and
payload groups. In Newton those IDs exclude each other and can exclude
ungrouped terrain. On opening an Alamin stage, the Newton adapter reads its USD
collision group table and expresses each prohibited shape pair with
`UsdPhysics.FilteredPairsAPI` in the session layer. For the Gen 3 that creates
28 exclusions among the eight payload colliders. Wheels and blades can contact
the original Inicio terrain. The source USD remains reusable across engines.
