# MuJoCo composition and capture

The `sim` CLI loads MJCF or portable MJZ archives independently of scene generation:

```bash
.venv/bin/sim examples/lab.xml --robots examples/robots.json --viewer --backend glfw
.venv/bin/sim examples/lab.xml --robots examples/robots.json \
  --backend osmesa --seconds 10 --output outputs/smoke
.venv/bin/sim outputs/first_scene/scene.mjz --viewer --backend glfw
```

Stock robot models come from `setup_pipeline.sh` without `--minimal` (or the smaller
`setup.sh` for harness-only dependencies). The headless diagnostic writes one RGB,
depth and segmentation frame, `ground_truth.json`, `state.npz` and `report.json`.
Those noiseless final-frame diagnostics differ from the multi-rate HDF5 datasets
created by `pipeline run`. See [the capture formats](running.md#capture-formats).

## Connect your robot controller

From the repo root, install the base harness and fetch the two stock robots.
This example drives the Robot Soccer Kit base using its measured position.

```bash
bash scripts/setup.sh
PYTHONPATH=examples .venv/bin/sim examples/lab.xml --robots examples/robots.json \
  --adapter soccer_adapter:Drive --backend egl --seconds 3 --output outputs/soccer-drive
```

Open `outputs/soccer-drive/rgb.png` for the final frame and `ground_truth.json`
for named body poses. Omit `--adapter` and choose another output directory for
a passive comparison. Use `--viewer --backend glfw` to watch the controller run live.

A robot manifest supplies the MJCF, instance name, and initial pose. Install
your controller as a Python module or put its directory on `PYTHONPATH`.
Pass `--adapter module:factory` to construct it with `(model, data)` after
composition. Bind namespaced joints, sensors and actuators once. On each
`before_step()`, read feedback and write actuator commands. Alamin advances
the physics clock. Use `close()` to release your stack's resources on exit.
The runnable controller is in [soccer_adapter.py](../examples/soccer_adapter.py).

## Integration contract

- MJCF uses metres and Z-up. It owns gravity, timestep, solver settings, lights,
  cameras, and world geometry. Assets/includes resolve relative to the XML.
- Optional robot manifest: a JSON array, illustrated by `examples/robots.json`.
  `model` points to a robot-only MJCF, relative to the manifest (absolute paths
  also work). `name` is a unique instance name. `pos` is a translation in metres;
  `quat` is a unit quaternion in **wxyz** order. Both default to identity.
- Placement transforms the robot's existing root pose; it is not a replacement
  for that pose. The mobile robot's source root is already 0.03 m above its origin.
- MuJoCo `MjSpec.attach` composes meshes, joints, tendons, actuators, defaults and
  contact exclusions. All robot names gain an instance prefix, e.g.
  `arm/joint1` and `base/wheel1_speed`. Multiple instances are supported.
- Optional `keyframe` initializes a fixed robot's scalar joints and controls.
  Floating/ball-joint keyframe initialization is explicitly unsupported; omit it
  for these robots. Without it, MuJoCo defaults are used. Source robot keyframes
  are not copied into the final scene. Scene keyframes are not automatically selected.
- Parent scene settings win on global option conflicts; MuJoCo reports conflicts.
  The sample uses `implicitfast`, a 2 ms timestep, and `noslip_iterations=1` to
  accommodate the mobile model. Pick suitable settings for each generated world.
- File-backed meshes, textures, and heightfields are embedded for portability.
  Six-file cubemap textures are currently rejected; use a single texture file.
- Placement clearance is the caller's responsibility. This harness does not
  repair collisions or supply task policies. The default camera frames the sample;
  reposition it interactively for larger worlds.

Python entry point for future controllers and capture code:

```python
import mujoco
from sim_harness.scene import load_scene

model, data = load_scene("examples/lab.xml", "examples/robots.json")
data.actuator("arm/actuator1").ctrl[:] = 0.2
mujoco.mj_step(model, data)
```

Set `MUJOCO_GL` before importing MuJoCo in Python when rendering. The CLI's
`--backend` does this for you. `scene.py` has no generation dependency; `cli.py`
  is only a runner, and the `examples/` files can be replaced independently.


For portable MuJoCo inspection/replay now:

```bash
.venv/bin/sim examples/lab.xml --robots examples/robots.json --backend osmesa --export-mujoco outputs/composed.mjz
.venv/bin/sim outputs/composed.mjz --viewer --backend glfw
```

The `.mjz` archive contains composed MJCF, embedded assets, and a `harness_initial`
keyframe with initial state and controls. Exports refuse to overwrite an existing
file. The CLI restores that keyframe when loading harness bundles. No vendor paths
are needed for replay. Integration tests cover scene-only loading, robot
placement/control, multiple instances/rotation, invalid names, and export/reload.

Exporters can call `compose_scene(scene, robots)` from `sim_harness.scene` to obtain
`(spec, model, data)`. Keeping the specification available avoids forcing later
exporters to reconstruct articulation from rendered images or flattened meshes.

## Models and references

Try the Stretch 2 mobile manipulator (differential drive, lift, telescoping arm,
wrist, and gripper):

```bash
bash scripts/setup.sh
.venv/bin/sim examples/stretch_lab.xml --robots examples/stretch.json --viewer --backend glfw
.venv/bin/sim examples/stretch_lab.xml --robots examples/stretch.json --backend osmesa --seconds 10 --output outputs/stretch
```

`stretch_lab.xml` reuses the original world but selects Stretch's stock elliptic
contact cone and two no-slip iterations. The integration test drives forward,
raises the lift, extends the coupled telescoping joints, and turns, checking
response, uprightness and absence of physics warnings. The stock `forward` and
`turn` actuators apply motor effort, **not velocity targets**. This verifies model
compatibility, not navigation or manipulation task success. Export/reload tests
also cover Stretch's textures, tendons, and equality constraints.

- Panda: `franka_emika_panda/panda.xml`, including its stock gripper and home pose.
- Mobile manipulator: `hello_robot_stretch/stretch.xml` (Stretch 2, Clear BSD license).
- Mobile base: `robot_soccer_kit/robot_soccer_kit.xml`, a small three-wheel
  omnidirectional robot. Its upstream README explicitly states that no accurate
  system identification was performed. Treat it as a harness fixture, not a
  calibrated full-size service robot.
- Assets stay in their upstream directories with model-specific licenses and
  READMEs; inspect those before redistributing.
- [MuJoCo Python/model composition documentation](https://mujoco.readthedocs.io/en/stable/python.html)
- Exact upstream commit is recorded in `scripts/fetch_robots.py`; Python versions
  and dependency hashes are recorded in `uv.lock`.
