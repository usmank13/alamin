# Alamin architecture and contracts

Start with [the rotor](../examples/rotor/) to exercise both sides of the
controller boundary. The [modeling guide](modeling.md) describes which
evidence to gather before treating an environment as representative.

| Boundary | Producer | Consumer and invariant |
| --- | --- | --- |
| Scene intent | Human or modeling agent | `pipeline generate` resolves a declarative program into dimensions, poses, assets and SceneIR. Preserve the checks and source evidence. |
| Registered measurements | [Real2sim adapters](real2sim.md) | Project into a local metric frame, preserve the evidence, emit an Inicio bundle and v1 runtime manifests. Compare separate depth observations after rendering. |
| Field | Inicio exporter and vehicle factory | `pipeline agriculture import` checks bundle integrity and composes the field. `--engine both` emits per-engine stages and runtime manifests. |
| Stage | Exporter or developer | `sim-runtime` reads a v1 JSON manifest. `sim` also accepts standalone MJCF or MJZ with a separate robot list. |
| Control | Python factory or native bridge | The runtime owns the clock. A single controller owns joint commands. |
| Observations | Engine camera adapter | A camera name indexes one calibrated frame per acquisition. Record the pose and time alongside the pixels. |
| Outcome | Independent scorer | The reference trace, scene check or task definition determines success. Preserve the robot agent's claim separately. |

## Choose an extension point

* **A vehicle configuration** lives in [vehicle_configs](../src/sim_harness/vehicle_configs/).
  Search additional JSON directories with `ALAMIN_VEHICLE_PATH`. Use
  `pipeline vehicles` for backend bindings. The smaller set from
  `pipeline agriculture embodiments` can actually instantiate an Inicio field robot.
  Add a field builder through the [embodiment entry point](parallel_sim.md).
* **A controller** uses [ControllerFactory](../src/sim_harness/adapters.py)
  and [JointIO](../src/sim_harness/joints.py). A factory receives
  `(joints, rig, config)`. Supply an importable `module:factory` with
  `--adapter` and optionally a JSON object with `--adapter-config`.
  The factory is trusted Python selected on the command line. The scene file
  has no authority to choose it.
* **A robot stack** may need native processes, camera streams and device
  addressing. [Rhizome's bridge](../src/scene_pipeline/rhizome_runtime.py)
  owns those resources, including optional task judges and the IMU.
  `--bridge`, `--adapter` and `--compare` are mutually exclusive.
  The [native host contract](rhizome_host_contract.md) describes required binaries.
* **An evaluation task** implements [SimTask](../src/agent_evals/protocol.py).
  Declare its class, budgets, backend, embodiment and disjoint seeds in
  `evals/tasks/<id>/task.yaml`. Use [Courier](../src/agent_evals/tasks/courier.py)
  for a small executable example. An evaluation arm is a policy under test.
  See [evaluation](agent_evals.md) for reports and retry behavior.

The [low-level MuJoCo runner](mujoco_harness.md) still passes `(model, data)`
to its own `sim --adapter` factories. Use it when a controller needs native MJCF
actuator access. Its factories and the portable joint factories have distinct signatures.

## Runtime and camera timing

[RuntimeManifest](../src/sim_harness/manifest.py) loads a JSON object with integer
`schema_version: 1`, `engine` (`mujoco` or `isaac`), `stage` relative to
the manifest, and `rig.cameras` (an empty list is valid for physics only).
Isaac requires a positive finite `timestep_s`. MuJoCo takes its step from
the model and checks it against the manifest when supplied. Isaac control
requires an `articulation` prim. The optional Isaac `joints` map translates
logical names to DOF names. Only Isaac accepts `physics_backend` (`physx`
or `newton`). A valid manifest alone says nothing about contact fidelity.

1. Bind the controller once. Resolve names with `joints.index(name)` and
   call `enable_effort(index)` for each controlled hinge. This disables the
   competing position/velocity drive. The port uses radians, rad/s, N·m and
   seconds. `effort()` returns commanded torque, never a load-cell measurement.
2. If the controller implements `on_frames(frames)`, the runtime captures at
   tick zero and the nearest physics ticks to the requested sample times.
   `capture_fps` in the manifest overrides `--fps` (default 15).
   The last capture may occur at the end of the run with no subsequent step.
3. Before each physics step call `before_step()` to read feedback and apply
   control. The runtime advances the engine by one step. A controller should
   never step the simulator itself. The duration rounds up to whole steps.
4. The runtime calls `close()` even if a callback fails. Release acquired
   resources in the factory if construction itself fails.

[CameraFrame](../src/sim_harness/camera_rig.py) carries intrinsics, a
world-from-optical matrix and optional RGB, optical-axis depth in metres
and semantic IDs. Optical axes are right, down, forward. Poses use metres
and wxyz quaternions. The runtime subtracts the engine time of the first
capture. `--report` preserves that offset and the maximum drift from the
scheduled physics ticks. Direct `open_runtime()` callers receive engine
timestamps. Live Rhizome packets use host timestamps and GRAY16 at 0.1 mm.
[Archives](parallel_sim.md#embodiment-defined-cameras) store depth in mm.
Use `read_camera_frame` to decode it back to metres.

## Joint response

`sim-runtime MANIFEST --compare TRACE --report FILE` runs an open-loop
experiment. The stage supplies initial conditions. [The trace](../examples/rotor/reference.json)
declares schema version 1, a joint, source description, kind (`analytic`,
`measured` or `simulated`), positive `tolerance_rad` and at least two
samples. Times start at zero and strictly increase on physics ticks.
At each sample compare the unwrapped angle to `position_rad`, then hold
`effort_nm` until the next sample. The final effort is unused. Align sensor
lag and angle conventions before running. The evaluator never fits parameters
or resets state to make the trajectory match.

The JSON contains simulated minus reference residuals, RMSE, maximum absolute
error and SHA-256 identities for the manifest, top-level stage and trace.
External USD layers and loose MJCF dependencies need their own provenance.
The report refuses overwrites. Exceeding the tolerance returns a nonzero exit
code and writes `passed: false`. Missing or malformed inputs are execution
errors. Use a report file when Kit also writes logs to stdout.

The example disk has inertia `0.5 × 1 kg × (0.2 m)² = 0.02 kg m²`. The
first 0.2 s at 0.04 N·m produces 2 rad/s² and 0.04 rad displacement.
Equal reverse torque brings it to rest at 0.08 rad. The tolerance allows for
first-order integration at 1 ms. Matching this trajectory checks the units,
timebase and drive path. It offers no evidence about terrain or field behavior.

## Repeat the paired camera check

Run the MuJoCo controller example in the [README](../README.md) first.
With Isaac Sim installed and ffmpeg available, run this from the repository root.

```bash
PYTHONPATH="$PWD/src:$PWD/examples/rotor" "$HOME/isaacsim/python.sh" -m sim_harness.runtime \
  examples/rotor/isaac.json --adapter controller:SpeedControl --seconds 0.4 \
  --archive outputs/rotor-isaac --report outputs/rotor-isaac-control.json
python examples/rotor/check_capture.py outputs/rotor outputs/rotor-isaac
```

The checker compares each archive against the known camera pose, intrinsics,
dimensions, sample times and median depth. RGB appearance depends on lighting
and the renderer.
