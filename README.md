# Alamin

Alamin helps robotics developers build a simulation from evidence, connect a
controller and check the outcome against an independent reference. MuJoCo
and Isaac Sim run the physics. Rhizome is the most complete robot integration.

A **modeling agent** works alongside the developer. It selects tools, records
assumptions, builds the scene and checks the result. A **robot agent** may
then drive in that scene. You can use the same tools directly from a shell.

## Run a physics check

From the checkout on Linux with [uv](https://docs.astral.sh/uv/), run a
torque reversal on a disk with known inertia. This uses Python 3.12 and needs
no graphics context, downloaded robot, model key or Rhizome checkout.

```bash
uv sync --locked --inexact --extra evals
source .venv/bin/activate
sim-runtime examples/rotor/mujoco.json --compare examples/rotor/reference.json
```

Look for `"passed": true`. The test checks five position samples over 400
physics steps. It fails if any error exceeds 0.00025 rad. Change the mass
in a copy of [the fixture](examples/rotor/) to see the check fail.
The reference is analytic. The same [trace format](docs/contracts.md#joint-response)
accepts measured data for a specific joint.

With an existing Isaac Sim installation, apply the same check to the USD model.

```bash
PYTHONPATH="$PWD/src" "$HOME/isaacsim/python.sh" -m sim_harness.runtime \
  examples/rotor/isaac.json --compare examples/rotor/reference.json \
  --report outputs/rotor-isaac.json
```

## Reconstruct a measured site

Build the included Cane Creek terrain from a 1 m LiDAR elevation grid and
six engineering plan stations. Inspect the registration and export runnable
MuJoCo and Isaac scenes without a robot checkout.

```bash
uv sync --locked --inexact --extra real2sim
export MUJOCO_GL=egl  # or osmesa
pipeline real2sim terrain examples/cane-creek/site.json --output outputs/creek
pipeline validate outputs/creek
pipeline inspect outputs/creek --no-open
```

The [real2sim guide](docs/real2sim.md) covers adding a robot, importing
calibrated RGB-D plant fits and scoring depth against a withheld view.
Check the export and the real-world error separately.

## Connect a controller

The [speed controller](examples/rotor/controller.py) reads shaft velocity
and applies torque. It uses the same Python interface on both engines.
For camera capture, install ffmpeg and select EGL on a supported GPU or
OSMesa with `libosmesa6`. Use fresh output paths.

```bash
MUJOCO_GL=egl PYTHONPATH=examples/rotor sim-runtime examples/rotor/mujoco.json \
  --adapter controller:SpeedControl --seconds 0.4 --archive outputs/rotor \
  --report outputs/rotor.json
python examples/rotor/check_capture.py outputs/rotor
```

The [runtime contract](docs/contracts.md) covers camera frames, clocks,
units, control ownership and shutdown. For native motors and camera transport
see [the Rhizome bridge](docs/parallel_sim.md#rhizome-hardware-bridge).

## Build and check a scene

```bash
uv sync --locked --inexact --extra pipeline
export MUJOCO_GL=egl  # or osmesa
pipeline doctor --smoke
pipeline generate --program examples/cafe_program.py --seed 1 --output outputs/cafe \
  --prompt 'A compact cafe kitchen with a prep table, three cabinets, two drawer units, a storage shelf, and eight containers.'
pipeline validate outputs/cafe
pipeline inspect outputs/cafe --no-open
```

Open the printed gallery. Inspect `dimension_sources.json`, `ir.json` and
`validation.json` alongside the images. This supplied program produces a
MuJoCo scene. [Inicio field imports](docs/parallel_sim.md) can produce both
MJZ and USD. Backend coverage depends on the workflow.

## Check the evaluator

```bash
agent-evals tasks
agent-evals run outputs/courier --suite scaffold --arms oracle,null --seeds 0
```

The scripted reference should pass. The do-nothing agent claims it finished
and should fail. This exercises the evaluator without a model or physics engine.
See [evaluation](docs/agent_evals.md) for native tasks and seed handling.

## Developer guides

| Goal | Start here |
| --- | --- |
| Choose a modeling workflow and check its evidence | [Modeling guide](docs/modeling.md) · [Scene agent instructions](skills/scene-pipeline/SKILL.md) |
| Understand package boundaries or add an adapter | [Architecture and contracts](docs/contracts.md) |
| Generate indoor scenes and record datasets | [Reproduction guide](docs/running.md) · [Local dashboard](docs/ui.md) |
| Compose MJCF robots and run a low-level controller | [MuJoCo harness](docs/mujoco_harness.md) |
| Import a field and select a vehicle | [Agriculture](docs/agriculture.md) · [Gen 3](docs/gen3.md) · [Parallel export](docs/parallel_sim.md) |
| Run native control or navigation | [Host contract](docs/rhizome_host_contract.md) · [Controls](docs/native_controls.md) · [Navigation](docs/agent_navigation.md) |
| Examine task evidence | [Weeding](docs/weeding.md) · [Localization](docs/localization.md) · [Agent evals](docs/agent_evals.md) |
| Understand the consolidation and remaining risks | [Engineering review](docs/review.md) |

The [original scene brief](docs/brief-status.md), [legacy navigation runner](docs/legacy_navigation.md)
and [Cosmos Edge prototype](docs/cosmos-edge.md) provide historical context.
The installed distribution retains its original name, `sim-harness`.

## Development checks

Use a Linux environment with Unix sockets and a working headless renderer.
The following subset uses the bundled rotor and courier fixtures. The full
`pytest` suite also exercises downloaded robots and installed workstation
assets where available. See the [checkout tools](scripts/README.md) for setup.

```bash
uv sync --locked --inexact --extra dev --extra pipeline --extra usd --extra rhizome
MUJOCO_GL=egl .venv/bin/python -m pytest -q tests/test_runtime_contract.py \
  tests/test_agent_evals.py tests/test_vehicle_profiles.py tests/test_rig_archive.py
```
