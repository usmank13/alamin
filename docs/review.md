# Engineering review and consolidation

## Recommendation

Keep Alamin if the product is a way to reproduce failures of **deployed robot
software** in a measured environment. A developer should be able to bring a
field recording, reconstruct the relevant conditions, run the actual control
software and find out whether a proposed fix survives a withheld run. Alamin
has enough of that path to justify focused development. The evidence for
predicting field behavior is still incomplete.

A concrete example is a rover cutting the corner on a row-end turn. Geometry
and steering alone might reproduce the symptom. Timing the navigation camera,
replaying actuator delay, checking localization and running the real drive mux
let the developer test several explanations. Independent ground truth can
show a crop strike even when the robot reports a successful turn.

## What already exists

| Project | What it already does | Implication for Alamin |
| --- | --- | --- |
| [Agentic Real2Sim](https://github.com/agentic-real2sim/agentic_real2sim/blob/main/README.md) | Recovers a MuJoCo episode from recorded interaction and refines it using simulation. | Treat recording reconstruction as a tool a modeling agent can use. A modeling agent alone is a weak differentiator. |
| [RoboSimStudio](https://github.com/robosimstudio/robosimstudio) | Lets a developer or agent reconstruct physical manipulation tasks from video and tune their simulation. | Match its short path to an inspectable result. Concentrate on field robotics and logged control behavior. |
| [MuJoCo system identification](https://github.com/google-deepmind/mujoco/blob/main/python/mujoco/sysid/README.md) | Fits bounded model parameters using recorded sensor data and simulation rollouts. | Reuse its optimizer where possible. Own frame conventions, signal alignment, provenance and independent validation. |
| [mujoco_ros2_control](https://github.com/ros-controls/mujoco_ros2_control) | Runs ROS 2 controllers against simulated hardware in MuJoCo. | Use an established stack for the second robot integration and compare how much custom glue it needs. |
| [Isaac Lab Arena](https://github.com/isaac-sim/IsaacLab-Arena) | Composes benchmarks and evaluates robot policies at scale. | Use Alamin to test software boundaries and physical outcomes. Avoid duplicating general policy training and benchmark infrastructure. |
| [SIMPLER](https://github.com/simpler-env/SimplerEnv) | Evaluates real-world manipulation policies in simulation. | Judge field usefulness by how well simulation predicts real policy outcomes across changes. |

These are comparisons of documented scope. No comparative performance
benchmark was run.

## Cleanup plan and outcome

1. **Recover one main line.** Inventory GitHub and the construction checkout,
   reconcile shared files, preserve both navigation contracts and verify the
   resulting tree. The branch ledger below records what was integrated.
2. **Give developers a short path through the system.** Start from a
   credential-free physics check, a controller without robot dependencies,
   an inspectable scene and a scorer with positive and negative controls.
   Keep the original CLI names and move detailed MuJoCo material to its guide.
3. **Make contracts executable.** Validate launch inputs before starting Kit.
   Move joint I/O to the harness, put native motor, camera and task hooks in
   the Rhizome integration and test controller shutdown. Exercise the same
   reference, controller and camera rig in MuJoCo and Isaac.
4. **Make evaluation evidence interpretable.** Package task YAML, distinguish
   diagnostic and held-out tables, preserve failed attempts and keep the
   oracle and null scaffold runnable outside the workstation.

### Branch ledger

| Source | Disposition |
| --- | --- |
| GitHub `main` and `usman/sim-harness-integration` | Both at `df8c790` when fetched. This is the integration base. |
| `pbr-materials`, `remaining-pieces`, `usman/agent-nav-sim` | Already ancestors of the base. |
| `usman/agent-working-memory` at `31faa0d` | Merged. Kept the native `scripts/run_agent_nav.py` from main. The experimental simulated operator lives in `scripts/run_legacy_agent_nav.py`. Replay moved to `scripts/replay_video.py`. |
| `cosmos-edge` at `1546d64` | Merged as a separate toy experiment with its tests. It has no role in the main runtime. |
| Construction checkout `evals/transit-task` at `f275727c621f6aebb9290522f6c76bcff25dbe45` | Imported the tracked tree delta against the shared working-memory snapshot, retaining main's native launcher and changes. The source checkout is shallow. Its upstream was unreachable, so this is a snapshot import, not an ancestry merge. |

The construction tip contains `sim/gen3-inboard-agent`, `sim/parallel-isaac-adapters`,
`evals/suite-v1`, `evals/forest-task` and the haul-oracle worktree tip
`bfd754a`. It also contains the detached calibration revision `e2a908e`.
The original branches and worktrees remain available. The construction
snapshot includes mission assets and historical experiments. Review asset
permissions, recorded traces and internal paths before any public release.

### What the checks establish

* An analytic torque reversal exposed a damping mismatch. The initial
  PhysX disk missed by 0.000796 rad. Explicitly specifying zero angular
  damping on the frictionless disk reduced maximum error to about 0.000200
  rad in each engine at the original 0.00025 rad threshold.
* Both engines ran the same Python speed controller and recorded seven
  RGB-D acquisitions over 0.4 s. Isaac Sim 5.1 started its camera clock
  about 2 ms ahead. After subtracting that offset the largest observed
  timing error was below one microsecond. Both archives gave 0.98 m
  median finite depth. The fixture exercises a single fixed camera.
* A supplied café program passed the implemented scene checks. A clean wheel
  install listed 32 task definitions and distinguished the courier oracle
  from a false success claim. Catalog coverage is broader than the tasks
  runnable with only a wheel.

## What still limits the product

* The field exporter derives articulation from an assembled MuJoCo model.
  The adapters share contracts for a subset of joints and geometry. Soil,
  tire contacts, latency and perception errors need independent validation.
* Indoor programs, field bundles and the construction and forestry builders
  have different input formats. Some evaluation tasks reach directly into
  `scripts/`, station directories and native build layouts. The shared
  controller API does not turn these into interchangeable environments.
* The most extensive integration is Rhizome. The rotor verifies a portable
  interface, while the cost of integrating an independent deployed stack
  remains unknown. Native runs require mutually compatible source, binaries,
  model packages and host tools.
* The original task brief, workstation experiments and engineering notes
  describe different snapshots. Start with the [contracts](contracts.md) and
  [modeling workflow](modeling.md) for current interfaces.

## Next decision

Take one logged Gen 3 row-end turn and one known controller regression.
Freeze the as-built robot, camera calibration, terrain and commands. Fit on
development passes. Withhold other passes and compare trajectories, stop
distance, sensor delay and crop clearance in both engines. Record whether
each engine ranks the known-good and regressed revisions correctly. Use the
same experiment to onboard a second controller stack. If the field ranking
doesn't transfer, invest in the missing measured effects before adding more
tasks. If every new integration still needs a custom simulator loop, keep
Alamin as a Rhizome development tool until the boundary generalizes.
