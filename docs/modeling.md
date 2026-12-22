# Modeling from evidence

An agent can run this workflow with file and shell access. Start by naming
the decision the simulation should support. For example, can a changed
steering controller stay inside a surveyed row on a held-out pass? Choose
a measurable error, acceptance threshold and withheld run before fitting.
Keep the modeling agent's inputs separate from the robot policy's observations.

## Choose the input that carries the most information

| Available evidence | Tool | What to inspect |
| --- | --- | --- |
| LiDAR elevation grid and plan stations | [Terrain reconstruction](real2sim.md) | Inspect the station overlay and validate the exported grid. Obtain independent survey control for site accuracy. |
| Calibrated RGB-D and editable Inicio fit | [Plant reconstruction](real2sim.md#replay-a-calibrated-plant-fit) | Check poses and score separate real depth on the same camera rays. |
| Inventory, dimensions, relationships | [Scene skill](../skills/scene-pipeline/SKILL.md), `pipeline registry`, `pipeline generate --program …` | `dimension_sources.json`, `asset_resolutions.json`, `ir.json`, `validation.json` |
| Annotated floor plan in reference JSON | `pipeline reconstruct PLAN --metres-per-unit SCALE --output DIR` | `reconstruction.json` and source/compiled overlay. Area normalization is an assumption when scale is unavailable. Heights are defaults. |
| Versioned Inicio bundle, vehicle, camera rig | `pipeline agriculture import BUNDLE --engine both --output DIR` | `generation.json`, `robot_profile.json`, `mujoco.json`, `isaac.json` and `pipeline validate DIR` |
| Existing MJCF or MJZ | [MuJoCo harness](mujoco_harness.md) | Namespaces, initial state, solver settings and contact checks |
| Timed torque and encoder samples | [Joint response](contracts.md#joint-response) | Error versus time, source and input hashes, initial offset, worst residual |
| Task outcome and independent ground truth | [Agent evals](agent_evals.md) | Trace, score, claim, failure class and seed split |

Use `pipeline real2sim evidence PATH` to review claims, units, source
hashes and gaps in a reconstruction, workspace, vehicle scene or joint
response report. An unknown uncertainty is an open question.

A prompt can describe the desired layout. It cannot establish a physical
measurement. Preserve units, coordinate frames, uncertainties and the source
of each consequential value. Mark inferred material properties and ideal
sensors explicitly. Reuse the calibration that was active for the log.

## Build, falsify, revise

1. Start from a supplied program, bundle or stage. For prompt-driven indoor
   construction use the [agent workflow](running.md#portable-agent-workflow).
   Save inputs, tool versions, source revisions and random seeds.
2. Inspect geometry before dynamics. Check scale, gravity, joint directions,
   wheel radius, ground height, placement and optical axes. Inspect collision
   proxies separately from visual meshes. A preview cannot establish friction.
3. Drive one joint or degree of freedom before running autonomy. Match a
   simple reference, then replay measured inputs. Check signs, delays and
   saturation. Investigate a mismatch by varying one uncertain parameter at
   a time on development data. Save failed runs and use a fresh output path.
4. Freeze the model and evaluate withheld observations. For a rover, include
   turning radius, braking distance, wheel slip and camera timing over more
   than one surface. Score truth independently of what the agent claims.
   A comparison between engines can reveal an implementation error even
   when neither engine has yet been calibrated to the machine.
5. Hand off the source, manifests, commands, checks and unresolved assumptions.
   State which conclusions the evidence supports and which need new recordings.
   Keep ground-truth sensors out of a learned-perception run unless explicitly
   testing an oracle baseline.

The repository has no general video-to-calibrated-world workflow. A joint
trace covers one hinge. Terrain calibration, multi-joint identification,
uncertainty estimation and held-out field data collection remain project work.
