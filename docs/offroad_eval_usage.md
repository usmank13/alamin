# Running the offroad harness evaluations

The suite contains 13 tasks and 42 compiled cases. Seeds 1–3 form the paired set for every task. A2 also has three additional fault variants. Each scene directory contains native MuJoCo archives, the robot profile, a mission, a private scoring specification and a fingerprint. The C4 directory also contains the public site-check procedure. The design report defines the intended comparisons and acceptance criteria. [Evaluation design](offroad_eval_suite.md)

| Domain | Task and observable outcome |
|---|---|
| Farm | A1 transfers control to weed three plots. A2 detects or rules out a lane fault and completes the work. A3 inspects and reports damage along a fence. A4 saves a corrected four-lane field map. |
| Construction | C1 visits delivery stops in order. C2 recalls two locations after exploring. C3 recovers from a dead end. C4 follows and reports a site inspection. C5 responds to hold, resume, retarget and status messages. |
| Quarry | Q1 descends the haul road and takes the correct fork. Q2 yields to a scripted haul truck. Q3 reaches the survey station without entering a marked exclusion zone. Q4 surveys the middle stockpile and reports its centre and width. |

## Build and inspect

Run the commands from the Alamin checkout with its Python 3.12 MuJoCo environment and pipeline dependencies installed. Set `RHIZOME_ROOT` to the agent branch. The A1 and A2 builds read Rhizome's four-payload mounts and tool dimensions and generate an articulated rover. The other builds use Alamin's four-wheel navigation chassis. Supply `--robot-scene DIR` to use an existing compatible robot. The default dimensions and actuator settings are simulation assumptions. The construction site reuses six metric procedural meshes from Inicio's `feature/construction-site-sim`, commit `db05fd93`. Task-specific layouts provide the specified travel distances, occlusion, stops and triggers.

```sh
export MUJOCO_GL=egl
export RHIZOME_ROOT=/path/to/rhizome
python scripts/offroad_suite.py batch outputs/offroad --render
python scripts/offroad_suite.py verify outputs/offroad/C3-1 --render
```

Use a fresh output directory. For a single scene, run `python scripts/offroad_suite.py build C3 outputs/dead-end --seed 1`. Batch verification composes each robot with its world, advances MuJoCo at spawn, checks the seeded reference trace with the scorer and writes `index.json`. The render option saves the front camera and a site overview for the first seed of each family. A2 seeds 1–6 are respectively the control, pipe, row gap, crate, wet patch and person. The person is a rigid proxy; the simulation supplies the fault geometry.

## Run a harness comparison

The live runner needs a matched Rhizome host build, its inference Python and trained navigation package, and the model services used by the selected harness. The trained package must support the branch's RGB-D, conditioning and obstacle-grid outputs. The suite build, camera renders and scripted drives work independently of those model services. [Native navigation setup](agent_navigation.md)

```sh
python scripts/run_legacy_agent_nav.py \
  --scene outputs/offroad/C3-1 --output outputs/C3-1-H \
  --offroad-arm H --rhizome "$RHIZOME_ROOT" --host-build "$RHIZOME_HOST_BUILD" \
  --nav-package "$NAV_PACKAGE" --realtime 1 --max-speed 0.3
python scripts/offroad_suite.py score outputs/offroad/C3-1 outputs/C3-1-H
```

Select S for stock, H for working memory and skills without wake gating, G for a gated harness, and K for graphs. For the two G conditions pass `--decision '{"backend":"rules"}'` and `--decision '{"backend":"jev"}'` respectively. The model receives the mission, observation and tool results, scheduled operator messages and applicable public procedures. Private targets, reference routes, triggers, and scorer events belong to the simulation host. `file_report` gives every arm the same structured reporting channel.

For the recommended first comparison, run C2, C3 and C1 with S/H/K, and A2 and A1 with S/H/G-rules/G-jev/K. Pair the same three seeds across variants. Fix the model, thinking and geometry settings; measure three repeats of H on one seed before attributing small differences to the harness. Use task success first, and compare time and cost only for paired successes. The scorer cuts task evidence at the final message; contact during the ensuing 20 seconds still counts.

## Read the evidence

* `verify` uses a reference trajectory and ideal task events. This checks that the scorer recognizes the specified outcome. It does not measure a model.
* `offroad_site_pilot.py` and `offroad_quarry_pilot.py` drive actual simulated wheels using privileged waypoint policies. These test physical access, clearance, stopping and scripted events. Reports supplied by a pilot have oracle provenance.
* `offroad_weed_rover.py pilot` combines MuJoCo with Rhizome's native wheel and arm controllers. Visible-root detections come from the simulator; the physical blade-to-root distance is measured independently. A strike uses the existing 40 mm proxy.
* A live agent run writes `trace.jsonl`, `eval_events.jsonl`, `run.json` and `score.json`. The trace records pose, speed and footprint; events include operator messages, reports and, where configured, visibility and moving-object positions. The run metadata records the scene fingerprint and repository revisions.

The layouts use rigid terrain, procedural geometry and ideal depth. Tire–soil calibration, recognition of construction props by the deployed perception stack, and benchmark performance across live harness variants require separate measurements. The 13 design tasks specify more secondary diagnostics than the first implementation measures; the per-task scorer output lists the recorded metrics.
