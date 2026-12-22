# Offroad suite acceptance on Thunder

All 13 tasks compiled through Alamin, on three paired seeds each. Three additional A2 variants bring the total to 42. All 42 passed robot composition, spawn physics and positive scorer fixtures. Independent rebuilds of A1, C2 and Q1 seed 1 reproduced their scene fingerprints.

The native physics pilots used actuated wheels and recorded trajectories. A scripted pilot may use a surveyed route, semantic geometry or a known answer. Its pass demonstrates physical feasibility under those assumptions. Live S/H/G/K performance remains unmeasured.

| Tasks | End-to-end physics evidence | What the pilot was given |
|---|---|---|
| C1–C5 | All 15 site cases passed. C2 recorded both requested landmarks through the nav-camera segmentation in every exploration. In C3 the rover entered the pocket once and reversed 9.16–9.42 m before reaching the truck. C4 exercised the blocked-stop variant. | Surveyed routes and scripted reports; operator messages and hold times ran on the simulation clock. C4 scoring groups the station checks into the design's 14-point total. |
| Q1–Q4 | All 12 quarry cases passed. The rover descended the 95 m haul road, yielded in the truck cases, kept its footprint outside the closed area, and circled the pile on wheels. | Privileged route. The Q2 driver knew when to wait, and the Q4 driver supplied the surveyed pile dimensions. Those passes do not validate visual truck recognition or an agent's independent estimate. |
| A3–A4 | All six cases passed. A straight inspection lap initially found one damaged fence section on the third seed. Moving closer and looking toward the fence found both on all seeds. The four-lane map pilot's worst row-end error was 4.0 mm. | Reference drive, semantic camera masks, ideal RGB-D and camera poses. The map used visible stems and a known row axis. |
| A1–A2 | Instrumented first-lane runs measured a blade within 6–17 mm of a visible weed on three A1 seeds and one A2 seed. A longer A2 no-fault run reached the second lane, then stalled after hitting 3 of 90 weeds and 1 of 252 crops. The 80% weed criterion was missed. Full A1 and A2 acceptance remains open. | Native LocalControl and four Rhizome arm planners, with true roots for visible plants and a 40 mm strike proxy. The long run used surveyed lane waypoints. |

Separate short native LocalControl checks drove and stopped on all 42 early portability scenes. Three stops fell within the pilot's strict 0.20 m radius; the range was 0.178–0.244 m. These checks used the navigation chassis and do not substitute for the farm payload runs.

## Evidence and reproduction

On Thunder the checkouts are in `~/construction-sim/{alamin,rhizome}` on their local `sim/gen3-inboard-agent` branches. The compatible native host is in `~/construction-sim/verified-offroad/host`. The simulation build and scripted evidence work without the learned navigation package. The live comparison still requires the trained `nav_grid_4_nav` artifact. The mirror packages found on the machine use a different camera/input/output interface. The internal model store did not authenticate using the available profiles.

The run directories below are relative to `~/construction-sim/runs`.

| Directory | Contents |
|---|---|
| `offroad-harness-release/` | Scene archives, per-case fingerprints, public missions, private task data, rendered examples, and the batch verification index. Quarry cases also have `wheel-pilot/` with measured trace and score. |
| `offroad-site-verified/` | Consolidated 15-case scores and physical traces, including C3 reverse-out and C2 visibility evidence. |
| `offroad-farm-drive/` | A3 and A4 wheel traces, sensor evidence, all iteration outcomes and the final `physical-summary.json`. |
| `offroad-farm-payload/` | Four-arm rover, first-lane strike reports, payload camera frames and individual controller logs. |
| `offroad-physical-A2-staged-final/` | Three-pass attempt, measured stall, actual strike counts and raw workers' traces. |
| `offroad-control-pilots/` | Short native-control traces from the portability scenes. |

To inspect a compiled case on this machine:

```sh
cd ~/construction-sim/alamin
export PYTHONPATH="src:../harness-venv/lib/python3.12/site-packages:../model-env/lib/python3.12/site-packages:/usr/lib/python3/dist-packages"
export MUJOCO_GL=egl
~/alamin/.venv/bin/python scripts/offroad_suite.py verify ../runs/offroad-harness-release/C3-1
```

For installation, rebuilding and live-run options, see [Running the offroad harness evaluations](offroad_eval_usage.md).
