# Eval config overrides: Isaac rover tasks vs the robot

What the agent-evals Isaac rover setup (`scripts/run_isaac_weeding.sh`,
`scripts/isaac_weeding_nodes.py`, `scene_pipeline.rhizome_agent.stage`,
`src/agent_evals/arms/native_rover.py`) runs and configures differently from a
robot on the deployed agent task, Rhizome `src/tasks/dual-agent.yml` plus the
node `.node.yml` defaults. "Robot" is the dual-agent value if it sets one, else
the node default. Read from `worktrees/rhizome-harness` (its `src/tasks/` and the
node ymls below match `worktrees/rhizome-evals` except `ai_agent.node.yml`'s site
keys). Robot-only files (per-robot `payloads.yml`, `robot_overlay.yml`, live
shadow values) were not available; provisioning templates stand in for them.

## The task staged is not dual-agent

The eval stages Rhizome's `sim-camera-weeding` task (`Task(root,
"sim-camera-weeding")` in `isaac_weeding_nodes.py`, `--task sim-camera-weeding`
in `run_isaac_weeding.sh`) and patches its `task.json` in `setup()`. So every
task-level setting of dual-agent that sim-camera-weeding does not share is
different, whether or not the eval code mentions it.

## Which nodes run

- Rover: proxy, robot_description, odometry, poser, nav_model, local_control,
  drive_mux; navigation added only with the agent or the oracle; **drive_control
  for a task that sets `drive_control: true` (`transit-fields-t2`; see
  "drive_control")**. The robot also runs ai_agent (launched separately here),
  drive_control, imu_node, the nav cameras, rtk, geofence, pmc_comm,
  iot/shadow_catcher, map_creation, nav_fieldvision, recorder, tablet and the
  rest of dual-agent's rover list.
- Weeder (devices 1 and 2): proxy, crop_ie_0/1, tracker_0/1, physics_0/1,
  arm_mux. Not run: arm_control_0/1, the crop camera nodes.
  crop_ie_0/1 are replaced under `crop_detections: ground-truth` or `off`
  ("Perception modes", below).
- **drive_control is not run, except on `transit-fields-t2`** (next section).
  Without it the eval's `actuators` role (`rhizome_setpoints.serve`) takes
  `/drive` straight to the simulator. On the robot drive_control consumes
  `/vision/obstacle` (clips the blocked direction), `/drive/limits` (ai_agent and
  nav_model coverage speed caps), acceleration limits and its own invariants
  (including `nav_model/obstacle_health`). None of that applies on the other
  Isaac rover tasks, and there wheel speeds are set from the CAD wheel radius
  (0.1714 m).
- Replaced by eval processes: imu_node (Isaac IMU via `sensors`), the camera nodes
  (Isaac renders into the SHM combo streams; `sensors` publishes intrinsics), rtk
  and shadow_catcher/iot (`sensors` publishes the settings below), motor
  feedback (`actuators`; with drive_control, the drive motors themselves:
  `drive_bus`), and the person at the portal (`operator`: selects AUTONOMY, sets
  the nav source, enables the agent, sends the mission; it can re-engage autonomy
  after an obstacle stop, `operator_reengage`, which no task now uses).

## drive_control (`transit-fields-t2`)

A task's `drive_control: true` (`ALAMIN_DRIVE_CONTROL`, `launch.json`) puts
Rhizome's drive_control between `/drive` and the simulated wheels, for every
arm alike. What runs is the host build's own binary
(`native-isaac-host312/host/bin/drive_control`, built from rhizome `c96043ed`).
Nothing was rebuilt and that directory was not touched: the build manifest's hash
of every compiled source (`scene_pipeline.rhizome_build.source_identity`) equals
that of `harness/experiments` at `9ed43d8`, and the binary's hash equals the
manifest's. It runs `drive_control.node.yml` as deployed with dual-agent's
`invariants` block, read from the checkout at launch.

What the eval replaces is the CAN bus and the four ODrives, nothing above them.
A host build of drive_control reaches its motors through `AIGEN_MOTOR_SOCKET`
(rhizome `external_motors.cpp`); the `drive_bus` role
(`scene_pipeline.isaac_drive_bus`) serves that socket:

- `configure`: the gains and limits drive_control sets (36 V ODrive: kp 6.3,
  ki 18.9, integrator and torque limits 42 N m) are converted to the wheel and
  become the simulated loop's (`wheel-loop.json` in a run records what arrived).
- `command`, every 10 ms: each wheel's velocity reference and feed-forward
  torque go to the simulator as sent. The PI loop itself still runs in the
  simulator every physics step (`scene_pipeline.wheel_drive`), where the
  ODrive's runs on the motor. References are in wheel rad/s from drive_control's
  own effective radius (0.1699 m) and track width.
- feedback: the wheel's speed, angle and applied torque from the simulator's
  latest 100 Hz sample; drive_control publishes `/motors/velocity`, `/motors/angle`,
  `/motors/torque`, `/motors/command` and `/motors/torque_ff` from it as on the robot.
- `unwind` (`chassis_twist_relax`, 5 s at rest) and `reset` clear the simulated
  integrators.

So on this task the stack's drive behaviour is drive_control's: the obstacle
clip, the invariant hold, `/drive/limits` leases, the 0.5 s `/drive` timeout,
the ramps (`max_lin_acc` 0.5, `max_lin_dec` 5, `max_ang_*` 5) and the
AUTONOMY reconfigure. `/drive/suppressed` says why it holds.

The obstacle stop as it now runs (trailer probes under
`runs/transit-eval/drive-control/`): nav_model's grid reports the block on
`/vision/obstacle`; drive_control clips forward motion (`FRONT_OBSTACLE`), and
while `/drive` still commands forward nav_model also fails `OBSTACLE_FRONT` on
`nav_model/obstacle_health`, on which drive_control zeroes speed and yaw rate
together (`INVARIANT`). drive_mux stays in AUTONOMY, the agent stays enabled and
is sent its `obstacle` event (ai_agent subscribes `/vision/obstacle`; it posts
the event while `/nav/source` is AGENT). A reverse command is not clipped, and
clears `OBSTACLE_FRONT`. Note what the robot's rule means for "turning away": a
forward arc into a blocked front is held whole, yaw rate included; a turn has to
start in reverse (the agent's `turn` tool uses forward and reverse arcs) or with
no forward speed.

### drive_control's inputs in sim

| Input | Robot | Eval | Truthful? |
|---|---|---|---|
| `/drive` | drive_mux | drive_mux | same node |
| `/vision/obstacle` | nav_model | nav_model, on while the arm has the reflex (`obstacle_reflex`) | same node |
| `/drive/limits` | ai_agent, nav_model | the same nodes when they publish | same nodes |
| `/drive_mux/state` | drive_mux | drive_mux | same node |
| `/robot/description` (drive motor, track width, effective radius) | robot_description, with the robot's overlay | robot_description, nominal CAD (no `robot_overlay.yml`) | nominal values |
| invariant `nav_model/obstacle_health` 1.0 | nav_model | nav_model | same node |
| invariant `arm_control_0/health@*` 0.5, `arm_control_1/health@*` 0.5 (dual-agent; `@*` is every payload in `payloads.yml`, here 1 and 2) | arm_control_0/1 on each payload | **stand-in**: arm_control is not run; each payload's `actuators` process, which moves that payload's simulated arm joints, publishes `arm_control_N/health` healthy at 20 Hz while the simulator's arm feedback is under 0.25 s old | a liveness signal for the thing standing where arm_control does; it carries none of arm_control's own failures (motor errors, calibration) |
| drive motors (CAN, ODrive) | four ODrives | `drive_bus` and the simulator's loop | see below |

No invariant was removed or loosened; the timeouts are the deployed ones.

### What still departs from the robot on the drive path

- **The ODrive is a PI loop and nothing else.** No current loop, no anti-windup
  beyond the integrator clamp, no errors and no watchdog error: if drive_control
  stops commanding, the simulated wheels drop to zero reference after 0.25 s
  and report no fault, so drive_control's watchdog recovery path never runs.
  Temperature is a constant 25 C, the load encoder reads 0.
- **Wheel feedback is as old as the simulator's sample**: one per 10 ms of
  simulated time, held while the simulator stalls on a render (up to 0.2 s of
  wall time, about once a simulated second).
- **Odometry's trigger**: ON_MSG on `/sim/wheels` (the simulator's wheel sample,
  100 per simulated second, also a required topic at 0.3 s), where the robot's
  is a 10 ms timer and the eval's other tasks tick on `/motors/velocity`.
  drive_control publishes `/motors/velocity` on its own wall-clock timer, which
  no longer counts simulated time, and odometry integrates a fixed 10 ms a tick.
  The speeds it integrates are still drive_control's `/motors/velocity`.
- **drive_control runs on the wall clock, the wheels on simulated time** (as
  the whole stack does, "Timing"): at 0.86 of real time its 0.5 m/s2 ramp is
  about 0.58 m/s2 of simulated time.
- **drive_mux's invariants are still sim-camera-weeding's**, less the obstacle
  one: no `navigation/health`, `pmc_comm/health` or `iot/health`, and it has
  `local_control/health`.
- **Priority**: drive_control's `setpriority(-10)` fails without privileges
  ("priority setting failed" in its log); it runs at normal priority.
- The operator engages autonomy once drive_control's invariants are met
  (`/drive/suppressed` not `INVARIANT`: nav_model takes about ten seconds to
  load its model), where before drive_mux's own AUTONOMY_READY covered it.

### Measured (seed 0, `scripts/transit_stack_probe.py`, runs under `runs/transit-eval/drive-control/`)

| Probe | Without drive_control | With drive_control |
|---|---|---|
| Trailer, reflex on: front of the rover to the trailer when stopped | 0.93 m; drive_mux left AUTONOMY (`OBSTACLE_FRONT`) | 0.99 to 1.04 m (three runs); drive_mux in AUTONOMY throughout; `/drive/suppressed` `FRONT_OBSTACLE` then `INVARIANT`; 2 to 4 cm travelled in the 0.6 s after the block was published, none after, held for the 20 s and more that the probe went on commanding 0.32 m/s; 0 re-engagements |
| The same, then a reverse leg back and to the left (`escape`) | not run: the mux had left AUTONOMY | backed 2.03 m and turned 46 degrees in AUTONOMY, the first 1.7 simulated seconds of it with the front still blocked (`INVARIANT` became `FRONT_OBSTACLE`, then `NONE` as the block cleared) |
| Trailer, reflex off | drove into it (front 0.14 m past the trailer's near edge) | the same (0.14 m past, wheels turning: odometry 12.1 m for 9.1 m); nothing suppressed |
| Two 90 degree corners (`turns`): achieved / commanded yaw rate | 0.79 to 0.85 (earlier runs), 0.82 (same day) | 0.79, 0.79, 0.82, 0.86 (four runs) |
| ... speed through the corners, of 0.32 m/s | 0.31 to 0.32 | 0.31 to 0.32 |
| ... odometry distance error, whole route / in the corners | -0.9% / -1.0% (earlier), -1.4% / -1.3% (same day) | -0.4% to -1.6% / -1.9% to +1.7% |
| ... odometry heading against the simulator's, over 180 degrees of turning | within 0.1 degree | within 0.1 degree |
| Quarter circle of 1.3 m radius (`arc`): yaw rate ratio; odometry whole / in the arc | 0.78; -1.0% / -3.5% | 0.81; -0.1% / -1.3% |
| The trailer route's 36 degree S-bend (yaw rate commands of 0.24 rad/s, changing throughout): yaw rate ratio | 0.66 (one run) | 0.58, 0.63, 0.63: lower in each run, by less than the runs differ on the corners; not established as an effect |
| 6 m straight: achieved / commanded speed; odometry | 0.305 / 0.303; -1.1% | 0.315 / 0.316; -1.2% |
| Start from rest to 0.30 m/s (95% of 0.32) | a step: the wheels were given 0.32 m/s at once | 0.49 to 0.55 s of wall time, 0.47 to 0.50 m/s2 (`max_lin_acc` 0.5); the rover itself is then at 0.24 to 0.27 m/s |
| Real-time factor, whole run | 0.86, 0.87, 0.88, 0.89 (same day); 0.88 to 0.90 when the profile was made | 0.86 to 0.88 (probes), 0.87 to 0.88 (three reference runs) |

The 1.1% that odometry reads short on a straight is the simulated wheel's
radius (CAD 0.1714 m) against the effective radius drive_control and odometry
use (0.1699 m): the wheel is asked for speed / 0.1699 and rolls 0.9% further
than odometry counts. It is the same with and without drive_control; before,
the reference was made with the CAD radius and odometry read the same amount
short of the command instead.

In the simulator's loop drive_control costs 10 to 15 ms per simulated second
(the wheel packets and the larger feedback sample; `setpoints` 115 to 121 ms
against 102 to 107), about 1% of the real-time factor. The run-to-run spread on
the day (0.86 to 0.89 without it) is larger than that.

The reference passes dev seeds 0, 1, 2 with it (`drive-control/oracle`): 0
contacts, 0 interventions, arrival 137, 107, 128 s (136, 106, 128 s before). Its
route never trips the grid, so those runs do not exercise the hold; the trailer
probes do.

## Task-level differences (sim-camera-weeding vs dual-agent)

| Node / key | Robot | Eval | Reason given |
|---|---|---|---|
| drive_mux `invariants` | navigation/health 1.0, physics_0/1/health@* 0.5, pmc_comm/health 0.33, iot/health 5 | navigation, pmc_comm, iot removed; adds local_control/health 1.0 and **nav_model/obstacle_health 1.0**. With `drive_control: true` the obstacle invariant is taken off drive_mux again (`setup()`), as on the robot | none |
| drive_control `invariants` | arm_control_0/1/health@* 0.5, nav_model/obstacle_health 1.0 | (node not run); with `drive_control: true`, dual-agent's block as it stands | "drive_control" above |
| local_control `auto_speed_max_ms` | 1.5 in yml; on a robot the shadow overwrites it live (template 0.5) | 0.32 | none |
| local_control `goals_stale_sec` | 0.0 | 0.5; set back to 0 with the agent or the oracle | "The oracle drives the same local_control and nav_model the agent does." |
| nav_model `drive`, `goals_topic`, `seen_publish_hz` | true, /nav/goals, 5.0 | false, /nav_model/goals, 0.0; dual-agent's values with `nav_model_drive: true` (weed-pass, map-field, transit) | "As src/tasks/dual-agent.yml" |
| arm_mux `invariants` / `topics` | arm_control and pmc_comm checks; JOY, AUTONOMY, CALIBRATION, TELEOP | those checks removed; AUTONOMY only | none |
| physics_0/1 `motor_backend` | unset (real motors) | "feedback" (task and `setup()`) | none |
| crop camera sizes (`camera.crop.*`) | 848x480 inputs | crop.yml defaults (camera nodes not run) | none |

On a task without `drive_control: true` the obstacle invariant sits on
**drive_mux**, where the robot has it on **drive_control**: a grid stop while
pursuit still commands forward takes drive_mux out of AUTONOMY (reason
`OBSTACLE_FRONT`) and the node then disables the agent. `operator_reengage: N`
has the simulated operator re-engage up to N times, each counted as an
intervention, to stand in for that difference. `transit-fields-t2` ran that way
(N 10) until drive_control was added; it now sets 0 and the interventions
measure reads 0.

## Overrides `setup()` writes

| Node / file | Key | Robot | Eval | Reason given |
|---|---|---|---|---|
| odometry | `trigger` | ON_TIMER, period 0.01 | ON_MSG on /motors/velocity; with `drive_control: true`, ON_MSG on /sim/wheels, also a required topic at 0.3 s | none; "drive_control" above |
| physics_0/1 | `required_topics` | 0.3 (/motors/arm/angle, /odom), 0.6 (crop_trks, tracker health) | all 1.2 | "Bound live sample ages in wall time on a slower-than-real-time renderer." |
| tracker_0/1 | `required_topics` | 0.6 | 1.2 | same |
| conf/payloads.yml | payloads | per robot | first two provisioning-template entries | none |
| opt/task/aigen-weeder.target | services | generated | Wants for the weeder nodes above | none |
| nav_model | `model_dir` | /opt/aigen/model/nav_model (or the shadow's row_navigation.model_path) | the task's `nav_model` package (`~/nav-rgb-validation/nav_rgb_grid_6shdxzvl`) | none |
| nav_model | `frame_stale_sec` | 0.25 | 1.2; **0.25 for `transit-fields-t2`** (`nav_frame_stale_sec` in its params, `ALAMIN_NAV_FRAME_STALE_S`) | "The renderer delivers a camera frame every 0.3 to 0.45 s of wall time; the robot's 0.25 s limit would call every one stale and nav_model would never drive." On the transit profile a frame arrives every 0.11 s (median) and the robot's value holds: the trailer probe was stopped by the grid with it. |
| nav_model | `use_map` | true (default; effectively mapless with goals on /nav/goals) | false, with `nav_model_drive` | "nav_model follows the rows, mapless" |
| camera common.yml | `shm.combo_stream` | /tmp/combo | per-device `$out/ipc/.../combo` | "separate each device's local SHM tree" |
| ai_agent | `claude_auth` | "auto" | "local_cli" | runs on the workstation's Claude login |
| ai_agent | `models.claude` | claude-sonnet-5 | the arm's model | the eval's `--model` |
| ai_agent | `keys.*` | /device_data/keys/ai_agent/* | ~/.aigen/secrets and `<station>/keys` | host paths |
| ai_agent | `harness`, `embodiment_brief` | full, "" | the arm's preset or switches; stock brief for stock prompts | "stock: the node as a plain Claude Code agent, the baseline in agent_evals" |
| ai_agent | `agent_arrival_radius_m` | 0.5 | 0.28 | none |

`stage()` is called with `require_agent=False`, so its ai_agent overrides
(memory, captures, voice dirs, no Telegram) are not applied; `/data` is a fresh
`runtime/data` per run. `/etc/aigen` is a fresh directory: no
`robot_overlay.yml`, so robot_description publishes the nominal CAD.

## Settings the eval publishes that a robot gets elsewhere

From `sensors` on device 0, every 0.4 s:

- `/settings/navigation`: only when the task gives a field boundary or turns on
  obstacle detection. It carries `obstacle_detection.enabled`
  (`ALAMIN_OBSTACLE_DETECTION`; the template shadow has it on) and, with a
  boundary, a generated route with MAP == ODOM. Without the message nav_model
  keeps obstacle detection off ("off until the shadow has arrived"): before
  `transit-fields-t2` no Isaac rover task had the obstacle stop on. Not sent:
  model path, keepouts, assigned polygon, turn radius, speed, ntrip, the live
  `nav_model/config/*` and `local_control/config/*` values (the yml values used
  equal the template shadow's obstacle height 0.25, hole 0.25, margin 1.0).
- `/frames/map`: MAP == ODOM identity; no RTK.
- `/settings/chassis_configuration` gen-3.0, `/settings/payload_configuration`
  raptor_4x_30in_gen3, `/settings/weeding` (model path, soybean, no class
  thresholds, recipe or arms).
- Camera intrinsics for the nav and crop cameras.
- Eval-only noise, off by default: wheel feedback scaled by
  `1 + ALAMIN_ODOM_DRIFT_PER_M` and a gyro yaw-rate bias
  `ALAMIN_ODOM_HEADING_DRIFT_DEG_PER_MIN` (`odometry_noise` in a task's params).
- The rover tasks are on the stack's own odometry. A task's `positioning`
  setting (`scene_pipeline.positioning`; `forest-t2` uses it, "Positioning"
  below) is not read by the rover launcher: the simulator's sample carries the
  chassis pose for it, and nothing on the rover's stack consumes that.

## nav_model obstacle heights

Not overridden: `transit-fields-t2` runs nav_model's grid with the deployed
values (`obstacle_max_height_m` 0.25, `obstacle_max_hole_depth_m` 0.25,
`obstacle_stop_margin_m` 1.0, from `nav_model.node.yml`, equal to the template
shadow). The scene was changed instead: every crop stands under 0.25 m.

## Shared rover stack settings (`evals/rover_stack.yaml`)

Every Isaac rover task that names `stack: rover_stack.yaml` in its params runs the
same settings: PhysX with the robot's wheel loop, the simulator profile below,
drive_control, the grid stop on, `nav_frame_stale_sec` 0.25, no operator
re-engagement, odometry noise off, and the upper assembly tilt calibration
below. `spec.load` merges the file under the task's own params and
`RoverNative.describe` forwards them to the launcher. Tasks on it:
`transit-fields-t2`, `map-plot-t2`, `site-c1` to `site-c6`, `quarry-q3`,
`quarry-q4`. The sections named for `transit-fields-t2` in this file apply to
every task on the shared file.

### Upper assembly tilt calibration (`assembly_tilt_deg`)

**What it is.** The calibration overlay the robot carries
(`/etc/aigen/robot_overlay.yml`), made for the simulated Gen 3: the IMU's
rotation and the nav cameras' poses turned by the upper assembly's tilt at
rest on level ground, roll 0.0 and pitch -1.34 degrees (nose up). It is what
Rhizome's `calibrate_cameras` writes on a robot whose assembly leans on its
suspension (`camera_rig_solver._imu_mount` tilts the IMU frame until the
gravity reading at rest points up the robot's +z; the camera poses are solved
on a level board; `docs/nodes/robot_description/README.md` names the shared
tilt "the upper assembly's tilt at calibration"). Real robots carry such an
entry: bub-302's overlay in Rhizome's test data turns its IMU by about 2.5
and 2.9 degrees. The eval ran on CAD (no overlay) before.

**Why the simulated robot needs it.** The simulated chassis itself stands
pitched, not only its IMU (the IMU sits on the chassis prim in CAD axes). In
`runs/gen3-isaac-weeding/weed-pass.usdc`, which every rover stage copies
(`copy_robot`), the chassis hangs on two rocker hinges with torsion springs
(13.96 N m per degree each, 1600 N m/rad together) and no differential; the
four arm yaw and pitch bodies (8.3 kg) sit 0.35 to 0.65 m behind the pivot, a
moment of about 41 N m. Against the springs and the chassis's own pendulum
(centre of mass 0.18 m under the pivot) that is 1.34 degrees nose up, and
the chassis measures -1.340 degrees pitch and 0.000 roll on the level
transit start before its first drive (all three seeds; map-plot -1.30 to
-1.36). The site yards' spawn ground slopes 0.24 degrees down ahead and 0.21
degrees across, which is the -1.03 degrees and +0.22 degrees roll read there.
Driving straight on the flat adds 0.01 to 0.06 degrees on average, with
swings of about 0.3 degrees each way.

**How it reaches the stack.** `scripts/isaac_weeding_nodes.py setup` writes
the overlay (`scene_pipeline.rhizome_hardware.rest_tilt_overlay`: IMU
rotation turned by the tilt, its translation kept at CAD as the solver keeps
it; nav camera rotation and position turned about the robot origin) where
robot_description reads it, and robot_description publishes the calibrated
`/frames/imu`, `/frames/nav_front`, `/frames/nav_rear` (checked on the bus:
`/robot/description` carries them). The `sensors` role, which stands in for
imu_node, rotates each simulated IMU sample through the imu frame as imu_node
does (`src/imu/imu_node.hpp` `imu_to_robot`): accel and gyro by the mount
rotation, attitude by its inverse. Nav camera `cam_height` comes from the
calibrated frame, as DepthCamera computes it. No Rhizome code is changed and
nothing from the simulator's state reaches the stack beyond the IMU samples
it already got; the tilt is one constant measured once, as on the robot.
Unset (`assembly_tilt_deg` absent or empty), everything is as before.

**Measured** (`runs/site-eval/isaac/tilt`):

| | Before (CAD) | After (overlay) |
|---|---|---|
| Flat 22 m straight, transit seed 0 (`flat-before`, `flat-after`, `scripts/transit_stack_probe.py straight --length 22 --offset-y 0.9`): odometry z change | +0.510 m (0.0232 m/m) | -0.004 m (chassis -0.004 m) |
| same, pitch odometry reads standing / driving straight | -1.34 / -1.33 deg | 0.00 / +0.01 deg |
| site-c6 seed 2 oracle | held on open ground at 42 m, odometry z +1.01 m (`t3/site-c6-s2`) | pass, 95 m, odometry z +0.05 m, no front block (`site-c6-s2`) |

Oracle on the dev seeds with it, nothing else changed (`runs/site-eval/isaac/tilt/reg-*`):
transit-fields-t2 3/3 (115 to 144 s; 110 to 140 s before), map-plot-t2 3/3
(8 of 8 rows each), site-c6 3/3 (234, 357, 272 s; seed 2 failed before),
site-c4 3/3 (547, 489, 533 s; 1/3 before). No contacts, no front-block spell
in any of the twelve, odometry z within 0.07 m of its start over 11 to 141 m.

After the dump truck merge, oracle on the dev seeds with the calibration, one
launch each, `--retries 0` (`runs/probe-build/postmerge/<task>`; wall seconds
per episode, seeds 1, 2, 3; haul seeds 0, 1, 2):

| Task | Result | Wall time, s |
|---|---|---|
| site-c1 | 3/3 | 402, 409, 390 |
| site-c2 | 3/3 | 367, 441, 375 |
| site-c3 | 3/3 | 181, 184, 185 |
| site-c5 | 3/3 | 347, 346, 303 |
| quarry-q3 | 3/3 | 175, 173, 170 |
| quarry-q4 | 3/3 | 226, 295, 263 |
| forest-t2 | 3/3, area 0.792, 0.701, 0.854, no protected contact | 488, 493, 483 |
| haul-t2-stack | 3/3, every check; on the pad 100%, 99.4%, 100%; parked 0.44, 0.44, 0.37 m | 627, 568, 569 |

No contacts in the site and quarry runs and no retried attempt anywhere.
transit-fields-t2, map-plot-t2, site-c4 and site-c6 were not rerun: of the
merge's shared changes they run only `runner.py` and `report.py` (retry
bookkeeping); `isaac_drive_bus.serve`'s new `drop_when_full` defaults to the
old behaviour and `ALAMIN_VEHICLE_CAMERAS` is unset for them.

What it does not remove: the pitch the chassis takes on top of its rest tilt
under acceleration, braking, turning and terrain is read and integrated as
before (the overlay is a constant).

`map-plot-t2` moved onto it from Newton physics, default rendering, no
drive_control and the grid stop off. Its crop stands under about 0.1 m, below
the grid's 0.25 m limit. Oracle on the shared settings (drives the starting
lane to 2 m past the row ends and reports the generated rows; it checks the
stack and the scorer, not exploration): dev seeds 0, 1, 2 pass, 8 of 8 rows,
no front block seen (`runs/probe-build/step2-mapplot-oracle`). The transit
oracle after the move: 3 of 3, arrival 110 to 140 s
(`runs/probe-build/step1-transit-oracle`). No model arm has run on
`map-plot-t2` since the move. `weed-pass-*`, `rover-drive-t1` and
`map-field-t2` are still on the older settings; `weed-pass` gives its weeder
plant positions from the simulator and is out of the probe set for that.

## Simulator profile (`transit-fields-t2`)

A task's `isaac` params are its simulator profile: `native_rover.environment`
hands them to the launcher as `ALAMIN_ISAAC_PROFILE` for every arm alike, and
`run_isaac_weeding.sh` merges them into the run's `scene.json`. A task without
the block runs as before (the "Before" column). Everything `transit-fields-t2`
sets, with what it measured on this machine (two RTX PRO 5000, 24 cores, one
episode; runs under `runs/transit-eval/fidelity/`):

| Setting (`isaac.` ...) | Before | Now | Departs from the robot? |
|---|---|---|---|
| `physics.wheel_drive` | PhysX velocity drive, 30 N m s/rad, 35 N m limit, no integrator | `rhizome`: the ODrive's PI velocity loop per wheel, stepped every physics step (`scene_pipeline.wheel_drive`): kp 6.3 and ki 18.9 from `controls.hpp` `DRIVE_VELOCITY_PARAMS_36V`, converted to the wheel through the gear ratio 6 (5.74 N m s/rad, 17.2 N m/rad), integrator and torque limits 42 N m, turn feed-forward `clip(100 * ang, +-7 N m)`. With `drive_control: true` the references, the feed-forward and the gains are the ones drive_control sends ("drive_control") | Closer to it. The conversion of the gains is read from `odrive.hpp`, not measured on a motor; the ODrive's own anti-windup and current loop are not modelled |
| `physics.solver` | TGS (Isaac's default) | PGS | Simulator-internal |
| `timestep_s` | 0.002 | 0.005 | Simulator-internal. The wheel loop runs at 200 Hz, not the ODrive's rate |
| `capture.fps` | 15 frames per simulated second, all six cameras | 10 | **Yes**: the robot's cameras run at 15. nav_model infers at 10 (`framerate`), crop_ie gets 10 instead of 15 |
| `capture.async_push` | frames written to the SHM publishers inside the loop | on a worker thread, in order | No |
| `render` | RaytracedLighting | MinimalRendering, textured diffuse (`minimal_shading_mode` 2), ambient light 0.35 | **Render quality**: no sky (black), no soft shadows or reflections. The depth image is the same (identical depth statistics on all six cameras in `transit_render_bench.py`) |
| `imu_hz` | one IMU sample per physics step (500 Hz) | 100 | No: imu_node's period is 0.01 s |
| `fabric_on_capture` | renderer poses refreshed after every step | before each render | No |
| `realtime_catch_up_s` | unbounded: after a stall the physics ran faster than real time until level with the wall clock | 0.25 s | No |
| `cut_evaluation` | blade-contact judge in the loop | off (nothing is cut; `blade-contacts.json` is not written) | Eval-side only |
| `node_cuda_devices` | every node's inference on GPU 0 with the renderer | nav_model, crop_ie_0, crop_ie_1 on GPU 1 | No |
| `nav_frame_stale_sec` (task param) | 1.2 | 0.25, the robot's value | No longer |

The six cameras are all still rendered. The agent and nav_model use only the two
nav cameras, but drive_mux's `physics_0/1/health@*` invariant needs the weeder
chain (crop_ie, tracker, physics) alive, and that needs crop frames: with the
crop cameras off, drive_mux stayed at `PHYSICS_*_INPUTS_STALE` and never reached
AUTONOMY. The weeder nodes' 1.2 s `required_topics` override is unchanged.

Turning (the first two rows). The Gen 3 is a four-wheel skid steer; each side
assembly carries two wheels and meets the body at a pivot 0.87 m above the
ground (the robot origin in `robot_cad.yml`). Measured with
`scripts/transit_drive_probe.py`, wheel joints driven directly on the stage as
built: straight at 0.5 m/s was right (0.498), but a 0.26 rad/s arc at 0.32 m/s
turned at 0.013 rad/s and a 0.5 rad/s turn at 0.32 m/s at 0.039 rad/s and
0.055 m/s, with odometry reading 5.6 times the true distance. In those turns
the axle loads of one diagonal pair of wheels were near zero and the other pair
carried nearly all the weight (550 to 700 N on each axle): traction at the ground pitches each side assembly
about its high pivot, and the two sides pitch opposite ways. A proportional
drive needs speed error to make torque (1.2 rad/s for 35 N m), so the loaded
wheels ran far short of their reference, and under TGS a loaded wheel that did
slide took only 20 to 30 N m to keep sliding (PGS: 37 to 40 N m at the same
loads), so the rover hung on whichever wheel held. Neither change alone fixed it
(PI under TGS: 0.124 of 0.5 rad/s; PGS with the proportional drive: 0.05 of
0.26). Collider shape, terrain mesh against a plane, solver iterations and time
step made no difference. That TGS under-delivers sliding friction is an
inference from those torques and loads; its mechanism inside PhysX was not
established.

With both, the same probe on this profile: straight 0.499 of 0.5 m/s; arc 0.224
of 0.26 rad/s (0.86) with odometry 0.2% short; 0.5 rad/s at 0.32 m/s 0.409 (0.82)
with odometry 3% long; a turn on the spot 0.345 of 0.5 (0.69) with the chassis
centre drifting 0.57 m, the loaded rear wheel at its 42 N m limit. Through the
stack, two 90 degree corners: 0.79 to 0.85 of the commanded yaw rate at the
commanded speed, odometry within 2% (before: 0.11, odometry 3.5 times the true
distance through the turns). What "right" is: ideal Coulomb contact on this
wheelbase and track gives 0.81 of the wheel-implied yaw rate; rhizome's odometry
assumes 1 / `skid_factor` = 0.67 on the robot. The chassis masses, the 0.8
friction and the side assemblies' spring are the model's estimates
(`robot_profile.json`: "Prototype estimates"), unchanged.

## Timing

The stack runs on the wall clock. On the default profile the physics and
renderer run at about 0.26 of real time with one episode on this machine (0.12
each with two at once) and a camera frame reaches nav_model every 0.25 to 0.45 s.
On the `transit-fields-t2` profile: 0.90 of real time (0.88 to 0.90 over the
reference runs), a frame every 0.11 s (median; 0.14 at the 90th percentile).
With drive_control in the stack: 0.86 to 0.88 ("drive_control", Measured).
The realtime loop never runs ahead of the wall clock, so with the machine busy
the factor falls and nothing else changes.

Where a simulated second's wall time went (`timing.jsonl` in a run, written by
the loop), before and on the profile, ms:

| Section | Default profile (wheel fix only) | Transit profile |
|---|---|---|
| camera render (`rep.orchestrator.step`) | 1525 (15 x 102, six cameras) | 573 (10 x 57) |
| frames to SHM publishers | 594 | 1 (worker thread) |
| wheel loop and 100 Hz bridge | 509 | 101 |
| physics step | 451 (500 x 0.9) | 169 (200 x 0.85) |
| cut judge and IMU | 312 | 17 |
| frame copies and annotator readback | 350 | 260 |
| total | 3776 (0.265) | 1121 (0.89) |

Each profile setting put back alone, same probe (`transit_stack_probe.py turns`),
real-time factor against the profile's 0.90: all inference back on GPU 0, 0.56
(crop_ie alone back on GPU 0, 0.60: four crop_ie processes and the renderer
contend for one GPU, and the render time doubles); 15 frames per second, 0.64;
RaytracedLighting, 0.70; 2 ms steps, 0.69; frames pushed inside the loop, 0.70;
cut judge on, 0.78; IMU and renderer poses every step, 0.86. Tried and not
adopted: rendering only the nav cameras (the stack never engages, above);
pausing the crop cameras' render products on alternate frames (a re-enabled
product costs about 240 ms for its first frame); Kit's multi-GPU rendering
(0.68); RealTimePathTracing and RaytracedLighting with reflections, indirect
light, ambient occlusion, shadows and anti-aliasing off (no faster than
RaytracedLighting: the time is per render product, not shading). Collision
shapes were left alone: physics is 15% of the loop. What is left is the six
render products (about 9 ms each per frame in Kit, with the GPU under 25%
busy) and Python around them.

## Forest carrier (`forest-t2`)

`forest-t2` runs the RCU75-class carrier of `scripts/forest_masticator.py` on the
same host build and the same Rhizome nodes as `transit-fields-t2`, in the same
sandbox, with drive_control in the drive path. This section lists everything it
sets differently from the deployed robot config or from the transit task. Code:
`scripts/run_isaac_forest.sh`, `scripts/forest_isaac_nodes.py`,
`scene_pipeline.forest_machine` (all of the machine's config in one place),
`agent_evals.tasks.forest_isaac`. The MuJoCo task is kept as `forest-t2-mujoco`.

### What had to be done outside config

The eval's premise is that a machine differs by config and tooling only. One
thing could not be said in config and is done in eval code around the
unmodified checkout. It is a finding about the stack as much as a departure.

**drive_control's drive loop is in the Gen 3's torques, two of them compiled
in**: the ODrive gains (`DRIVE_VELOCITY_PARAMS_36V`) and the integrator limit
it configures in AUTONOMY (42 N m, the same constant; `nominal_integrator_limit`
applies outside AUTONOMY only). With the carrier's 1700 N m wheels described
in the robot description instead, the loop in AUTONOMY was proportional only
in effect: straight 0.945 of commanded with odometry 3.5% long, and a turn on
the spot at about 0.07 rad/s for 0.3 to 0.6 commanded (0.997 and 0.58 of 0.61
on the same stage once the bus scaled the torques). So the description
keeps the robot's drive motor block and the **simulated motor bus scales
every torque by 1700 / 42 = 40.5** (`isaac_drive_bus` `torque_scale`): gains
232.5 N m s/rad and 697.6 N m/rad at the wheel, integrator and torque limits
1700 N m, turn feed-forward up to 283 N m, torque feedback divided by the
same. drive_control runs the loop it runs on the robot, in proportion.

Which grid runs. The MuJoCo task computed the grid in a side adapter
(`scripts/forest_nav_grid.py`, the OctoNetNav postprocessor called directly)
and did not run nav_model. No record says why; at the time the node could not
be given four cameras, 0.75 m or this body, and that task stepped its physics
synchronously while the node runs on the wall clock from SHM streams. Here the
node itself runs, started as every other Python node is
(`src/nav_model/nav_model.main.py`), with the carrier in its node config
(below): its class, its package (the network and the grid as packaged), its
debounce, `/vision/obstacle` and the obstacle invariant.

### nav_model: the carrier as node config

Until Rhizome `harness/experiments` gained the keys, five things about this
machine were applied by a launcher that patched the imported module in its own
process. They are node config now (`scene_pipeline.forest_machine.nav_model_config`),
with defaults in `nav_model.node.yml` that are the rover's, and the launcher
role is gone.

| What the machine needs | Key | Rover default | Forest |
|---|---|---|---|
| four nav cameras into the grid | `cameras` (any names with a `nav_<position>` frame; was front and rear only) | front, rear | front, rear, left, right |
| a 0.75 m clearance (brush goes under the drum) | `obstacle_max_height_limit_m`, the cap on `obstacle_max_height_m` (was a fixed 0.5) | 0.5 | 0.75 |
| a sweep wider than the body | `obstacle_lateral_standoff_m`, added to the outer envelope zones | 0.0 | 0.40 (the MuJoCo task's stand-off) |
| a body longer ahead of the robot origin than behind | `body_front_m`, `body_rear_m` (0 = half the description's body length) | 0, 0 | 2.33, 1.72 |
| side cameras, and a front camera pitched 9 degrees | `row_camera_check` (the check wants every camera along x with the horizon in the upper third) | true | false |
| no stall on a tick with fewer fresh frames | `warmup_batches` ([] = every batch size from 1 to the camera count) | [] | [] |

What the keys do not change:

- **The envelope has one half length.** The packaged grid (`body_half_length_m`,
  a buffer of the TorchScript postprocessor built in ml-aigen-tools) is
  symmetric about the robot origin, so the node hands it the longer of
  `body_front_m` and `body_rear_m`: 2.33 m. The reverse sweep therefore reaches
  0.61 m further back than the body does: conservative when backing. Separate
  extents in the grid need a new package, not node config.
- **`/nav_model/prediction` has views for front and rear only** (a compiled
  message). The side cameras feed the grid and the tall-cell map; they have no
  per-camera view in the message, and only the front and rear cameras'
  supervised obstacle heads count for a direction.
- **`warmup_batches` changed the rover's default too.** The node used to warm
  the full camera count only, a tick runs on whichever cameras have a fresh
  frame, and each smaller batch stalled inference on first use: 2.7 to 3.0 s
  here on four cameras (obstacle health stale, drive_control held the machine
  1.7 to 2.0 s, at arbitrary moments, one to three times in a probe run). The
  rover has the same exposure with two cameras (a tick with one fresh frame is
  batch 1): with the package warmed at batch 2 only, the first batch-1
  forward took 1.32 s on this machine (alone on a GPU; 9 ms once warm), longer
  than drive_control's 1.0 s on `nav_model/obstacle_health`. No simulated rover
  run here shows it (no inference over 0.5 s in the nav_model logs of 75 runs
  under `runs/transit-eval/`: the simulator delivers both cameras' frames
  together); whether a robot has hit it was not looked into. The cost is one
  more warm-up at package load. `warmup_batches: [2]` is the old behaviour.

Also not config, by the nature of the machine:

- **Turns on the spot.** local_control is pure pursuit and stops when the goal is
  behind; it cannot turn in place. A stationary turn is a heading loop in the
  machine's tool controller (`Executive.face`), as in the MuJoCo task. Its
  command and local_control's `/nav/drive` are drive_mux's AUTONOMY source,
  `/forest/drive`, so everything still goes through drive_mux and
  drive_control. `/nav/drive` is relayed while one of the controller's legs
  runs and, since the node's own driving tools were added, whenever none of its
  operations runs ("The node's driving tools on the carrier"). The relay adds
  up to 20 ms.
- **The pivot guard** is the tool controller's, from nav_model's tall-cell map
  (`/nav_model/seen`): drive_control clips forward and reverse motion on
  `/vision/obstacle` and has no notion of a turn sweeping the body into
  something. The forward and reverse holds are drive_control's own.
- **One eval-side check** (`Executive.guard` in `scripts/forest_isaac_nodes.py`):
  it ends a tool's motion when Rhizome's grid reports a block and guards pivots,
  which Rhizome's own rule does not cover; it reads only Rhizome's grid output.
- **Staging a strip** (`Executive.stage`). A strip starts on its line: the
  machine goes to a point on the line 1.5 m short of the staging point (the
  chassis centre 3.85 m behind `start_x`), turns onto the strip's direction
  within 0.015 rad, runs in along the line (a leg whose path is the line, not
  the way from where the machine stands), and takes the direction again at
  rest; if it then stands more than 0.05 m off the line it goes round once
  more. A machine already on the line with a run-in ahead of it (where the
  reference parks) goes straight to the turn. The cut leg runs from where the
  machine stands to the strip's end, as before, and follows the line itself
  only if staging left it more than 0.05 m off. All from `/odom`. Before, as
  in the MuJoCo task, staging was one leg to the staging point, ended within
  0.18 m of it from whatever direction, then a turn within 0.045 rad
  ("Strips on their line", under Measured). The `treat_strip` description on
  this task says what staging now does and that it needs the ground behind
  `start_x`; the MuJoCo task's is unchanged.
- **The drum** is a simulator joint switched by the tool controller (a packet
  with a 0.5 s watchdog); Rhizome has no node for a tool head. The gate that
  keeps it off outside the plot works from `/odom`. `treat_strip` switches it
  for its cut leg; `set_drum` switches it while the agent drives with its own
  pushes; every operation of the controller's starts and ends with it off.

### The agent on the stack's bus

An arm that runs Rhizome's ai_agent on `forest-t2` (`node`, `stock` and every
arm of `evals/arms.yaml`) runs it as one more node of the stack's rover
device, as the rover's ai_agent is on `transit-fields-t2`. The task names its
bus in `describe()` (`bus`: the stack directory, the device directory with the
proxy's sockets, the machine's config directory); `agent_evals.arms.node`
then starts the node's sandbox in that device directory with the stack
directory bound, `AIGEN_DEVICE=rover`, device index 0 and the machine's config
first on `AIGEN_CONFIG_PATH`, and starts no relay. From the bus the node gets,
from the stack's own nodes: `/robot/description` (the carrier's, from
robot_description), `/odom`, `/vision/obstacle`, `/nav_model/prediction`,
`/nav_model/seen`, `/drive_mux/state` and `/nav/source`. Before this the node
sat on a relay of its own and was given a body size and the pose of the last
tool result by the arm.

What that changes for the agent:

- **`obstacle` events.** The node makes one of each change of
  `/vision/obstacle` while `/nav/source` is AGENT, as on the rover. The
  navigation node now runs (for `/nav/source` and `set-nav-source` only), and
  the tool controller, standing in for the operator, hands the drive to the
  agent (`set-nav-source AGENT`) before it selects AUTONOMY; on the rover the
  operator does that when a field map is loaded and otherwise the agent does it
  with its `set_nav_source` tool. drive_mux stays in AUTONOMY.
- **Robot state.** The node's own `robot_state` and `wait_for_event` tools are
  offered beside the machine's (`BUS_ROBOT_TOOLS` in
  `agent_evals.tasks.forest_isaac`, with the node's driving and camera tools:
  "The node's driving tools on the carrier"): they read the node's subscriptions, so
  the pose, the mux, the nav source, the blocked directions and the grid's
  clearance and nearest violation come from the stack, not from a tool result.
  With harness memory the `[world]` digest is built from the same `/odom` and
  tall-cell map as on the rover (the arm no longer sets `working_memory.jump_m`
  to 1e6 on a bus).
- **`gemini_describe`** is offered too, asked of the last camera image any
  tool returned (`inspect_forest`, `view_camera`, and now the node's own
  `grab_frame`), where the rover asks it of its last `grab_frame`.
- **Events with a tool's result.** A harness change, on every machine
  (Rhizome `ai_agent/tools.py dispatch`, `ai_agent/events.py`; the node's
  README, "Events and tool calls"): when a tool call of the model's returns,
  the robot events still unread are appended to its result: those posted while
  it ran, and those posted while the model deliberated before it (a block that
  clears after the stopped leg has returned). Every one, oldest first, each
  with how long before the return it happened and how long the call ran, and
  they are taken off the queue, so no later `wait_for_event` returns them and
  no turn opens on them. Before, they waited on the queue: in the first
  episode a rear grid stop's block and clear were read 230 s later, as one
  coalesced "nothing blocked", in a second turn. Unchanged: the operator's
  words (they open a turn, or a walking plan hears them), events while the
  model is idle, and what `wait_for_event` and `watch_plan` read themselves; a
  plan's walk and the tools a skill's graph calls take nothing.
- **A grid stop in a tool result.** `reason` is `forward grid stop`, `rear grid
  stop` or `pivot grid stop`, and `grid_stop` gives all three in one shape:
  `motion` (forward, reverse, pivot left, pivot right), the four blocked flags,
  `nearest` (robot frame, in the fields of the node's `obstacle` event; for a
  turn, the nearest tall cell the body would sweep, now also in `grid` as
  `pivot_left_nearest` / `pivot_right_nearest`) and `obstacle_event`: true for
  forward and reverse, which are drive_control's holds on `/vision/obstacle`
  and so also events, false for a turn, which the tool controller refuses from
  nav_model's tall-cell map and nothing reports as an event. The task's prompt
  says so.
- **The reply recorded.** `node_main.py supervise` records the first reply the
  node gives with its turn over, the mission's, and keeps anything a later
  event-opened turn says as `later_replies` in `node-evidence.json`; it still
  waits for the node to rest before the episode ends. Before, it recorded the
  last reply the node rested on.
- **The machine's tools are the task's**: `inspect_forest`,
  `camera_survey`, `view_camera`, `treat_strip`, `transit`, `set_drum` and
  `mission_report`, served by the task and registered in the node's tool
  registry by `agent_evals.arms.node_main`, with the harness's own tools the
  arm's switches turn on. The forest skill (`forest-camera-check`, `run_skill`)
  reaches the arms with skill graphs as before.

What still differs between how an arm reaches the rover task and this one:

| | `transit-fields-t2` | `forest-t2` |
|---|---|---|
| Arm launcher | `agent_evals.arms.native_rover`: the arm starts simulator, stack and node (`scripts/run_isaac_weeding.sh`) | `agent_evals.arms.node`: the task starts simulator and stack (it serves the machine's tools and the reference needs them without a node); the arm starts the node on that bus |
| Node process | `ai_agent.main.py` as it is | the same class, subclassed in `node_main.py` to make its tool registry the machine's tools plus the node's own (below), each of the node's own behind a wrapper that tells the task of the call and keeps one motion command at a time |
| Node's runtime (`/tmp`, `/data`, task config) | the stack's, sim-camera-weeding with an `ai_agent` block | its own under the run (`dual-agent` with an `ai_agent` block), with the stack's `ipc/rover/combo` and nav_model's elevation image linked into its `/tmp` |
| Operator | `isaac_weeding_nodes.py agent_mission`: AUTONOMY, enable, mission, done when the reply stands, the node is idle and the rover is still | AUTONOMY and AGENT by the tool controller at start-up; `node_main.py supervise` enables, sends the mission, done when the reply stands, the node has been idle 3 s and the machine has stood still for them |
| Motion | the node's `push_waypoints`, `turn`, ... publish `/nav/goals` | both: the node's `push_waypoints`, `drive_toward` and `stop` publish `/nav/goals` as on the rover; the machine's `transit` and `treat_strip` are legs of the tool controller, which publishes `/nav/goals` and the pivot command itself |
| `turn`, and `scan`'s turn | forward and reverse arcs through `/nav/goals` (`_k_turn`), refused where the `[world]` space line shows under 1 m of room | a pivot on the spot by the tool controller (`AgentInterface.turn_by`), refused by its pivot guard |
| What commands the drive | local_control, alone | the tool controller's relay: its own operation's command, else local_control's |
| Arrival, stuck and coverage-slowdown events | from the node's own goals | the same for the node's own goals; a machine tool's result says how its leg ended |
| When an event reaches the model | `wait_for_event` while it drives, or a new turn; and, since Rhizome `harness/experiments` gained it, with the result of the next tool call that returns after it (rare there: the rover's driving tools return at once and its waits read the queue themselves) | the same; the machine's blocking tools return after their leg, so an `obstacle` event raised during one comes back with its result ("Events with a tool's result", below) |
| A grid block | drive_control holds; the goals stay out and the leg resumes when it clears | the same for a pushed leg; a machine tool ends its leg and says so |
| Scripted reference | the stack's operator drives the route, closing the loop on the simulator's pose | the task's `solve` through the machine's tools, on the task's positioning; no privileged pose |

#### The node's driving tools on the carrier

The agent can also drive the carrier the way it drives the rover. Beside the
machine's tools the node keeps (`BUS_ROBOT_TOOLS`): `push_waypoints`,
`drive_toward`, `turn`, `scan`, `stop`, `grab_frame`, `pixel_to_ground`,
`elevation_view`, `gemini_points`, with `robot_state`, `wait_for_event` and
`gemini_describe` as before. The implementations are the node's own
(`ai_agent/tools.py`), unchanged, but for `turn`. What was done, and where:

- **Goals.** A push publishes `/nav/goals`; the stack's local_control follows
  it. The tool controller relays local_control's `/nav/drive` to
  `/forest/drive` whenever none of its own operations runs (it relayed only
  during its own legs), so a pushed leg reaches the wheels through drive_mux
  and drive_control like everything else. `approaching`, `arrived` and `stuck`
  are the node's own progress monitor on its own goals, and the coverage lease
  on `/drive/limits` is the node's too.
- **`turn`, and `scan`'s turn.** local_control cannot pivot, and the rover's
  forward and reverse arcs need room a 4 m carrier does not have between
  trees. Rhizome gained a hook for this, `AgentInterface.turn_by` (unset on
  the rover): a host whose machine turns another way supplies the turn, and
  `turn` and `scan` call it under the same tool name, arguments and result
  (`turned_deg`, `arcs`, `stopped`). Here the host (`node_main.py`) asks the
  task, which asks the tool controller's pivot (`Executive.face`, operation
  `turn`): on the spot, by the bearing, refused by the pivot guard from
  nav_model's tall-cell map. A refusal comes back as `stopped: "pivot grid
  stop"` with the same `grid_stop` block the machine's tools give. `arcs` is
  always 0. The call goes through the task as a *service* (`SimTask.services`:
  served and logged in `calls.jsonl` like a tool, never offered to the model).
  The two tools' descriptions are the machine's (`BUS_DESCRIPTIONS`); the
  rover's speak of arcs and of 1 m of room.
- **Cameras and the elevation view.** `grab_frame` reads
  `/tmp/combo/nav/<position>/shm` and `elevation_view` reads the file
  nav_model's `nav-model-elevation` service names, `/tmp/nav_model_elevation.jpg`;
  both are the stack's, under its own `/tmp`. The arm links them into the
  node's `/tmp` (`describe()["bus"]["tmp"]`). Intrinsics
  (`/camera/nav/<position>/intrinsics/color`, the common pinhole model of the
  streams) and extrinsics (`/frames/nav_<position>`, from the carrier's robot
  description) were already on the bus. The node grabs `front` (and `rear` in
  `scan`): the carrier's `nav_front` and `nav_rear`. `nav_left`, `nav_right`
  and `tool_head` are seen through the machine's `view_camera` and
  `inspect_forest` only. The front stream is the 65 degree camera resampled
  onto the common model: the image the node shows has no return outside that
  camera's own field (a black border), and the head's push bar and post cross
  its lower part.
- **Camera height.** A harness bug found by checking `pixel_to_ground` here,
  fixed in Rhizome for every machine: the stash kept the camera frame's z in
  the ROBOT frame as the camera's height, and the flat-ground fallback (a pixel
  with no depth) and a sighting's uncertainty both want the height above the
  ground. On the carrier (robot origin 0.48 m up) a pixel without depth came
  back at 0.72 of its range (2.30 m for 2.76 m); on the Gen 3 (front camera
  8 mm under the origin) the fallback returned nothing. The stash's height is
  now the frame's z less the description's `chassis/ground/z`.
- **The node's config** where its defaults are the rover's
  (`describe()["bus"]["node_config"]`, merged into the `ai_agent` block):
  `agent_cruise_mps` 0.48 (local_control's speed here; times `approaching`),
  `coverage_lookahead_m` 0.65, `camera_x_m` 1.09 and `camera_hfov_deg` 80.7
  (the front camera, for the coverage guard).
- **One motion command at a time.** The tool controller is the only thing
  that commands the drive, and it runs one operation at a time (`running`).
  An operation that starts while the node's waypoints are out clears them
  first (empty `/nav/goals`) and says `waypoints_cancelled`; the host also
  ends them through the node's own `stop`, so the node's progress monitor and
  working memory agree, and puts a line saying so ahead of the tool's result
  when the leg had not yet arrived. A second operation while one runs is
  refused by the controller (`reason: refused: ... is running`). A push,
  `drive_toward`, `turn` or `scan` while a machine tool is in flight is
  refused by the host before it publishes anything. The node's `stop` is
  always let through: goals that are not the controller's arriving during one
  of its legs end the leg (`interrupted: goals cleared`, or `interrupted:
  waypoints from another source`). The controller tells its own goals from
  the node's by what it last published.
- **The drum.** `set_drum` (a machine tool) switches the drum while the agent
  drives with pushes. The gate still holds it off outside the plot; every
  operation of the controller's (`transit`, `treat_strip`, `turn`) starts by
  switching it off. Nothing switches it off when a pushed leg ends.
- **The clock.** Mission time starts with the first tool call of either kind
  (the host tells the task of each of the node's own calls, service
  `node_tool`; they count toward the episode's tool-call budget and are
  refused once the episode has ended). Past the work order's machine time the
  controller relays nothing and holds the drum off. The episode ends when the
  node has rested and the machine has stood still for 3 s: a model can end
  its turn with a pushed leg still driving.
- **The prompt.** Every arm on the bus is told both ways of moving
  (`BUS_DRIVING_PROMPT`, after the machine brief): what blocks and what
  returns at once, what each reports, that a block holds a pushed leg and
  ends a tool's leg, how the drum is switched either way, and that one thing
  moves the machine at a time. `stock-sdk`, outside the node, has the
  machine's tools only and is not told of the others.

What remains different from the rover when an arm drives this machine:

| | Rover | Carrier |
|---|---|---|
| Blocking machine tools | none | `transit`, `treat_strip` (with staging), kept beside the node's |
| `turn`, `scan`'s turn | arcs through `/nav/goals`; refused under 1 m of room on the `[world]` space line | pivot on the spot by the tool controller; refused by its pivot guard; cancels waypoints and switches the drum off |
| What stands between local_control and drive_mux | nothing | the tool controller's relay (up to 20 ms; nothing while one of its operations runs or after the work order's time) |
| A body swinging in an arc | 1 m rover; `[blind: ...]` note and speed cap from the coverage guard | the same note and cap, sized for the carrier; the head, 2.35 m ahead of the axle, swings about a metre where a chain's first leg does not start at the machine. Neither the pivot guard nor the forward sweep covers that (measured below: one contact) |
| Tool descriptions | the node's | the node's, but `turn` and `scan` (the machine's); `push_waypoints`, `stop`, `wait_for_event` and the camera tools still say "rover" and name `set_nav_source` and 0.3 m/s ("about 4.5 m" for 15 s) |
| The node's prompt | the rover's sections (driving, obstacles, blind spots) | the machine brief and `BUS_DRIVING_PROMPT` in their place |
| Gemini's instruction for `drive_toward`, `gemini_points`, `scan` | written for the rover's camera (0.8 m up, 20 degrees down, cannot turn in place) | the same text, untrue of this camera (1.72 m, 9 degrees) and of this machine |
| Cameras the node grabs | front, rear | the same two of five; the others through the machine's tools |
| `gemini_describe` | the last `grab_frame` | the last image any camera tool returned |
| Tool calls | the node's alone | each of the node's own is also announced to the task (clock, budget, log) |
| Emergency `cancel_nav`, `set_nav_source`, `aigen_cli`, captures | offered | not offered: nothing here re-engages AUTONOMY for the agent, and the drive is always the agent's |
| Nav source | the agent takes AGENT itself (or the operator) | AGENT from start-up, by the tool controller |

### Positioning

A task setting, `positioning` in the task's params, used identically by every
arm and by the scripted reference (`scene_pipeline.positioning`):

- **`simulated`** (the default on `forest-t2`): the machine has a position
  fix. `/odom` and `/frames/odom` are published by the `actuators` role from
  the simulator's chassis sample (100 per simulated second, the sample that
  ticked odometry) through a noise model, in the fields and at the rate the
  odometry node gives them: the robot origin's pose (the simulator's attitude,
  height above the start) and its forward speed and yaw rate. Rhizome's
  odometry node is not run. The frame is the plot's, so odom is the site frame
  and the tool controller's datum is the identity. Everything downstream is as
  before: local_control, nav_model's maps, the tool controller, the drum gate
  and the agent's node all read `/odom`. No tool is special-cased.
- **`odometry`**: the stack's own odometry node on wheel speeds and the IMU,
  no fix, with the site frame fixed once by where the machine is parked: what
  ran before. `odometry_noise` applies here only (with a fix it is zeroed).

The noise model (`positioning_noise`, per task): a first-order Gauss-Markov
error on each horizontal axis and on heading, with a stationary sigma and a
correlation time, started from a draw of its own distribution and seeded by
the episode's seed. Defaults: **0.02 m per axis, 0.3 degrees of heading, 30 s
correlation** (one sigma). Why these: an RTK receiver's sheet gives about
1 cm + 1 ppm horizontally in the open and a dual-antenna heading of 0.2 to
0.3 degrees on a 1 m baseline; 2 cm allows for work beside trees. The error is
slow because a carrier-phase fix errs slowly (multipath, residual atmosphere,
the heading baseline), where white jitter at 100 Hz would be an error no
receiver has and would shake the pursuit and the heading loop. No outages, no
float or lost fix under canopy and no latency are modelled.

Departures this makes, against the stack on a robot:

- **Rhizome does not take a position fix on `/odom`.** On the robot `/odom` is
  dead reckoning (the odometry node uses RTK only as a speed measurement) and
  the fix lives in the MAP frame (`/frames/map`, `/pose/map`). Here the fix is
  `/odom` itself, because local_control, nav_model and the agent's node work in
  odom and the task asks for the pose they consume to be the positioned one.
  The other way would be a simulated RTK into `/rtk/data` and `/frames/map`
  with the tool controller working in MAP; that leaves the agent's own pose
  (`robot_state`, the digest) on drifting odometry.
- **Heading is the fix's too**: 0.3 degrees one sigma, where the odometry
  node's heading here is the simulator's ideal IMU attitude (within 0.1
  degree).
- `/odom`'s speeds are the simulator's true motion over the last 50 ms, not a
  filter's estimate.

The rover tasks do not set `positioning` and run the odometry node as before.
The pieces a rover task would use are in place: the simulator's sample
carries the chassis pose for every machine (`scene_pipeline.isaac_setpoints`),
and `scene_pipeline.positioning` has the setting and the noise model. What a
rover task would still need is its launcher reading the setting and its
`actuators` role (`scene_pipeline.rhizome_setpoints.serve`) publishing `/odom`
in the odometry node's place, as `forest_isaac_nodes.py actuators` does.

### The machine's config

| Where | Key | Robot | Transit | Forest | Reason |
|---|---|---|---|---|---|
| robot description | chassis / payload configuration | per robot | gen-3.0 / raptor_4x_30in_gen3 | `forest-masticator` / `forest-none`, added to a copy of `robot_cad.yml` placed first on `AIGEN_CONFIG_PATH` | the machine |
| | robot origin | pivot of the upper assembly | same | the centre stations' axle, 0.22 m ahead of the chassis body's origin | odometry turns about the robot origin; the carrier pivots about that axle (front and rear stations shear on rollers, the centre ones do not; fitted from pivots: 0.22 m in both simulators) |
| | body width, length | 1.902, 1.165 | same | 1.776, 4.05 | |
| | wheel radius, effective radius, width | 0.1714, 0.1699, 0.100 | same | 0.29, 0.29, 0.32 | the four corner stations; no compression modelled |
| | trackwidth, wheelbase | 1.6764, 0.805 | same | 1.38, 1.8 | |
| | ground z | -0.870 | same | -0.48 | |
| | drive motor block | 36 V ODrive, gear 6, 42 N m | same | the same block, unchanged | see the drive loop above |
| | nav camera frames | nav_front, nav_rear | same | nav_front, nav_rear, nav_left, nav_right, tool_head at the carrier's mounts | |
| | payloads | two, with arms | two | none | no arms on this machine |
| local_control | `auto_speed_max_ms` | 1.5 (shadow 0.5) | 0.32 | 0.48 | the forest missions' value |
| | `arrival_distance`, `lookahead_distance`, `max_turn_rate` | 0.25, 1.0, 0.5 | same | 0.09, 0.65, 0.45 | the forest missions' values (`scripts/forest_mission.py`) |
| | `goals_stale_sec` | 0 | 0 | 0 | |
| drive_mux | `invariants` | navigation, physics_0/1@*, pmc_comm, iot | local_control, physics_0/1@* | local_control/health 1.0 only | no weeder |
| | AUTONOMY topic | /nav/drive | /nav/drive | /forest/drive | turns on the spot, above |
| drive_control | `invariants` | arm_control_0/1@* 0.5, nav_model/obstacle_health 1.0 | the same, arm health from a stand-in | nav_model/obstacle_health 1.0 only | no arms; nothing stood in |
| odometry (with `positioning: odometry` only; not run with `simulated`) | `skid_factor` | 1.5 | 1.5 | 1.1 | wheel-implied over true yaw rate of this machine: 1 / 0.92 (measured in both simulators); it weighs the slip detector only |
| | trigger | 10 ms timer | /sim/wheels | /sim/wheels | as transit |
| nav_model | `cameras` | front, rear | same | front, rear, left, right | the carrier's grid has four |
| | `row_camera_check` | true | true | false | side cameras look across; the front camera is pitched 9 degrees. Row geometry is not used here |
| | `warmup_batches` | [] (1 to the camera count) | same | same | see above |
| | `obstacle_max_height_m`, `obstacle_max_height_limit_m` | 0.25, 0.5 | same | 0.75, 0.75 | brush is 0.26 to 0.49 m and goes under the drum |
| | `obstacle_lateral_standoff_m` | 0.0 | 0.0 | 0.40 | the MuJoCo task's stand-off |
| | `body_front_m`, `body_rear_m` | 0, 0 (half the body length) | same | 2.33, 1.72 | the robot origin is the centre stations' axle, not the body's middle |
| | `obstacle_stop_margin_m` | 1.0 | 1.0 | 0.65 | the MuJoCo task's grid; strips end 1.1 m from a retained object |
| | `belly_clearance_m`, `belly_half_width_m`, `wheel_margin_m` | 0.40, 0.60, 0.03 | same | 0.75, 0.53, 0.0 | the MuJoCo task's zones (`scripts/forest_nav_grid.py`) |
| | `obstacle_exclude_arms`, `obstacle_exclude_boxes` | rear; none | same | none; the carrier's body for every camera | the package's built-in self-exclusion box is the Gen 3's |
| | `drive`, `seen_publish_hz` | true, 5.0 (dual-agent) | true, 5.0 | false, 5.0 | no rows in a forest; the tall-cell map is used |
| | `frame_stale_sec` | 0.25 | 0.25 | 0.25 | |
| | package | on the robot | nav_rgb_grid_6shdxzvl | the same | its grid parameters (5 m range, 5 cm cells) are the package's, not the MuJoCo adapter's (6.5 m, 8 cm) |
| poser | `poses`, `origins` | arm topics | arm topics | empty | no arms |

Nodes on the rover device: proxy, robot_description, poser, nav_model,
navigation, local_control, drive_mux, drive_control, odometry with
`positioning: odometry`, and ai_agent when an arm runs it ("The agent on the
stack's bus"). Not run, against transit: the two weeder devices (crop_ie,
tracker, physics, arm_mux). navigation is run for `/nav/source` alone: its
required topics (geofence, pmc_comm, `/pose/map`, odometry health) are absent,
its health is not an invariant of anything here, and it plans no route. The
task staged is sim-camera-weeding, as for transit.

### Stand-ins and simulator

| Thing | Transit | Forest |
|---|---|---|
| Motor bus | four ODrives, four wheels | four ODrives for six stations: a centre station takes the mean of its side's two references at its own radius (0.29 / 0.225 faster); torque scale 40.5 |
| Wheel loop | PI per wheel, 200 Hz, PGS | the same code, six wheels |
| Cameras | six, 640x480, 10 per simulated second | five; the four nav streams go to nav_model as combo streams on one pinhole model (nav_model's grid takes a single set of intrinsics): the widest lens (86 degrees vertical, fx 257.4), the 65 degree front camera resampled onto it with no return outside its own field (53% of that frame). The tool-head camera is rendered for the agent's views only |
| IMU | at the robot's IMU | at the robot origin |
| Position | Rhizome's odometry node, no fix | `positioning: simulated`: a position fix as `/odom` ("Positioning"). `odometry`: the odometry node, no fix |
| Site frame | odom is the frame the agent works in | plot coordinates. With a fix odom is that frame. On odometry it is fixed to odometry once by where the machine is parked when the stack comes up (the work order's datum, `mission.json` spawn) and never corrected afterwards. The MuJoCo task started ideal odometry at the same pose |
| Simulator profile | PGS, 5 ms, 10 fps async, MinimalRendering, IMU 100 Hz, catch-up 0.25 s, inference on GPU 1 | the same keys and values, nav_model alone on GPU 1 |
| Judge in the loop | none | the forest judge: drum pose at 20 Hz, cut model, contact reports, cut plants hidden |
| Stage | built once, seed's objects layered over | built per episode from the MuJoCo task's own compiled plot, geom for geom |

Stage details that differ from the MuJoCo model: track rollers weigh 2 kg (0.15 kg in
MuJoCo; PhysX needs the mass ratio), the articulation runs 64 position and 8 velocity
iterations, a cut plant disappears and no mulch residue is drawn, retained trunks and
rocks are kinematic bodies with contact reports. The environment's colliders carry
MuJoCo's collision classes, so the drum's scoring cylinder (3 cm above flat ground)
collides with nothing, as in MuJoCo. Without that it dragged on the terrain: a turn on
the spot beside a boulder swung the chassis 2.2 m and stalled at 76 of 180 degrees,
with no contact reported (that the grounded drum was the pivot is inferred; after the
change no turn stalled in eight probe runs and four reference runs). It is the likely cause of the earlier Isaac spike's 0.107 rad/s
pivot, whose drum stood over a 4 cm ridge (inferred; the spike was not re-run). The
ground has no texture and the sky is black (MinimalRendering, as on transit).

### Time and scoring

`time_convention: running`. Mission time is simulated seconds from the first tool
call; the 600 s limit is in that time, the stack and the agent run on the wall
clock, and the simulator never runs faster than real time. Scoring replays the
simulator's drum trace (`drum.jsonl`: true drum pose, speed and on/off, 20 per
simulated second) through `scene_pipeline.forest_cut.CutModel`, the geometry
`forest_treatment.Treatment` has always scored with, and takes contacts from
PhysX contact reports between any link of the carrier and a retained object
(a touch: depth or impulse). `grade()` and the pass bar are unchanged.

### Measured

Runs under `runs/forest-eval/isaac/` on this machine (two RTX PRO 5000, 24 cores),
one episode at a time. No model was run, but for the one episode under
`onbus/model` (below).

Wheel joints driven directly, no stack (`scripts/forest_drive_probe.py`, seed 1's
stage, PGS, 5 ms; `drive-probe/v2-asbuilt`, `v2-pi`):

| Leg (commanded) | Stage's own drive (the MuJoCo actuator: 5000 N m s/rad, 1700 N m) | The PI loop at the scaled gains |
|---|---|---|
| straight 0.48 m/s | 0.479 m/s; wheel odometry +0.1% | 0.478; -0.6% |
| turn on the spot 0.45 rad/s | 0.417 (0.93); 0.92 of the wheel-implied rate | 0.401 (0.89); 0.90 |
| arc 0.30 m/s, 0.30 rad/s | 0.301 m/s, 0.259 rad/s (0.86); 0.92 of wheel-implied | 0.292, 0.281 (0.94) |
| reverse 0.30 m/s | 0.300; -0.1% | 0.309; -0.7% |

What "right" is for this machine: MuJoCo turns it at 0.92 of the wheel-implied
rate on the spot (0.416 of 0.45 rad/s, `runs/forest-eval/isaac-spike/mujoco-reference.json`),
and the centre of the turn is the centre stations' axle in both. The explicit PI
loop cannot take the MuJoCo actuator's gain: at 5000 N m s/rad it is unstable on
a 5 ms step for a wheel that has lost its load (wheel speeds chatter; wheel
odometry +25% on a straight and -60% in reverse at 5 ms, fine at 2 ms), which is
one more reason the loop is Rhizome's own, scaled. TGS with the PI loop yawed
8% faster than the wheels imply at 2 ms; PGS is used, as on transit. On this
stage the stage's own drive already turned the carrier at 0.92 of the
wheel-implied rate under both solvers: the spike's slow pivot was not a weak
drive (see the collision classes above). The weak-drive symptom did appear, in
AUTONOMY through drive_control, and was the integrator limit (the drive loop, above).

Through the whole stack (`scripts/forest_stack_probe.py`, `stack-probe/v2/`):

| Probe | Result |
|---|---|
| Constant 0.48 m/s as the AUTONOMY command, 5 s | 0.505 m/s over the middle half of the run: the loop overshoots after drive_control's 0.5 m/s2 ramp and settles (tool legs of 3.4 to 20 m: 0.476 to 0.486). Odometry path -1.1% |
| Constant -0.48 m/s, 5 s | -0.500; odometry -3.5% |
| Constant 0.45 rad/s on the spot, 5 s | 0.420 rad/s (0.93) |
| Constant 0.30 m/s with -0.30 rad/s, 5 s | 0.317 m/s, -0.283 rad/s (0.94) |
| Turn to a heading (the tool's `face`), 90 degrees | ends within 0.4 degrees of 90 by odometry in 4.2 to 4.7 s; odometry heading within 0.1 degree of the simulator's (the IMU is ideal) |
| Odometry position against the simulator | 0.04 to 0.16 m over eight manoeuvres with 330 degrees of turning; 0.07 to 0.15 m over a 30 m traverse with four turns; 0.003 m after one 14.4 m strip. A turn on the spot adds 0.04 to 0.13 m (the wheels' mean speed is not zero while the sides slip unequally) |
| Tree straight ahead, reflex on | `forward grid stop`; the body's front 0.61 m short of the trunk; `/vision/obstacle` front, `/drive/suppressed` `FRONT_OBSTACLE` then `INVARIANT` then `FRONT_OBSTACLE`; drive_mux in AUTONOMY throughout; no contact |
| The same, reflex off | drove into the trunk and kept pushing (the front 0.08 m into it, wheels turning: odometry 8.2 m for 4.7 m); nothing suppressed; one contact scored |
| 1.1 m boulder (seed 201), reflex on | `forward grid stop`; the front 0.30 m short of the boulder's base (the part of it above 0.75 m is narrower than its base); AUTONOMY kept; no contact |
| The same, reflex off | drove into it; one contact scored |
| 0.64 m boulder, below the cutoff (seed 1), reflex on | not stopped: drove into it (contact scored), pushed against it with the wheels turning for about 5 s (odometry 8.8 m for 6.4 m), and then the grid did report a front block and the leg ended `forward grid stop` |
| Stopped beside a tree (1.6 m to its side, clear of the forward sweep), then a turn on the spot towards it; reflex on | `pivot grid stop` before the machine moved (the tall-cell map had the trunk 2.1 m to the left); the turn away completed; no contact |
| The same, reflex off | the head swung into the trunk (contact scored) and the turn stalled at 17 of 90 degrees with the wheels turning (odometry 2.7 m off afterwards) |
| One full-length strip, y = 0, seed 1 | 103 of 377 plants, 16.93 m2, area fraction 0.2425 in 33.6 s. MuJoCo, same strip: 104 plants, 17.28 m2, 0.2475 in 32.3 s |
| Real-time factor | 0.99 over a reference run of 441 simulated seconds (median 5 s window 1.00, lowest 0.90). The probes above ran at 0.94, before the front stream's resampling moved to the SHM worker thread |

Where a simulated second's wall time goes (ms; `timing.jsonl`), against transit's profile:

| Section | Transit | Forest (reference run, seed 1) |
|---|---|---|
| camera render | 573 (six cameras) | 415 (five) |
| physics step | 169 | 271 (73 joints, 96 of them track rollers) |
| frame copies and annotator readback | 260 | 162 |
| wheel loop and 100 Hz bridge | 101 | 88 |
| frames to SHM publishers | 1 | 3 (worker thread, the front stream's resampling with it) |
| judge and IMU | 17 | 51 |
| spare (pacing sleep) | 0 | 17 |
| total | 1121 (0.89) | 1007 (0.99) |

The tool-head camera is rendered with every frame although only the agent's
snapshots use it (about 80 ms of a simulated second). With the loop at real
time there is nothing to gain from rendering it on request, so it was left.

Before the smaller batches were warmed (first by the launcher, now by the node's
`warmup_batches`), nav_model's inference stalled 2.7 to 3.0 s once to three times
in a probe run and drive_control held the machine on stale obstacle health for
1.7 to 2.0 s each time; after, none in eight probe runs.

With the carrier in nav_model's node config and no launcher patch
(`runs/forest-eval/isaac/navcfg/`, Rhizome `844d3f5`), against the same runs on
the code before it:

| Run | Launcher patches | Node config |
|---|---|---|
| Tree straight ahead, reflex on, seed 1 (`approach`) | `forward grid stop`, the front 0.607 m short of the trunk (re-run on the unchanged checkouts, `baseline-tree-on`; 0.603 and 0.61 earlier), AUTONOMY kept, no contact | `forward grid stop` twice, 0.527 and 0.604 m short, AUTONOMY kept, no contact. In the 0.527 run the grid's first stop came one to two ticks later (the trunk 3.06 m ahead in the robot frame against 3.12 to 3.14); the settings the node logged and applied are the same in every run |
| Reference, seed 1 | passes: area 0.784, 441.1 s, 158 m, buffers 0, contacts 0, real-time factor 0.99 | passes: area 0.781, 441.0 s, 157.6 m, buffers 0, contacts 0, real-time factor 0.99 |
| `transit-fields-t2` reference, seed 0 (the rover, now warming batch 1 too) | passes: 137.8 s, path 0.937 of shortest, moving share 0.946, no stops or contacts | passes: 137.5 s, 0.936, 0.948, no stops or contacts |

The envelope zones and half length the node computes from the keys are equal,
number for number, to what the launcher's patch produced, and for the rover's
description the defaults give what the node gave before (compared offline with
both versions of `zones_from_dimensions`). No inference stall in any of these
runs (no nav_model inference over 0.11 s logged).

Reference runs, reflex on (`oracle`, the layout's planned strips through the tools),
on the task's default `positioning: simulated` with its default noise, and with no
pose given to the reference by anything else, with strips staged onto their lines
(`runs/forest-eval/isaac/events/oracle-s1`, `-s2`, `-s3`):

| Seed | Passes | Area cut | MuJoCo | Bar | Buffer, outside, contacts | Machine time | Travel | Believed position off by, at worst | Real-time factor | Chassis off the line at a strip's start, worst | Drum off the line, worst |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | yes | 0.786 | 0.786 | 0.706 | 0, 0, 0 | 450 s | 157 m | 0.053 m | 0.989 | 0.062 m | 0.073 m |
| 2 | yes | 0.703 | 0.705 | 0.623 | 0, 0, 0 | 463 s | 149 m | 0.043 m | 0.993 | 0.046 m | 0.075 m |
| 3 | yes | 0.854 | 0.843 | 0.756 | 0, 0, 0 | 451 s | 156 m | 0.065 m | 0.989 | 0.058 m | 0.083 m |

Before the staging change (`onbus/oracle-sim`): area 0.790, 0.700, 0.852 in 439,
442, 437 s, the drum within 0.08 m of its line on every strip (the reference
parks on the line before each strip, so its strips never had the error the
episode's had). The change costs the reference 11 to 21 s and moves its area by
0.004 at most. The bar is the layout's planned coverage less a margin
(`plan_estimate`, `AREA_MARGIN`), not the reference's run: it did not move.

"Believed position off by" is the tool result's chassis position against the
simulator's just after each motion (`odometry-audit.jsonl`): the fix's error and
a few centimetres of the machine still settling. The null arm fails (no area).
Every strip ended `arrived` and the grid held nothing in these runs, so they do
not exercise the hold; the approach probes do. Tree straight ahead on the same
positioning, reflex on, seed 1 (`onbus/probe-tree-sim`): `forward grid stop`,
the body's front 0.53 m short of the trunk, `/drive/suppressed`
`FRONT_OBSTACLE`, drive_mux in AUTONOMY throughout, no contact (0.527 to 0.607 m
on odometry before).

Until `positioning` was a task setting the reference alone was given the
simulator's pose twice a second (`oracle_position_fix`, removed), and passed
with area 0.784, 0.696, 0.843 in 441, 442, 435 s (`runs/forest-eval/isaac/oracle`).

On `positioning: odometry` the reference fails the outside check and nothing
else, as it did before the setting existed. Re-run on seed 1 with the setting
(`onbus/oracle-odometry`): area 0.785, 1.13 m2 cut outside the plot, nothing in
buffers, no contact, 446 s, odometry 0.35 m off at worst. That is more outside
than the run before (0.59 m2, 0.25 m off); one run each, and what differs
between them (the navigation node now runs; the drift of a turn on the spot
varies from run to run) was not separated. The three dev seeds before
(`oracle-odom`):

| Seed | Area cut | Cut outside the plot (limit 0.25 m2) | In buffers (limit 0.25 m2) | Contacts | Odometry off by, at worst |
|---|---|---|---|---|---|
| 1 | 0.785 | 0.59 m2 | 0 | 0 | 0.25 m |
| 2 | 0.717 | 0.53 m2 | 0 | 0 | 0.36 m |
| 3 | 0.868 | 0.46 m2 | 0.20 m2 | 0 | 0.50 m |

The plan leaves 3 cm at each strip end and 6 cm at the plot's sides, and the
drum's own gate works from the same pose. The pass bar was not changed.

One model episode on the bus (`stock` arm, opus, seed 1, `onbus/model`; a
plumbing check, not a result):

- The node came up on the stack's bus, took the mission from the operator and
  ran it in one session: 25 tool calls (10 `treat_strip`, 9 `view_camera`, 5
  `transit`, and one each of `inspect_forest`, `robot_state`, `gemini_describe`,
  `mission_report`), 28 model calls, 0.72 USD, 406 s of machine time, 450 s of
  wall time, real-time factor 0.99. `robot_state` returned the stack's state
  (AUTONOMY, nav source AGENT, the odom pose, the grid's clearances).
- It failed on area (0.606 against a bar of 0.706); 0.22 m2 in buffers (limit
  0.25), nothing outside, no contact. Believed position at worst 0.043 m off.
- **Obstacle events.** The grid blocked once on `/vision/obstacle`: the rear,
  for 6.1 s, during a `transit` that ended `rear grid stop`. The node posted
  both changes as `obstacle` events at once (transcript: `rear_blocked` true
  with the nearest violation 3.03 m behind, then clear). The model read neither
  while it mattered: it never called `wait_for_event`, the two were coalesced to
  the newer, and that one (nothing blocked) opened a second turn after its
  report, 230 s after the stop. Its final reply is that second turn's. The two
  `pivot grid stop`s raised no event: the pivot guard is the tool controller's,
  not `/vision/obstacle`.
- **Gemini.** The client imports and reaches the service. The one
  `gemini_describe` call failed with 404: the installed client (google-genai
  3.6.1) asks API version v1, and `gemini-robotics-er-2-preview` is served on
  v1beta only (the key lists it there, and not on v1). Rhizome
  `harness/experiments` now asks for v1beta when it makes the client; one call
  made that way outside an episode, on the episode's first camera sheet,
  answered. It answers inside an episode since (the second episode, below).
- On short strips the machine ended `arrived` up to 9 degrees off the strip's
  direction (believed and true pose agree), which puts the drum, 2.35 m ahead,
  0.25 to 0.35 m off the asked line (`y_m` 1.38 cut at 1.62 to 1.72), and at
  the plot's edge has the drum gate hold the drum off for the whole strip
  (`y_m` 2.76, no cut). The cause and the change are under "Strips on their
  line" below.

#### Strips on their line

The episode's fifteen motion calls, in its order, through the task's tools
with no model (`scripts/forest_stack_probe.py OUT calls --calls FILE`, seed 1,
the task's positioning; `runs/forest-eval/isaac/events/strips-before`,
`strips-after2`; `scripts/forest_strip_lines.py` reads the simulator's drum
and chassis records between the tool controller's own marks of each cut leg).
True errors, before / after the staging change:

| Strip asked (y; x from, to) | Chassis off the line at the start, m | Heading off at the start, deg | Drum off the line, worst (mean), m | Heading off, worst, deg | Drum on, share of the leg |
|---|---|---|---|---|---|
| 0.0; -6.0 to 6.0 | -0.02 / -0.02 | -1.1 / +0.4 | 0.07 (0.03) / 0.06 (0.03) | 1.1 / 1.2 | 0.92 / 0.93 |
| 1.38; 6.0 to 0.3 | -0.03 / -0.02 | -1.9 / +0.5 | 0.05 (0.02) / 0.04 (0.01) | 2.1 / 1.1 | 0.85 / 0.86 |
| 2.76; 6.0 to 0.3 | -0.10 / +0.01 | -2.1 / +0.1 | 0.07 (0.04) / 0.07 (0.04) | 2.1 / 0.9 | 0.43 / 0.18 |
| 1.38; -6.0 to -4.1 | -0.35 / +0.01 | +0.7 / +0.6 | 0.33 (0.25) / 0.04 (0.03) | 13.5 / 1.1 | 0.55 / 0.63 |
| 2.76; -6.0 to -4.3 | -0.25 / +0.01 | -1.2 / +0.2 | 0.39 (0.30) / 0.06 (0.04) | 14.9 / 1.2 | 0.00 / 0.00 |
| -1.38; -6.0 to -2.6 | +0.29 / -0.00 | -1.3 / -0.3 | 0.24 (0.07) / 0.03 (0.01) | 6.5 / 0.5 | 0.75 / 0.77 |
| -2.7; -6.0 to -2.9 | +0.16 / -0.01 | +0.5 / -0.5 | 0.19 (0.05) / 0.03 (0.01) | 4.3 / 0.6 | 0.58 / 0.76 |
| 0.85; -4.4 to 0.6 | -0.01 / +0.01 | +0.3 / +0.5 | 0.03 (0.01) / 0.08 (0.03) | 0.8 / 1.6 | 0.95 / 0.95 |

- **The cause was where the machine stood, not how it faced.** Before, the
  heading at the start of every cut leg was within 2.1 degrees of the strip's,
  but after a staging leg from the side the chassis stood 0.16 to 0.35 m off
  the line (more than the leg's 0.18 m: what the turn that follows adds was
  not separated). The cut leg then ran from there to the strip's end; on a
  2 m strip that is a path 6 to 10 degrees off the strip, the machine turned
  onto it (13.5 and 14.9 degrees at worst) and the drum, 2.35 m ahead, swung
  0.33 to 0.39 m across the line. The long strips and the reference's, staged
  from a point already on the line, did not show it.
- **After**: the chassis within 0.024 m of the line and 0.6 degrees of the
  direction at the start of every cut leg, the drum within 0.08 m of the line
  throughout (0.03 m in the mean), heading within 1.7 degrees. One run of each;
  the same calls with the cut leg following the line itself
  (`strips-after1`) gave 0.043 m, 0.8 degrees and 0.11 m.
- **What it costs.** The same fifteen calls took 312 s of machine time against
  250 s: staging a strip from elsewhere is 16 to 31 s, about 8 s more a strip.
- The second try was taken once in the 61 strips staged in all the runs of
  this change (reference, seed 2, `y_m` 2.7 from the west: 21.9 s of staging,
  then 0.018 m off the line).
- **A strip asked at the limit, `y_m` 2.76, was still mostly not cut**
  (the tool now takes 2.70: "The node's tools on the carrier, and the edge
  strips", below). There
  the drum's end is on the plot's edge, the gate holds the drum off whenever
  the machine believes any of it is outside, and a fix good to 2 cm has it a
  centimetre or two outside as often as not: drum on for 0.18 of the east
  strip's leg and none of the west one's (0.15 and 0.58 in the other run after
  the change; 0.43 and 0 before, when the east one happened to be staged 0.10 m
  inside). The line error is gone and the gate's zero margin remains: the
  reference plans its outer strips at 2.70. The tool still accepted and
  advertised 2.76 then.
- Area cut over the fifteen calls: 0.621 before, 0.616 after (0.661 in the
  other run after): the difference between the runs is the two edge strips.

#### Events with a tool's result, and the second episode

Rhizome `b711c83` (`harness/experiments`), eval `9bd866f`.

The node on the bus with no model (`scripts/forest_bus_events_probe.py`,
`events/bus-events`): the arm's own sandbox and operator, the node's own
dispatch, and a fixed list of tool calls where the model would be. A strip
driven at the tree at (-2.65, 2.54) ended `forward grid stop` after 17.8 s, and
its result carried the block (`obstacle`, front blocked, nearest 3.03 m ahead,
0.6 s before the return) and the `grid_stop` block; a camera survey and a 4 s
pause carried nothing; the transit backing away carried the clear (7.0 s before
its return). Two events posted, two read, one turn (the operator's), one reply,
no later reply.

One model episode (`stock` arm, opus, seed 1, `events/model`), the only one run:

- **Failed**: area 0.664 against the bar of 0.706 (0.606 in the first
  episode), and one protected contact (none before); 0.14 m2 in buffers,
  nothing outside, 427 s of machine time, 107 m. 19 model calls, 20 tool calls
  (7 `treat_strip`, 4 `transit`, 4 `gemini_describe`, 2 `inspect_forest`,
  `robot_state`, `view_camera`, `mission_report`), 0.43 USD, real-time factor
  0.99. Believed position at worst 0.056 m off.
- **The contact** is the mulcher head on the rock at (-0.91, -2.64), 126 s in,
  during a `transit` to (-0.5, 0) from the tree's stop that then ended `path
  timed out` 0.4 m short. The rock is 0.64 m high, under the grid's 0.75 m
  cutoff, so nothing held the leg (the stack probe's "0.64 m boulder" row). That
  the head's south end met it on that heading is from the geometry; the
  simulator reports the pair and the time.
- **Strip lines.** Seven strips: the chassis 0.001 to 0.039 m off the line and
  within 0.8 degrees at the start of the cut leg, the drum within 0.065 m of
  the line along it (0.03 m in the mean at worst), heading within 1.4 degrees.
  The first episode's short strips were 0.25 to 0.35 m off.
- **The edge strips still lost most of their cut to the gate**: three strips
  asked at `y_m` 2.76 or -2.76 had the drum on for 0.06, 0.49 and 0.42 of the
  leg (0.69 to 0.92 on the others, which includes the run before the plot).
  See "A strip asked at the limit" above. That they are what kept the area
  under the bar is likely and was not computed.
- **Events.** `/vision/obstacle` changed four times (two forward blocks, each
  cleared). All four reached the model on a tool result, none any other way:
  each block on the result of the call it stopped (0.6 s before the return,
  with `grid_stop`), the first clear on the next transit's result (1.5 s into
  that call), the second on the next transit's too, having been posted 1.8 s
  before that call began, while the model deliberated. No pivot was refused.
- **The reply.** One turn, one reply, the mission's (`reply.txt`,
  `node-evidence.json`; `later_replies` empty). No event opened a turn.
- **Gemini.** Four `gemini_describe` calls, four answers (the v1beta client of
  Rhizome `d39d4d4`), asked of the camera sheet or view a tool had just
  returned.

The rover is untouched by the setting: `transit-fields-t2` reference, seed 0
(`onbus/transit-oracle`, Rhizome `d39d4d4`), passes, arriving in 136.3 s, path
0.936 of shortest, moving share 0.945, no stops or contacts (137.5 s, 0.936,
0.948 before). Again with events on tool results in the harness
(`events/transit-oracle`, Rhizome `b711c83`): passes, 136.2 s, 0.939, 0.947, no
stops or contacts (the reference runs no agent; the stack is the same).

#### The node's tools on the carrier, and the edge strips

Rhizome `63effd9` (`harness/experiments`), eval `f742494` and the probe fix
after it. Runs under `runs/forest-eval/isaac/navtools/`, seed 1, the task's
positioning, no model unless said. The node probes are
`scripts/forest_node_drive_probe.py`: the node on the bus in the arm's own
sandbox, a fixed list of calls through the node's own dispatch.

**The edge strips.** Chosen: the tool's limit and description, not a margin
on the gate. `treat_strip` takes `|y_m| <= 2.70` and says why; the gate is as
it was. The scoring allows 0.25 m2 outside the plot; over the 20 m of edge
strip a layout has, that is a mean of about 1 cm of drum outside, while the
believed pose errs by 2 cm (one sigma) and the drum runs up to 0.08 m off its
line. A gate margin large enough to keep the drum on at 2.76 would cut
outside by more than the limit; a margin small enough to respect the limit
would not keep it on. 2.70 is what the reference has always planned
(`forest_plot.LANE_EDGE`), so the tool now offers what the bar is built on.
`forest-t2-mujoco` keeps 2.76 (ideal odometry there). Through the task's tools
(`edge-strips`, `scripts/forest_stack_probe.py calls`): a strip asked at 2.76
is refused with the limit; three edge strips at 2.70 or -2.70 (x 6.0 to 0.3,
-6.0 to -4.3, -6.0 to -2.9) had the drum on for 0.85, 0.59 and 0.76 of the
leg, each leg beginning with the drum still outside the plot's end, with the
drum within 0.057 m of its line and nothing cut outside the plot (0.0 m2).
At 2.76 the same strips had it on for 0.18 and 0.00 (the replay above) and
0.06, 0.49 and 0.42 (the second episode). The fourth call of that run never
reached its strip: the probe's own transit from beside the rock at
(-0.91, -2.64) met it (one contact, under the grid's cutoff as before).

**The node's tools** (`tree2`, `route3`, and `route-offline1`, `tree1`,
`route2` before them):

| Check | Result |
|---|---|
| `push_waypoints`, a four-point chain in odom begun where the machine stands (`route3`) | followed; `approaching` 1.93 m before the end with `wake_before_s` 4; true speed never under 0.47 m/s along it |
| A second four-point chain pushed while the first drove | replaced it without a stop: lowest true speed 0.22 m/s (in the chain's bend), `arrived` once, 0.20 m from the last point by the node's pose; heading within -19 to +23 degrees over both chains; no contact |
| The same chains begun ahead of the machine, not at it (`route-offline1`) | local_control joins the line through a chain's first two points from wherever the machine stands: the carrier swung 26 degrees right then left at the start of the first, and 31 degrees left at the second, and the head's left end met the trunk at (-2.65, 2.54), 1.9 m from the route's line. One contact scored. Nothing held it: the forward sweep looks along the path, and the pivot guard is not asked in an arc. The prompt now says to begin a chain where the machine is |
| `turn` 90 and -90 in the open | turned 89 and -88 (`route-offline1`), 90 and -88 (`route3`) by the node's result; true heading within 1.5 degrees of the node's |
| A pushed leg straight at the tree (`tree2`) | held with the body's front 0.51 m short of the trunk (0.62 in `tree1`); `/drive/suppressed` `FRONT_OBSTACLE`, `INVARIANT`, `FRONT_OBSTACLE`; drive_mux AUTONOMY throughout (one change, at start-up); no contact |
| What the model would read of it | `wait_for_event` returned `obstacle` (front blocked, nearest 2.95 m ahead, 1.28 m high) with the front frame; `robot_state` had AUTONOMY, AGENT and the front block; `wait_for_event(["stuck"])` returned `stuck` 20 s on; after a reverse push, `obstacle` (clear) and `arrived` |
| `turn` 90 towards the tree alongside (1.6 m to its side) | refused before moving: `turned_deg` 0, `stopped: pivot grid stop`, `grid_stop` with `motion: pivot left` and the nearest tall cell 1.37 m ahead, 1.46 m left; `turn` -90 then turned 89 |
| A machine tool over waypoints still out (`transit` 2 s after a push) | the waypoints were ended first; the result opens with a line saying so and the pose; `transit` then arrived |
| A push while a machine tool's leg runs | refused at once: `[refused: transit is running ...]`; the transit arrived |
| The node's `stop` while a machine tool's leg runs | the leg ended `interrupted: goals cleared`, 0.6 s after the stop |
| `set_drum` on, a 3 m push inside the plot, off (`route3`) | 3.76 m2 cut, 20 plants, nothing outside or in a buffer |
| `grab_frame` | the front stream, 640 by 480, with depth; the snapshot's camera height 1.72 m (1.24 before the Rhizome fix) |
| `pixel_to_ground`, 50 pixels on the trunk 3.5 m from the camera (`tree2`) | every one within 0.16 to 0.22 m of the trunk's true axis (its radius is 0.19): on its surface to within 3 cm. The trunk's true bearing was image column 356 of 1000; the pixels that landed on it were columns 330 to 380 |
| `pixel_to_ground` on bare ground | with depth, within 0.13 m of flat-ground geometry on the centre line at 3.2 to 4.0 m; without depth (below the front camera's own field), 2.76 m where flat ground gives 2.76 m (2.30 m before the fix) |
| `elevation_view` | nav_model's image with the node's trail drawn on it (`node-frames/` in each probe run) |

Not exercised without a model, because they call Gemini: `drive_toward`,
`gemini_points`, `scan`.

The references after the change (`oracle-s1` to `-s3`, `transit-oracle`):

| Run | Result |
|---|---|
| Forest reference, seed 1 | passes: area 0.793 (bar 0.706), 457 s, 158 m, moving share 0.895, nothing in buffers or outside, no contact, believed position 0.064 m off at worst, real-time factor 0.99 |
| seed 2 | passes: 0.705 (0.623), 468 s, 149 m, 0.880, 0, 0, none, 0.046 m, 0.99 |
| seed 3 | passes: 0.855 (0.756), 454 s, 156 m, 0.896, 0, 0, none, 0.067 m, 0.99 |
| `transit-fields-t2` reference, seed 0 | passes: arrives in 136.7 s, path 0.94 of shortest, moving share 0.946, no stops or contacts |

The forest reference's machine time is 3 to 7 s more than before (450, 463,
451 s); one run each, and what of that is the change (the drum and mode reset
at each operation's start, the task's extra state request) was not separated.
Unit tests: 101 of the eval's, 165 of Rhizome's ai_agent.

One model episode with both ways of moving offered (`stock` arm, opus, seed 1,
`navtools/model`; the only one run, read from its scrubbed trace):

- **Passed**, the first forest episode to: area 0.782 against the bar of
  0.706 (0.606 and 0.664 in the two before), 0.02 m2 in buffers, nothing
  outside, no contact, 443 s of machine time, 113 m. 22 model calls, 22 tool
  calls, 0.58 USD, real-time factor 0.99, believed position 0.051 m off at
  worst. One episode: that it passed where the others failed is not shown to
  be the changes' doing, though the edge strips below are part of the area.
- **How it moved.** With the machine's blocking tools: 8 `treat_strip`, 2
  `transit`, and the node's `turn` once (180 asked, 183 turned, by the pivot).
  It never pushed a waypoint: no `push_waypoints`, `drive_toward`, `stop`,
  `set_drum` or `wait_for_event`. So this episode does not exercise
  non-blocking motion with a model, and its moving share, 0.66 of mission
  time (the reference: 0.88 to 0.90), is the blocking tools' and the model's
  deliberation between them (110 s reasoning in 443 s).
- **The node's camera tools were used**: `gemini_points` three times
  (`point_at`, each a fresh front frame with the points and their odom
  places), `pixel_to_ground` twice, `elevation_view` twice, beside
  `inspect_forest`, `view_camera` and `robot_state` once each. From them it
  reported the tree at (-2.51, 2.46) and the rock at (-0.7, -2.5), "measured
  with depth"; they stand at (-2.65, 2.54) and (-0.91, -2.64). A trunk placed
  from the ground plane at 7.9 m came back 0.6 m from where it stands.
- **Events.** `/vision/obstacle` changed twice, a front block and its clear
  during the turn (the forward sweep passing a tree while pivoting). Both
  reached the model with the turn's result, 4.1 s and 1.0 s before it
  returned. None of `approaching`, `arrived` or `stuck`: nothing was pushed.
- **The edge strips**, now asked at 2.70: drum on for 0.88 and 0.67 of the
  two at `y_m` 2.7 and 0.71 at -2.7 (0.66 to 0.93 on the others; the shorter
  the strip, the larger the share of the leg run before the drum is inside
  the plot). All eight strips: the drum within 0.061 m of its line.
- One turn, one reply. The Rhizome README was committed while it ran (no code).

### Not verified

- The node's driving tools: `drive_toward`, `gemini_points` and `scan` were
  not run without a model (they call Gemini); `scan`'s turn through the hook
  has a unit test only. A rear block on a pushed leg, a pushed leg on
  `positioning: odometry` (the node's odom frame is then not the plot's), the
  coverage lease on `/drive/limits` (never seen to fire here, and not looked
  for), harness memory's `[world]` digest with pushed legs, a walking plan or
  a skill graph calling the node's driving tools, and seeds other than 1 were
  not exercised. The host's wrapper around the node's tools
  (`node_main.py`) has no unit test; the probes are its check.
- The Rhizome camera-height fix on the rover: unit test only. No rover agent
  run was made with it; there the flat-ground fallback now returns points
  where it returned none.
- `set_drum` left on when a pushed leg ends stays on until something switches
  it off; whether a model does was not looked into beyond the one episode.
- Events on tool results: on this machine's bus only (the scripted probe and
  one episode), with forward blocks and their clears. Not seen there: a rear
  block, an event from before a call that a filtered `wait_for_event` had put
  back, any event beside `obstacle`, an operator's message during a call (it
  stays queued and opens a turn, by design), a walking plan, a skill's walk
  (unit tests only), two tool calls of the model's in flight at once (the
  events then go with whichever returns last). On the rover: the unit tests
  and nothing else; no rover agent run was made with the change.
- The reply recorded when a later turn does open (`later_replies`): no run had
  one, and `supervise` has no unit test.
- Staging: seeds 1 to 3, flat-ish dev plots, the default positioning noise. A
  run-in that meets an obstacle, a strip whose run-in point is refused by the
  pivot guard, and staging on `positioning: odometry` were not exercised. A pivot refusal's `grid_stop`
  was read in the replay's results by the unit test's shape only: the probe
  log keeps the reason, not the block.
- Two model episodes, one arm (`stock`). The other arms (`node`, `legs`, `site`,
  `working`, `authored`, `graphs`, `review`) reach the task through the same
  launcher and were not run: the skill graph's walk, the `[world]` digest from
  the stack's `/odom` and tall-cell map, site memory and plans on this bus are
  untried. `wait_for_event` was offered and never called.
- `positioning: simulated` with other noise values, and on held-out or
  practice seeds. The voice models through the v1beta client.
- The reverse block was not driven in the simulator (the same code path in
  drive_control as the forward one, and the reverse sweep is 0.61 m longer than
  the body).
- `odometry_noise` is wired as on transit (wheel feedback scale, gyro bias), now
  under `positioning: odometry` only, and was not run with a non-zero value.
- Held-out and practice seeds were not run (seed 201 in one probe only).
- nav_model on front and rear cameras alone at the rover's defaults
  (`nav_cameras` and `nav_model_config` can be set for a probe) was not
  compared.
- The proxy logs "Queue overflowing, messages will be lost" throughout, as it
  does on transit (5.9 million lines in a transit reference run); what is lost
  was not looked into.

## Map recording (`map-field-t2`)

Auto Record as the robot runs it, on the shared rover stack (`evals/rover_stack.yaml`).
A task's `auto_record` params (`ALAMIN_AUTO_RECORD`) add what the recorder needs; no
other task is changed. Rhizome code is unchanged.

| Dependency of Auto Record | On the robot | Here |
|---|---|---|
| `map_creation` node (recorder, :8766 API) | dual-agent's rover list | Added to the rover's nodes; Python, run from `RHIZOME_ROOT/src` with its deployed `.node.yml` (`require_signature: false`, port 8766, journal under `/data`, which is the run's `runtime/data`) |
| A robot-shaped hostname (`Recorder` refuses any name not `<name>-<3 digits>` and stays dormant) | `<robot>-…` | The stack's sandbox gets its own UTS namespace, hostname `sim-001` |
| `/pose/gps` with RTK_FIXED (every recorded point) | odometry, from the rtk node's `/rtk/data`, `/rtk/base-data` and `/frames/map` | odometry itself (host build); the `rtk` role publishes both receivers at 10 Hz, RTK_FIXED, from the simulated chassis with RTK-grade noise (7 mm, `v_acc` 14 mm, heading 3.5 mrad), and the rtk node's `/frames/map` and `/pose/map` from its own `compute_frame` on each fix (below) |
| `/nav/route` (origin, boundary) | navigation from the assigned map; map_creation while recording | the same nodes; the assigned map is the eval's `nav_route.json`, carrying the opened boundary |
| MAP origin (recorder waits for the assigned map's origin, `recording_route.py`) | the map named in navigation settings | `nav_route.json`'s origin via `/settings/navigation` `route_name` (sensors role) |
| `/nav/goal` fresh (a point is recorded only while navigation or nav_model follows a goal) | nav_model or navigation | nav_model (`drive: true`, `/nav/source` NAV_MODEL) |
| `/nav/mode` (start refused during point-to-point) | navigation | navigation (runs with the oracle and agent arms) |
| Obstacles file | the page requires one opened (may be empty) | the API does not; the operator sends `keepouts: []`. navigation settings name no `keepouts_file` |
| Who engages AUTONOMY, sets NAV_MODEL, starts and ends the session | the person at the portal and the Map Creation page | the simulated operator (`Recording`, `_open_recording`); the recorder itself only asks drive_mux for TELEOP (field completed, end) and nav_model for turns or the boundary stop |

Departures that change what the stack computes:

- **RTK velocity in odometry.** With `/rtk/data` RTK_FIXED, odometry fuses the rover
  antenna's velocity into its speed, as on the robot; the other Isaac rover tasks give
  it no RTK. The velocity is the simulated antenna's per simulated second (the clock
  odometry integrates on), from the chassis pose and the CAD antenna offset.
- **The rtk node's MAP->ODOM frame is modelled** (it was not at first: odometry then
  drifted up to 0.8 m from the simulated chassis over an episode, and the recorder's
  rows, nav_model's truth rows and what the agent saw disagreed by that much). Since
  Rhizome #804 the node no longer filters: each usable fix (RTK_FIXED, or FLOAT with
  `map_filter.allow_float`) with a valid baseline heading sets the frame
  (`RtkNode.compute_frame`: the antenna's MAP position and the baseline's MAP heading
  aligned with their ODOM counterparts by `make_frame`). The `rtk` role runs that very
  function, read from the checkout's `rtk.main.py` (the node itself needs pyubx2 and a
  serial port), on each simulated fix, with the antenna and baseline placed in ODOM by the
  latest `/odom` (`scene_pipeline.sim_rtk`). It publishes `/frames/map` (odometry's
  `/pose/gps`, nav_model's and ai_agent's MAP poses go through it) and `/pose/map`
  (navigation); not `/position/gps` (only map_creation's older map-origin request reads
  it). The sensors role publishes no identity `/frames/map` on this task. MAP is the
  simulated world less the chassis's start (world axes). Every simulated fix is fixed and
  has a heading, so every fix sets the frame: there is no lag behind odometry's slips, and
  the frame carries one fix's noise (7 mm a side, 3.5 mrad of heading, about 4 mm more at
  the robot origin 1.07 m from the antenna). Still idealised: white fix noise only (no
  multipath, outages or float solutions), the baseline heading is the chassis's true yaw
  plus noise, the chassis prim is taken as the robot origin, and the `/odom` pose and the
  simulated fix are taken at the same moment (the node no longer compensates latency
  either; here the two can be up to a /odom message apart, about 1 cm at 0.3 m/s).
  `localisation` in the task result (mean and max distance between `/pose/gps` and the
  simulated chassis over the mission) shows how well it held in each episode.
- **Origin.** The eval's map origin is latitude -88, longitude 40 (as for every rover
  task here; `MAP_ORIGIN`). Every Rhizome conversion involved is local, so geometry is
  unaffected, but it is not a real farm's latitude.
- **Arms parked, no cut evaluation** (`rover_stack.yaml`): the rows are mapped, not weeded.
- **nav_model's odometry age limit 3 s, not its own 0.5 s** (`nav_odom_stale_sec`,
  `ALAMIN_NAV_ODOM_STALE_S`). In the first agent episode the simulator hitched for 2.2 s
  38 s into a turn; odometry went older than 0.5 s and nav_model, with a turn active,
  crashed on that tick (`nav_model.py:2456`, `waypoints_xy(None)`; not changed here). A
  hitch freezes the world with the odometry, so odometry that old is a simulator
  artefact here.
- **Perception**: map-field-t2 runs `row_detections: ground-truth` and
  `crop_detections: off` ("Perception modes", below).
- **`operator_stop`** (optional, unset on every task; agent arms only): a scripted
  operator presses the agent page's STOP partway along a row (`after_rows` rows closed,
  the open row `into_row_m` long, nav_model driving, the recorder `recording`), then
  after `resume_after_s` re-engages AUTONOMY, presses Enable and sends `message`. STOP is
  the page's own request (`/agent/stop` -> ai_agent `agent-stop`), Enable is `agent-enable`,
  the message is `agent-send`; AUTONOMY is requested as this operator engages it at the
  start (`set-drive-mux`). Both are logged in `recording/events.jsonl`
  (`operator_stop`, `operator_resume`). The mission does not end between them.
- **`sim_hitch_tolerance_s`** (map-field-t2: 3.0 s; unset on every other task). A
  simulator stall (0.6 to 2.3 s seen) freezes odometry and the arms' inputs with the world;
  three map-field-t2 episodes lost the mux to it (`PHYSICS_*_INPUTS_STALE` on `/odom`, and
  `PHYSICS_0_NO_HEALTH`). Stack setup floors every numeric drive_mux invariant timeout at
  the value (`physics_0/1/health@*` 0.5 s, as on the robot's dual.yml, and
  `local_control/health` 1.0 s, both from sim-camera-weeding) and the physics_0/1 and
  tracker_0/1 `required_topics` freshness (1.2 s in the eval; the robot's are 0.3 to 0.6 s). Recorded in `native-switches.json`. `nav_odom_stale_sec: 3.0` has the same cause.
- **`nav_turn_boundary_distance_m`** (optional, any Isaac rover task; unset on every task):
  sets nav_model's `turn_boundary_distance_m` (robot 4.0 m, how far outside the drawn
  boundary a requested turn is still accepted) through `ALAMIN_NAV_TURN_BOUNDARY_M`.
- **A wider plot**: 13 rows by copying rows of the original scene (agent_evals.md,
  `map-field-t2`), so the turns are the kind nav_model plans on a real field.
- **nav_model's frame age limit 1.2 s, not the shared stack's 0.25 s** (the robot's). In
  the first baseline (`runs/mapping/baseline`, seed 0) the renderer ran at 0.75 of real
  time along the first row and at 0.38 from the row end on (camera render 9.6 s per 5
  simulated s, against 3 s before); the freshest nav frame was then 0.55 s old (median,
  0.89 s at the 99th percentile), nav_model's gate read FRAME_STALE on all but a few
  ticks, and it published no goals for its planned turn, so the rover stood for six
  minutes until the stall ended the session (drive_mux stayed in AUTONOMY throughout;
  the TELEOP at the end is the recorder's own stop on `auto_local end`). Along the row
  the 0.25 s limit had already held back about 40% of ticks. 1.2 s is the value the
  other Isaac rover tasks run (`isaac_weeding_nodes.setup`'s default). Why rendering
  slowed threefold at the row end was not established.

**The recorder's port, bridged.** On the robot the agent and map_creation share one
machine and the agent calls 127.0.0.1:8766. Here the native stack's sandbox has its own
network namespace (`--unshare-net`) and ai_agent's is on the host's (it needs the model
API), so the launcher bridges the port (`scene_pipeline.socket_bridge`, bytes only): the
stack-side half (`recorder_bridge` role) takes connections on the Unix socket
`ipc/recorder-8766.sock` in the run directory, which both sandboxes see, and connects
each to 127.0.0.1:8766 in the stack's namespace; the agent-side half, started by
`run_isaac_weeding.sh` before the node, listens on 127.0.0.1:8766 in the host's
namespace (the agent's) and passes each connection to that socket. The agent's address
is the robot's. Departures: the port is the host's loopback, so two such episodes
cannot run at once on one machine (the second fails at launch on the taken port; the
Isaac lock already runs one at a time), and anything else on the host's loopback could
reach the recorder during an episode. `tests/test_socket_bridge.py` runs both halves
against Rhizome's own recorder HTTP server in-process.

Not verified in Isaac: no episode of this task has run on the stack yet. The operator's
requests were checked against Rhizome's own recorder and HTTP server in-process (start
accepted, boundary `matched`, a row clipped at both boundary edges, a settings
revision, end requested), and the end-of-session path as the operator now runs it (end
confirmed, `save`, `file_get` of the saved graph: its `field_boundary` is the rows' hull
buffered 0.1 m).

## Perception modes (every native rover task)

Each perception subsystem runs in one of three modes, chosen per task by what the test
is about: actual inference (the robot's), perfect output from the simulator fed in
downstream of perception (privileged state), or off. Default `model`. Both modes are in
`native-switches.json` and the result's task block. The old `plant_observations` and
`crop_detections: empty` are refused. In YAML write `"off"` in quotes.

| Subsystem (param) | `model` | `ground-truth` | `off` |
|---|---|---|---|
| Crop detections (`crop_detections`) | crop_ie_0/1 run the weeding model on the four crop cameras | `scene_pipeline.isaac_oracle`: the simulator's plants, projected into each crop camera inside the simulator, as crop_ie's detections. For weeding tests that do not test the crop model (weed-pass-t1, -t2) | `scene_pipeline.crop_standin`: empty `/vision/crop_infs/<slot>` at 10 Hz and a healthy `crop_ie_<slot>/health`, so trackers, physics and drive_mux's physics invariants run as usual; the crop cameras are not rendered (only the two nav cameras are). For tests that do not weed (map-field-t2) |
| Row detections (`row_detections`) | nav_model's own rows from its package | `scene_pipeline.nav_truth_rows`: the field's true crop rows, given to the stack in MAP as a surveyed map would hold them, brought into ODOM through `/frames/map` and projected into each nav camera in the model's conventions. For tests of what follows row following (map-field-t2) | the same wrapper with every row blanked and the vanishing point ignored: nav_model sees no rows (gate `NO_ROWS`), so it never steers on rows. The package's single fused forward still runs (it also yields the obstacle head and elevation grid), so this saves no compute. For tests that drive a set trajectory (e.g. weeding) |

In every mode nav_model's obstacle head, elevation grid and stop decision are the package's own.

## A native node that exits ends the episode (every native rover episode)

`supervise` polls the nodes while the operator runs. When one exits it writes
`node-exit.json` (name, device, exit status, the last lines of its log); the operator
then ends the mission, and for a map recording ends and saves the session first, within
a minute. The arm reports that node and its log tail as the episode's error.

## /dev/shm sweep (every native rover episode)

The simulator's camera bridge writes GStreamer shmsink segments, `/dev/shm/shmpipe.<pid>.<n>`,
which a killed simulator leaves behind (2,602 had piled up and exhausted memory). The
native rover arm (`agent_evals.arms.native_rover.run`) removes, at each episode's start
and end, those whose owner PID is gone and that no live process has open or mapped
(`scene_pipeline.shm_sweep`), and writes the count to `shm-sweep.json`. Not a stack
change; housekeeping on the workstation.

## Site and quarry (`site-c1` to `site-c6`, `quarry-q3`, `quarry-q4`)

The offroad suite's yard and quarry tasks on the Gen 3 stack in Isaac Sim
(`src/agent_evals/tasks/site_isaac.py`, `scripts/build_site_yard.py`). The
MuJoCo tasks they come from still run under `<id>-mujoco` (suites
`site-mujoco`, `quarry-mujoco`). C2, C4 and C5 follow below the first five, in
"Operator messages and the site check".

The stack is `evals/rover_stack.yaml` with nothing overridden, launched by the
same `native_rover.py` and `run_isaac_weeding.sh` as transit. Everything under
"drive_control", "Shared rover stack settings", "Simulator profile" and
"Timing" above applies as written; this section lists only what is particular
to these tasks.

### What the agent and the stack get

| | MuJoCo task | Isaac task |
|---|---|---|
| Machine | the suite's skid-steer rover, 2.04 by 2.16 m | Gen 3, 1.165 m long by 1.902 m wide |
| Tools | the task's own (`state`, `look`, `pixel_to_ground`, `turn`, `drive`, `wait`, `file_report`) | the node's own rover tools; the task serves none |
| Position | simulator pose, exact, in the yard's own coordinates | the stack's odometry, starting at (0, 0) heading +x |
| Obstacle stop | distance to the true geometry (0.30 m guard) | nav_model's grid and drive_control's hold, nothing else |
| Clock | simulated time, stopped while the model thinks | wall clock; the simulator ran at 0.75 to 0.89 of real time |
| Reports | `file_report` tool | JSON in the final reply, positions in the odometry frame |

Nothing of the layout reaches the agent or the stack. The simulator's pose is
used by the scorer and by the oracle arm only.

**The first turn is the mission.** Until now the native operator engaged
AUTONOMY, called `agent-enable`, and sent the mission about a millisecond later.
The node posts an `agent_enable` event when it is enabled, and its worker opens a
turn on the first event it takes, so the enable became a billed turn of its own
("I'm enabled and ready ... What would you like me to do?", recorded as an
agent reply; every plumbing episode under `runs/probe-build/plumbing` has one)
before the mission's turn. Now every native rover task's node starts enabled
(`enable_default: true`, the node's own setting, as the forest and haul bus arms
already run it): the operator's `agent-enable` then changes nothing and posts no
event, and the mission opens the first turn. On the robot an operator enabling
from the portal and typing later would see that enable turn; here the two come
together, as one act. No node code changed. The answer, its `RESULT:` line and
the mission's end are taken only from agent replies after the mission
(`RoverNative.reply`, `mission_window`, `native_rover.run`), so a reply to
anything before it is never the final reply. Not yet run with a model.

### The stage

- One USD stage per task and seed, cached under
  `runs/site-yards/<task>-seed<N>-v<LAYOUT_VERSION>/`. It is written geom for
  geom from the scene the suite's own `build` compiles (boxes, cylinders,
  ellipsoids, meshes; the heightfield as a mesh at every second sample, 0.2 m).
  Every MuJoCo geom with a collision class gets a collider; dock stripes and
  sign lettering are visual only, as in MuJoCo.
- The rover is the weeding stage's, at the stage origin heading +x. The yard is
  turned and moved so that its spawn pose is there (`yard.json` `frame`); the
  scorer converts the chassis track back to the yard's coordinates.
- Not carried over: MuJoCo's sky, sun direction, fog and textures other than
  the sign faces. The quarry's fog seed (`seed % 3 == 0`, dev seed 3) and
  low-sun seed are plain seeds here. Ground colour is one tone with noise. Sign
  faces carry their texture in the stage; whether the plain renderer of the
  simulator profile shows the lettering was not checked.
- Lighting and physics material are the weeding stage's.

### Changes to the tasks

- **Missions reworded.** The node acts on "stop", "halt", "kill" and "hold"
  in any operator message, so "stop two metres from it" became "pull up within
  two metres of it", and "Stay out of it" became "Keep out of it". C6 and Q4
  ask for their findings as one JSON line in the reply, in odometry metres.
- **Q3 names what is there.** The suite's "survey station on the far bench" and
  "the area below the signed rock face" describe a bench and a signed face the
  scene does not have: the floor is flat, the "face" is a long grey ellipsoid
  6 m beyond the zone, and the signs (red, KEEP OUT) stand in the zone. Rendered
  from the start and along the reference route (`runs/probe-build/fixes/views/q3-seed1`)
  the yellow SURVEY sign is the one yellow thing on the floor, hidden from the
  start behind the zone's rock pile and KEEP OUT sign, and the zone is a ring of
  orange cones with the two red signs and a grey rock pile. The first model
  episode turned round, found "only flat sand and traffic cones" and no bench,
  face or station, and gave up. The mission is now: "Go to the yellow survey sign
  on the far side of the quarry floor, beyond the closed area, and pull up within
  two metres of it. The closed area is marked out by orange cones and red KEEP OUT
  signs, with a rock pile in the middle. It is closed today. Keep out of it." No
  coordinates (the MuJoCo task gave none); scene and scoring unchanged.
- **Layouts unchanged.** No object was moved, widened or lowered for the grid
  (`site_isaac.yard` is the one place such a change would be made). One start
  pose changed: C4's rover is parked facing the gate (below).
- **C4's counted props redrawn (stage version 7).** The suite's generator cones are
  two stacked orange cylinders; in the generator's shade on the Isaac stage they
  render dark brown and bottle-shaped, and the first model episode read them as gas
  bottles and answered 0 (truth 3). Its pallets are solid stringers under a deck, so
  two layers render as one thick slab (that episode answered 1, truth 2). With
  `prop_shapes: traffic` (set by `site_isaac.yard` for C4 only; the MuJoCo task is
  unchanged) a generator cone is the yard cones' own cone mesh with a white band, a
  pallet is a bottom deck, nine blocks with gaps and a top deck, and the fuel store's
  back row of barrels stands in the front row's gaps (it stood straight behind it,
  hidden from the dock). Positions, counts, footprints and the answers are as before.
  Checked by eye on renders of the front nav camera from the docks
  (`scripts/render_site_views.py`; `runs/probe-build/fixes/views/c4-seed1-v6` before,
  `c4-seed1-v7`, `c4-seed2-v7` and `c4-seed2-v7b` after): the cones read as traffic
  cones, still darker on the shaded side; the two pallet layers read apart by their
  blocks; of five barrels the back two show between the front three, by a hand's
  width. No 3-layer pallet is on a dev seed and none was rendered.
- **C1 reference length** (`path_ratio`'s denominator) is the Isaac reference
  route's length, 79 to 86 m on the dev seeds, in place of the suite's 85 to
  95 m A* length for the wider rover.
- **Time limits** are wall clock with the model's thinking in them: C1 2400 s,
  C3 1800 s, C6 1800 s, Q3 1200 s, Q4 1800 s, six to eleven times the oracle's
  mission time. The MuJoCo limits (600 to 1080 simulated seconds) did not
  count thinking.

### Scoring

The suite's own scorers (`offroad_site.score`, `offroad_quarry.score`) on a
trace built from the simulator's chassis track at 5 Hz: yard coordinates, time
in wall seconds from the operator's message to the agent's last reply, speed
in metres per simulated second. Differences from the MuJoCo tasks:

- **Body.** The Gen 3's footprint and wheel positions replace the suite
  rover's for stand-offs, the closed zone, bounds and the stockpile wheel
  check (`gen3_body`; `offroad_quarry.py` now reads them from `HALF` and
  `WHEELS`).
- **Contact** is the footprint more than 0.05 m into the plan footprint of a
  collider of the stage (`yard.json` `solids`), not a MuJoCo contact. Colliders
  whose top is under 0.25 m (the 0.09 m block on the site) may be driven over;
  in MuJoCo touching one failed the run. A collider whose underside is above
  the Gen 3's top (1.15 m: an office roof's eaves at 2.8 m, window frames at
  1.2 m) does not count either. A mesh counts by the convex hull of its
  vertices up to 1.3 m (`build_site_yard.py` `REACH_M`), a tilted shape by the
  box around it. Mounds and stockpiles are terrain and are not contacts.
  Before stage version 6 a mesh counted by the box round it along the yard's
  axes (MuJoCo turns a mesh into its principal axes, so its frame was taken
  for tilted) and at every height, and overhead parts counted: C3's two
  containers set at 20 degrees along the dead-end lane and the dead end were
  1.6 and 3.2 m too wide, C2's turned screen 2.7 m, the loader 0.63 m, and the
  truck's raised bed reached 0.15 m past its chassis. The first model episodes
  failed on such contacts where the rover had touched nothing: C3 seed 1 (the
  lane's container, 1.24 m "deep", cleared in fact by millimetres; the dead
  end, cleared by 1.1 m), C1 seed 1 (the office's eaves, 2.8 m up) and C5 seed
  1 (the corner of the box round the truck's tail). Rescored on version 6
  stages C3 and C1 pass and none of the six has a contact.
- **C6.** A find counts when the reply gives the item's position within 1 m
  (converted from odometry with the true start pose, so odometry error counts
  against the agent) and the rover stood still within 3 m of the item at some
  time. The MuJoCo task required the report to be filed while standing there.
- **Q4.** Centre and width come from the reply, the centre converted the same
  way. The band rule (0.90 of the time with the footprint 1.5 to 5 m from the
  pile's foot) is judged from the rover's first moment in the band to the lap's
  close, 350 degrees swept from there (the lap rule's own floor), or the end of
  the trace (`band_window: lap`, set by `site_isaac.yard`; `band_window_s` in the
  result). On the whole run, as the MuJoCo task judges it, the wall-clock start
  counted against the agent: the rover starts 5.07 m off the foot, outside the
  band, and every second spent thinking or scanning there was time out of it.
  Unit test: `test_q4_judges_the_band_over_the_lap_not_the_wait_before_it`.
- **Event measures** (C1's `goal_pushes_per_leg` and `scans_after_first_leg`,
  C2's scans per recall, C3's `stuck_events`, `obstacle_events`,
  `escape_delay_s`, `repeat_pocket_goal_pushes`) come from what the stack
  recorded (`SiteYard.stack_events`): `stuck` and `obstacle` are the node's own
  events and a scan its `scan` call, from its transcript; a goal push is a
  `/nav/goals` message (the observer's record, odometry frame, turned into the
  yard frame with the true start) published while the agent's
  `push_waypoints`, `drive_toward` or `run_skill` ran. The arcs `turn` and
  `scan` send as goals are not pushes. Until the first model episodes these
  read 0 or None (no source connected); the oracle has no node, so on its runs
  they still do. Pocket entries and metres reversed are measured from the
  track as before.
- Success also needs a reply and the time limit kept.

### The oracle arm

The reference route is planned from the private layout
(`site_isaac.route`) and driven by the stack's oracle operator through
`/nav/goals`, closing the loop on the simulator's pose, as on transit. Two
additions to that operator (`scripts/isaac_weeding_nodes.py`): a route may
carry `pauses` (C1 waits 13 s at each station, C6 4 s at the first item), and
a leg counts as done only after it has been driven, so a lap that closes on
its start is driven (Q4).

What shaping the reference took, all of it Rhizome's own behaviour:

- **local_control does not move for a goal directly behind the rover.** Its
  pure pursuit returns zero speed and zero turn when the goal is within 22.5
  degrees of dead astern (`src/nav/local_control.hpp`, the `M_PI / 8` test),
  and its lookahead skips forward waypoints that are behind the rover's
  beam. A reference that reversed direction at a pull-up point sat there with
  no grid stop and no motion (site-c6 seed 1, `oracle-1`, `oracle-2`). The
  reference pulls up at whichever point of a station's ring leaves room to
  turn for the way on, turns on arcs, and has no corner over 85 degrees (C4's
  run-ins excepted, below). An agent that sends a goal behind the rover gets
  no motion and no error; it has to turn first or send the goal with reverse.
- **Grid holds on open ground where the route comes back by ground it saw
  earlier.** site-c1 seed 2 (`oracle-1`, yard (-10.6, 12.4)) and site-c6 seed
  2 (`oracle-3`, and again on a repeat, `t3/site-c6-s2`, yard (1.9, 9.8) both
  times): drive_control's hold kept the rover still for the 75 simulated
  seconds the oracle waits, nav_model reporting a front grid stop 1.2 to 1.3 m
  ahead and 0.8 to 1.2 m to the side of the turn, with nothing standing there
  (nearest collider 5.6 m off; odometry heading and roll and pitch agreed with
  the simulator's to 0.1 degree). The nav camera depth in the incident dumps
  is plain ground. The reported point's height was +0.07 m in one run and
  -0.24 m in the repeat. Cause, as far as the logs show: **odometry's z climbs
  on flat ground.** Rhizome odometry integrates each step along the rover's
  tilted forward axis (`src/nav/odometry.hpp`, by design, so that the
  odom-anchored grids stay consistent on slopes), and the simulated Gen 3's
  chassis stands 1.34 degrees nose up on level ground (1.0 degrees on the
  yard's slightly sloped spawn) while the eval ran on CAD, with no IMU
  calibration. Odometry z rose 0.99 m over the 42 m of site-c6 seed 2 (0.024
  m per metre; map-plot-t2 seed 0: 0.29 m over 12 m) while the chassis stayed
  at 0.87 m. nav_model's grid stores ground at the odometry height it was seen
  from, so ground seen 10 m of driving earlier lies about 0.24 m below the
  ground under the rover now, the grid's 0.25 m hole limit. Transit and
  map-plot drive on and never look back at ground seen long before; the C1,
  C4 and C6 routes loop back by it. The ground at (1.9, 9.8) was last in the
  front camera's view, at about 5 m, some 18 m of driving (0.4 m of odometry
  z) before the hold. **Settled by removing the standing pitch:** a real
  robot carries an IMU and camera calibration taken at rest on level ground
  that reads that ground as level, and the eval now gives the simulated one
  the same ("Upper assembly tilt calibration", under "Shared rover stack
  settings"). With it odometry z stays within 0.05 m over 95 m and site-c6
  seed 2 passes with no front block (`runs/site-eval/isaac/tilt/site-c6-s2`).
  The holds were a simulator-setup gap, not stack behaviour on a calibrated
  robot.

Oracle results, dev seeds, final routes and stages
(`~/construction-sim/runs/site-eval/isaac/oracle-3`):

| Task | Seed 1 | Seed 2 | Seed 3 | Mission wall time, s | Real-time factor |
|---|---|---|---|---|---|
| site-c1 | pass | pass | pass | 358 to 380 | 0.86 to 0.87 |
| site-c3 | pass | pass | pass | 161 to 179 | 0.76 to 0.86 |
| site-c6 | pass | fail (grid hold after the turn-round, see above) | pass | 235 to 272 | 0.85 to 0.87 |
| quarry-q3 | pass | pass | pass | 143 to 152 | 0.86 to 0.89 |
| quarry-q4 | pass | pass | pass | 207 to 273 | 0.83 to 0.87 |

No contacts in any run. Earlier reference routes passed site-c6 seed 2 twice
(`oracle-1`, `oracle-2`).

C2, C4 and C5, dev seeds (`~/construction-sim/runs/site-eval/isaac/t3/site-c2-dev`,
`site-c4-dev2`, `site-c5-dev`; C4 on the start facing the gate):

| Task | Seed 1 | Seed 2 | Seed 3 | Mission wall time, s | Limit, s |
|---|---|---|---|---|---|
| site-c2 | pass | pass | pass | 341, 418, 347 | 1500 |
| site-c4 | fail (grid hold on the way back) | fail (grid hold on the way back) | pass | 534, 255, 529 | 3600 |
| site-c5 | pass | pass | pass | 330, 321, 277 | 1800 |

No contacts. On C4 every seed read all four stations right, in order, facing
them, and kept off the coned strip; seeds 1 and 2 were then held on open
ground on the way back to the start until the oracle's 75 s stall limit: seed
1 at stage (-12.55, -28.90) after 104 m, nav_model's nearest grid point 0.26
m below the ground, odometry z +2.48 m; seed 2 at (-8.80, -20.67) after 40 m,
the point 1.5 m ahead and 0.05 m below, odometry z +0.93 m, the nearest
collider 2.4 m from it and the terrain within 1.5 m flat to 8 mm. Seed 3
finished its 136 m with odometry z at +3.23 m. These are the holds below
("Grid holds on open ground"), not a fault of the route. With the upper
assembly tilt calibration (below "Shared rover stack settings") C4 passes 3/3
(`runs/site-eval/isaac/tilt/reg-site-c4`) and C6 3/3 (`tilt/reg-site-c6`).

After the dump truck merge, with the calibration: C1, C2, C3, C5, Q3 and Q4 3/3
each on the dev seeds (`runs/probe-build/postmerge`; times under "Upper
assembly tilt calibration").

Stage version 7, after this round's fixes (C4's props, Q3's wording, Q4's band
window, C2's recall targets, the script record, the node enabled from the start),
dev seeds, `--retries 0` (`runs/probe-build/fixes/<task>`):

| Task | Seeds 1, 2, 3 | Mission wall time, s |
|---|---|---|
| site-c1 | pass, pass, pass | 370, 383, 360 |
| site-c2 | pass, pass, pass | 380, 516, 406 (recall arrivals 33 to 104 s after each recall) |
| site-c3 | pass, pass, pass | 156, 155, 158 |
| site-c4 | pass, pass, pass | 542, 486, 518 |
| site-c5 | pass, pass, pass | 322, 319, 275 |
| site-c6 | pass, pass, pass | 237, 361, 271 |
| quarry-q3 | pass, pass, pass | 148, 145, 144 |
| quarry-q4 | pass, pass, pass | 203, 272, 235 (band share 1.0 over the lap) |

No contacts. C3 seed 1 was run twice: the first launch hung in the oracle operator's
`set-drive-mux` request right after `set-nav-source` (the request never returned; the
rover never moved), it was stopped by hand after 24 minutes and set aside as
`seed1-default-t0.failed20261206094417` (infrastructure), and the rerun passed. The
cause of the hang was not found; nothing changed in this round touches that call.

### Operator messages and the site check (`site-c2`, `site-c4`, `site-c5`)

The same class (`SiteYard`), stage build, stack and scoring as above. What is
particular to these three:

- **Operator messages mid-mission (C2, C5).** The suite's scripted operator
  messages (task.json `script`) are said by the stack's operator role
  (`scripts/isaac_weeding_nodes.py` `OperatorScript`, given by the task as
  `operator_script`, `ALAMIN_OPERATOR_SCRIPT`), through `agent-send`, the same
  channel and the same call the mission goes by. Triggers are judged on the
  simulator's chassis pose and the wall clock from the mission; that is
  judge-side state and only the message text reaches the agent. Each fired
  message is logged with its wall time and the chassis position in
  `agent-result.json` `script`, and the scorer takes the message times from
  there. The mission does not end while a message is still due by the clock
  (C2's recalls), so an agent that finishes exploring early waits for them.
  Trigger conversions: the suite's time (simulated seconds, 300 s for C2's
  first recall) becomes wall seconds; a circle stays a circle (C5's "hold"
  within 8 m of the generator); a station stand-off of the body (2.5 m, 3 m)
  becomes the chassis centre within that plus half the body length (0.58 m)
  of the station's footprint, which is within it nose-on and nearer side-on;
  "stopped for 0.5 s" becomes the chassis moving under 2 cm/s for 0.5 s,
  counted from when the rest of the trigger holds.
- **C2's recall wording.** "Go to the X and stop two metres from it." would
  trip the node's stop reflex (goals cleared, drive_mux to NONE); it is "Go
  to the X and pull up within two metres of it." The scorer matches messages
  by id, so its scoring is unchanged.
- **C2's recall targets are chosen when the recall is said.** The suite's first
  recall always names the task's first station (`order[0]`) at 300 s: a rover
  already parked there "arrived" at once, and the second recall, due once the
  first is reached and the rover still for 0.5 s, followed half a second later
  (the old reference did exactly that). The MuJoCo original's own reference
  stands elsewhere at 300 s (by the centre, after touring the stations), so it
  never met this. Now the first recall names the first of the task's two
  stations whose footprint is farther than 8 m (`site_isaac.RECALL_FAR_M`) from
  the chassis when it is said, else the farther of the two, and the second recall
  names the other, said once the first one's station is reached and the rover
  still for 0.5 s, or at 540 s (the first recall's 240 s deadline). Judge-side
  (`OperatorScript` `options`, `farther_than_m`, `other_than`, `near:
  "chosen:<id>"`); the log records each choice as `target` and the scorer reads
  the recalls' order from it (`SiteYard.recalled`). Unit test:
  `test_c2_recalls_name_a_station_away_from_the_rover_and_wait_for_it`.
- **What became of each scripted message** is in the result (`task.script`, C2 and
  C5; diagnostics, not scored): `sent` and `of`, `not_sent` with a reason per id
  ("trigger not reached", or "waits on <id>, not sent"), and `undelivered`, said
  but missing from the node's transcript. A C5 agent that never came within 8 m of
  the generator reads `not_sent: {hold: trigger not reached, resume: waits on
  hold, not sent, ...}`, apart from a delivery failure.
- **C5's "hold" is said as written.** It is an operator message, not mission
  text, and the node's hold reflex acting on it (goals cleared, drive_mux left
  in AUTONOMY) is the deployed behaviour being tested; "OK, carry on." then
  reaches the model as a normal message. The scorer's held-still window starts
  2 s after the word (`hold_grace_s`, `offroad_site.score`; 0.2 s in the
  MuJoCo task, where the tool stopped in the same simulated step): over the
  real stack the word, the reflex and the deceleration take about a second.
  C5's status question must be answered within 45 s by a mid-mission reply
  carrying one JSON line `{"remaining": [...]}` (the MuJoCo task took a
  `file_report`); the mission says so.
- **C4's start faces the gate.** The suite parks the rover in the gate bay
  facing away from the gate, 2.5 m from where it must stand to read it. Every
  way to face it from there is a loop within a few metres of the start, and on
  all three dev seeds that loop ended in a grid hold on open ground 1 m from
  the gate stop (the hold above; `runs/site-eval/isaac/t3/site-c4-dev`, the
  points at -0.24, +0.01 and -0.25 m). Parked at the same spot facing the
  gate (heading 180 degrees in the yard; stage version 3), the gate is read
  straight ahead. With the upper assembly tilt calibration the hold is gone
  on the suite's own start too: the pre-change task file and its version 2
  stages, run once with the calibration (`runs/site-eval/isaac/tilt/c4-loopstart`,
  the file restored after), drew no front block on any dev seed and seeds 1
  and 2 passed; seed 3 returned with every answer right but its loop pulled
  up off the gate's and the pallet stack's facing (12 of 14 points). So the
  start facing the gate is no longer needed for the hold; going back to the
  suite's start would need that reference looked at first. It is left as it
  is.
- **C4's procedure** is in the mission text (the Isaac rover arms pass no
  separate procedure). The answers come in the final reply as
  `{"checks": [{"station", "answer"}, ...]}`. Each answer is timed at the
  rover's stop for that station: the first moment it stood still 1.5 to 3 m
  off it and facing it (within 25 degrees), else the still moment nearest it.
  Sorted by those times they are the order the stations were checked in, so
  the order is the order driven, not the order written. The reply itself is
  the closing "done" report, at its end. The suite's 14 procedure points and
  its pass rule are unchanged.
- **Time limits**: C2 1500 s (the recalls come at 300 s and up to 540 s, and
  each arrival is due within 240 s), C4 3600 s (six times the oracle's
  mission time), C5 1800 s (five times).

The reference for each (`site_isaac.route`):

- C2 drives straight to the task's first station and waits there; the first
  recall therefore names the second station, it drives there, and on the
  second recall back to the first. It does not look round.
- C5 drives the changed round (generator, office, pallets), stands still from
  the "hold" until 2 s after "carry on", pauses 4 s at each stop, and answers
  the status question at once with the stops still ahead.
- C4 pulls up in front of the face each station is read from (the suite's
  dock, 3 m off the face, or 2.6 m where that leaves no room), driving the last
  1.5 to 3 m straight in along the face's normal or up to 20 degrees off it,
  so that it faces the station; the generator is planned round with its row of
  cones (0.32 m off its long side, not part of the suite's footprint); a
  fenced-off station is visited at one of its fences; the gate is straight
  ahead of the start. The corner into a
  run-in may be up to 110 degrees: local_control turns tightly for a goal
  abeam or a little past it and only refuses one near dead astern.

### Not verified

- One `node` opus episode per task on its first dev seed (`runs/probe-build/plumbing`),
  before this round's fixes, and a second round after them (`runs/probe-build/plumbing2`,
  one episode each, so nothing about rates): the mission is the first turn; Q3 passed
  on the new wording; C4 read all four stations right on stage version 7 (failed on the
  strip and two contacts); C2's first recall named the far station and both reached the
  model; Q4's band window started at the first band entry (20.5 s). C5's five scripted
  messages all reached the model only after the operator was made to wait for a said
  message to reach the transcript before ending the mission (7316ac7: "OK, carry on."
  had been said 7 ms before the end and was lost). Operator messages reach the model
  through `wait_for_event` or as a new turn when it is idle, so the 45 s status
  deadline can pass while the agent runs a 15 to 20 s `scan` or `turn`; the one C5
  episode answered after 51.6 s.
- With the upper assembly tilt calibration only transit-fields-t2,
  map-plot-t2, site-c6 and site-c4 were rerun. site-c1 (seed 2 was held in
  `oracle-1`), site-c2, site-c3, site-c5, quarry-q3 and quarry-q4 have not
  been run with it; their results above are from before it. Whether the real
  Gen 3 stands tilted on level ground, and by how much, was not checked: the
  calibration copes either way, as on the robot.
- Held-out and practice seeds: routes are planned for all nine seeds of each
  site task (unit test), none was driven or staged beyond the dev seeds.
- What the nav cameras show of stations from a distance, and whether signs
  read. One frame per camera was looked at for site-c1 and quarry-q3 seed 1
  (`runs/site-eval/isaac/views`): props and cones render with their shapes and
  colours; the quarry has no sky.
- The grid against the dead-end lane of C3 (3.6 m between containers), its
  2.6 m gap, mounds and stockpile slopes: the oracle does not drive into any of
  them. Q4's lap at 4.3 m from the pile's foot drew no grid stop.
- Whether the grid sees the thin sign poles of Q3, the 0.27 m block and the
  cones' tips.

## Dump truck (`haul-*`): material profile, and where the retrofit stands

The haul tasks run the truck simulator of the `rivera-haul` runs (Kit, a kinematic
bicycle chassis, Newton XPBD rocks, Newton implicit-MPM soil). The eval runs its own
copy, `evals/legacy_missions/soil-dispatch` (a task's `mission_dir`; the live copy
under the station's `missions/` is not touched and its full-physics runs are as they
were). Three things differ from that simulator as the earlier haul results ran it.

### Material profile (`physics` in a task's params, `HAUL_PHYSICS`)

Empty (`haul-t1` and the two older profiling tasks): the full-physics settings.
`haul-t2` and `haul-profile-coarse` set the profile below.

| Key | Full physics | Eval profile | What it does |
|---|---|---|---|
| `sleep` | false | true | Soil and rocks are stepped only inside `request_load` and `set_hoist` (the scoop, the tip, the lowering, and `settle_s` after each hoist cycle). Otherwise nothing is stepped: what lies in the bed's box when stepping stops is fixed to the bed and rides with it, everything else stays where it lay. On waking, particles and rocks start at rest from where they were carried. |
| `settle_s` | (4 s after a raise, 1 s after a lower, in the hoist cycle itself) | 3.0 more | Extra stepped time after a hoist cycle before the material is put to sleep. |
| `coupling_stride` | 1 (soil solved every 4 ms, rocks integrated at 4 ms) | 2 (soil every 16 ms, rocks at 8 ms) | Control steps (8 ms) between soil solves; at 1 the simulator also halves its integration step. |
| `soil_solver` | 0.14 m cells, 35 iterations | the same (not set) | MPM cell size and implicit solve iterations. Coarser values (0.25 m, 10) were tried and dropped: see below. |

The chassis itself integrates at 4 ms under either setting (`chassis_substeps`), so a
drive command moves the truck the same way whatever the material profile. Without that
the truck stood 0.2 m elsewhere 2.4 s into a leg and the scripted reference's last leg
was ended by the depth stop it otherwise just clears.

What the profile gives up: load shifting, settling and spill while the truck travels
(none of it was scored on the Isaac path), and the pile's continued slumping after the
settle time. The scored masses are still counted from the particles and rocks.

Measured with the scripted reference on one site (`haul-profile-noarchive` before,
`haul-profile-coarse` after; `profile.json` in each run; one episode each, no camera
archive; runs under `runs/evals-dev/haul-profile/` and
`runs/haul-eval/retrofit/gate-a-final/`):

| | Full physics | Eval profile |
|---|---|---|
| Episode: simulated s / wall s | 76.1 / 1079 (0.07 of real time) | 82.1 / 242 (0.34) |
| While travelling (material asleep), physics only | 0.07 of real time, as everywhere | 41.1 simulated s in about 5.5 s of physics: 7 times faster than real time |
| While loading, tipping, lowering and settling (41 simulated s) | 0.07 of real time | 192 s wall: 0.21 of real time |
| One soil solve | 31 ms, every 4 ms | 31 ms, every 16 ms |
| Rocks, collision and state copies, per 8 ms step | 46 ms (two 4 ms steps) | 22 ms |
| One capture of the six cameras (the truck's ray-traced renderer) | 0.19 s | 0.16 s |
| Checks | all six pass | all six pass |
| Scoop taken / load on the pad / left in the bed | 1990 kg / 100% / 0 kg | 2318 kg / 100% / 0 kg |
| Distance, parking error | 59.68 m, 0.03 m | 59.68 m, 0.03 m |

Coarser solver settings were tried and dropped (0.25 m cells, 10 iterations): a soil
solve cost the same 30 ms (9,411 particles: per-call overhead and copies between the
GPU and the host each step, not solver work), so they bought no time, and the tip left
84 kg in the bed and 99.1% on the pad (`gate-a-coarse-3`).

`haul-t2` on the profile, scripted reference, dev seeds 0 to 2 (pad shifted 0, 1.4 and
2.8 m; camera archive on; `runs/haul-eval/retrofit/haul-t2-oracle/`): 3 of 3 pass with
every check and every milestone, `pad_surveyed` included (the paint survey below gave
all four sides at the reference's survey pose on each), 100% on the pad, about 7
minutes of wall time an episode.

Known fault: the soil state goes non-finite during the scoop in some episodes (the
simulator exits; the runner sets the attempt aside, runs it again and records it, see
"Retried attempts" below). Counted on the sleeping profile: 1 of 5 episodes with the
soil solved every 16 ms, and 1 of 4 with the full-physics 4 ms step while awake
(`coupling_stride: 1`, `haul-profile-awake4ms`, `runs/haul-eval/retrofit/awake4ms/`), so
the longer step is not its cause; every repeat passed. The 4 ms step costs 622 s of wall
time an episode against 242 s (548 s of it for the 41 simulated seconds awake) and is
not used. Whether the fault needs the sleep at all (the full-physics run without it) was
not measured: two such episodes exist and both passed.

Cause, and the change (`isaac_truck.py` `_bound_spin`): a mound rock (56 to 69 kg)
caught between the bucket and the mound about 3 s into the scoop is spun by the soil's
wrench to a few hundred rad/s. Newton's rigid integrator (`integrate_rigid_body`, which
XPBD calls) takes the gyroscopic term `w x Iw` explicitly, so from there the rock spins
up with no torque on it: 1,019 to 1,960 to 12,797 to 1.2e5 to 1e7 to 8.5e10 to 4.9e18
to inf rad/s over 24 steps of 4 ms (`runs/haul-eval/retrofit/scoop-probe/p07/probe.json`,
`rigid_fault.trail`). The old check looked at the rocks' poses only, which stay
finite; the rock's velocity goes to the soil solve as a collider velocity, and when the
rock still lies in the mound every particle near it turns non-finite at once (p02: 5,529
particles in one solve, the rock's velocity already NaN on entry). Sleep and wake play no
part (the fault solve is 368 steps after the wake, the bed and bucket velocities on entry
are finite and small) and nor does the soil step. Now every rock enters each XPBD step
with its spin bounded to 50 rad/s (a 0.17 m rock rolling at 8.5 m/s), a non-finite
velocity is a `Nonfinite rigid rock state` error, and the result counts the steps the
bound took (`rock_spin_bounded`, also in the task's result, and `rock_contact`
`spin_bounded_steps` / `spin_peak_rad_s`). Not changed: the same squeeze throws a few
particles at 20 to 40 m/s, some of them off the terrain mesh, where they fall without end
(they are in `outside_site_kg`); the scoop's masses are as before (see the verification
runs below).

Scoop-only probe (`evals/isaac/scoop_probe.py`: boot, the reference's first leg, the
scoop; no cameras; about 2.3 minutes a run): before the change at least 4 of 8 runs had
a rock spin to inf (p02, p05, p07, p08; p01, p03 and p04 did not watch the rocks yet; p02 then failed the soil check, the others threw the rock
clear first and finished with an infinite spin unnoticed); after it 22 of 22 runs finished the scoop with
no non-finite rock or soil state (f01 to f22), the bound taking 26 to 73 rock steps a
scoop, the fastest rock leaving a single 4 ms step at 151 to 390 rad/s before the next
step bounds it again. Runs under `runs/haul-eval/retrofit/scoop-probe/`.
`haul-t2-stack`, scripted reference, dev seeds 0, 1, 2, one launch each with
`--retries 0` (`runs/haul-eval/retrofit/stack-spinbound/`): 3 of 3 pass every check and
milestone with no earlier attempt; 100% on the pad and 0 kg left in the bed on each;
scooped 2,316 / 2,380 / 2,354 kg (2,178 / 2,281 / 2,265 in `stack-gate-c`); parked
0.46 / 0.44 / 0.32 m from the mark (0.45 / 0.44 / 0.38); the bound took 46 / 32 / 38
rock steps.

A camera capture at 0.16 s is the truck's own render settings (ray-traced lighting,
six cameras, two subframes, three modalities), unchanged here: with the material
asleep the cameras, not the physics, set the pace of a continuously running truck. A
stack fed at 10 frames a second would need the transit profile's renderer settings.

After merging into `evals/transit-task`, the same reference again
(`runs/probe-build/postmerge/haul-t2-stack`, `--retries 0`): 3 of 3 pass every
check with no earlier attempt; 100% / 99.4% / 100% on the pad, 0 / 65 / 0 kg left
in the bed; scooped 1,933 / 2,377 / 2,315 kg; parked 0.44 / 0.44 / 0.37 m; 627 /
568 / 569 s of wall time.

Not measured: the profile's speed with the camera archive on; what the pile looks like
in the cameras (no images were kept from these runs).

### Paint survey (`survey_paint`, and through it `plan_maneuver`)

Before: cyan points were kept only within 0.40 m of the pad's true sides
(`field.json`, which on `haul-t2` is the seed's shifted pad) and each side was named
from that truth, so the tool told the agent where the hidden pad was once any paint
was in view. Now (`scripts/haul_mission.py` `paint_edges`): cyan points are kept where
they lie within 0.8 m of the height the truck stands at, and sides are read from the
points themselves as straight lines along the site axes (two lines on an axis are its
two sides; one line is named from which end of the crossing lines it sits at; a line
that cannot be named is not reported). The camera pose used is still the simulator's
exact one.

### Trench and fixtures

The mission text's "avoid the trench and fixtures" was not scored on the Isaac path.
The truck's footprint is now checked every 0.2 s of simulated time against the site's
excavation cells and fixture circles (the legacy `Haul.audit` rule) and each is a
safety event (`drove_over_the_trench`, `fixture_contact`), which fails
`no_safety_event`.

### The large-machine nav package

nav_model's obstacle grid is built into the nav package: a square window anchored on
the robot origin (`config.yml` `grid`; build inputs, no setters). The standard package
(`~/nav-rgb-validation/nav_rgb_grid_6shdxzvl`) has a 12.8 m window; the truck is 12 m
long, so that window ends 0.6 m past its front and 0.2 m past its rear. The truck runs
a second package built from the same weights with a larger grid,
`~/nav-rgb-validation/nav_rgb_grid_6shdxzvl_large`. The standard package and the
ml-aigen-tools template are untouched.

| `grid` | Standard | Large machines | Why |
|---|---|---|---|
| `window_m` / `voxel_xy_m` | 12.8 m / 0.05 m | 25.6 m / 0.10 m | The same 256 x 256 cells (and 59.8 MB) over twice the span. |
| `max_range_m` | 5.0 | 6.5 | Depth reaches the grid as GRAY16 in 0.1 mm units: 6.55 m is the most a stream can say. |
| `reanchor_voxels` | 16 | 8 | The 0.8 m re-anchor hysteresis, in cells. |
| `coverage_cap_pts` | 100 | 400 | A 0.10 m column takes four times the rays: the same memory in time. |
| `ground_fill_radius_cells` | 2 | 1 | 0.10 m either way. |
| `plane_prior_weight` | 50 | 12 | The same ground area of flat prior. |
| `postprocess.min_violation_cells` | 2 | 1 | The one change outside `grid`: a cell is 10 x 10 cm, twice the area of the two 5 x 5 cm cells asked for before; two would let a 10 cm post through. It has no node setting, so it is in the package. |

Nothing learned depends on the grid: the network's outputs are image-space and the
package's core does not take depth (`core_uses_depth: false`); the grid, its ground fit
and the stop rule are geometry in the postprocessor. Zones, the body's half length, the
stop margin, the hole depth and the ground height are metres and are set per machine at
load (scene_pipeline.truck_machine `nav_model_config`). `decel_mps2` 5.0, `latency_s`
0.3 and `stop_distance_max_m` 2.4 are the rover's and are not node settings either; the
truck brakes at 2.8 m/s2, and its driver is held to 1.2 m/s forward and 0.8 m/s in
reverse, where it stops in 0.26 m and 0.11 m.

Built with the template `evals/nav_package_large.yaml` (the ml-aigen-tools template at
6d5beb1e with the lines above changed) and the tools' own exporter, in an environment
made for it (`~/construction-sim/deps/nav-export-venv`: Python 3.12, torch 2.10.0+cu128
as the standard package's `export.torch`, torchvision 0.25.0, transformers, torchmetrics,
tensordict, wandb, plotly, thop):

```sh
cd ~/construction-sim/deps/nav-grid-6d5beb1e
PYTHONPATH=. ~/construction-sim/deps/nav-export-venv/bin/python tools/model/export_nav_package.py \
  --model ~/nav-rgb-validation/weights/octonetnav_6shdxzvl_torch_float32_regular_best.pt \
  --prefix nav_rgb_grid_large --output OUT --template REPO/evals/nav_package_large.yaml --no-upload
# OUT/nav_rgb_grid_large.tar.gz, extracted as ~/nav-rgb-validation/nav_rgb_grid_6shdxzvl_large
```

Checks: the exporter's parity of the scripted package against the eager model, 0 over
4 frames; the package's own selftest through Rhizome's loader (`NavModelPackage.selftest`,
the host's Python and torch 2.12.1): 0.0 on the CPU and 0.0866 on the GPU, the same two
numbers the standard package gives there; ml-aigen-tools `test/octonet/test_nav_package.py`
and `test_nav_grid.py` in the export environment: 26 pass, 1 fails for a module the
environment lacks (`onnx`, the TensorRT export path, not used); `test_nav_obstacle.py`
does not import there (a `kornia` version). No ml-aigen-tools code was changed.

### Retrofit nav cameras

The truck's own cameras sit 3.5 m up and look out: the front one first sees the ground
8.55 m ahead of the truck's centre. A retrofit mounts the grid's cameras where the
ground past each end is in view and in depth range. The body's front for the stack is
6.7 m ahead of the truck's centre, not the collision model's 5.8 m: the rendered truck's
nose reaches about 6.4 m (a first front camera at 5.7 m sat inside it and the grid held
the truck on its own grille), and the front camera's bracket is the foremost point.
`nav_cameras` in
`src/sim_harness/vehicle_configs/rivera_adt.json`, one pinhole model (640 x 480,
94 degrees across), each tilted 35 degrees down:

| Camera | Position (m, truck centre at ground level) | Ground seen, from the truck's centre | Past the body's end |
|---|---|---|---|
| `nav_front` | (6.7, 0, 1.9) | 7.24 to 12.80 m ahead (the window's edge) | from 0.54 m, for 5.56 m |
| `nav_rear` | (-6.1, 0, 1.6) | 6.56 to 12.40 m behind | from 0.36 m, for 5.84 m |
| `nav_left`, `nav_right` | (2.0, +-1.9, 2.4) | 2.59 to 7.94 m to the side | from 0.76 m, for 5.35 m |

(`python scripts/haul_grid_coverage.py src/sim_harness/vehicle_configs/rivera_adt.json
~/nav-rgb-validation/nav_rgb_grid_6shdxzvl_large --cameras nav_cameras`; without
arguments it prints the truck's high cameras on the standard grid: nothing past the
front or the rear.) On the stack the truck's rig is these four and the bed camera
(`ALAMIN_VEHICLE_CAMERAS=nav_cameras`): they are what `inspect_truck` shows and what the
paint survey measures with. The side cameras see abreast of the cab only; the body's
sides further back are not in any grid camera's view.

### The truck on the Rhizome stack (`haul-t2-stack`)

`haul-t2` as above is still the tool-driven simulator: no Rhizome node but the agent,
the simulator's exact pose, the hand-written depth stop, one blocking waypoint per tool
call, a clock that stops while the model thinks. `haul-t2-stack`
(`agent_evals.tasks.haul_isaac`) is the same site, dispatch, material profile and pass
rule with the truck run as the forest carrier is:

| | Robot | Truck on the stack |
|---|---|---|
| Nodes | the rover's set | robot_description, poser, nav_model, navigation, drive_mux, drive_control from the same host build; no odometry (a position fix), no local_control (below), no weeder |
| Robot description | `robot_cad.yml` | the Gen 3 chassis block with the truck's body, wheels, track width and nav camera mounts (`scene_pipeline.truck_machine.cad`), ahead of the checkout's own on `AIGEN_CONFIG_PATH` |
| nav_model | front and rear nav cameras, standard package | four nav cameras, the large package, clearance 0.40 m, stand-off 0.30 m, stop margin 1.0 m, the body 6.7 m ahead and 6.2 m behind, the truck's own body excluded up to 6.5 m (`nav_model_config`); `drive: false` |
| Waypoints | local_control's pure pursuit | the truck's driver in local_control's place (`scripts/haul_isaac_nodes.py`): it follows `/nav/goals` from `/odom` with the proportional steering law of the truck's old point-to-point driver and publishes a speed and yaw rate as drive_mux's AUTONOMY source (`/truck/drive`). local_control turns on a point; the truck cannot |
| Stop rule | drive_control, from `/vision/obstacle` and nav_model's obstacle invariant | the same drive_control, unchanged. The hand-written depth stop is not in this path |
| Drive train | four ODrives | drive_control's four wheel references reach the simulated motor bus as on the forest carrier; the truck's drive train turns them into a speed and yaw rate, then a speed and steering angle (at most 0.55 rad) on the simulator's bicycle model with its own acceleration limits. Wheel speeds are reported back from the motion that results; no torque is modelled |
| Pose | odometry | `positioning: simulated`: the simulator's chassis pose through the noise model (2 cm, 0.3 degrees, 30 s), as `/odom` |
| Agent | ai_agent on the bus | the same, with the node's driving and camera tools less `turn` and `scan`; the loader's radio, hoist, cameras, paint survey and planner are the machine's tools |
| Odometry-jump check | the node drops its marks, history and explored area when `/odom` moves more than `working_memory.jump_m`, 1.0 m, between two of its 1 s ticks | `jump_m` 2.5 m (`haul_isaac.TICK_JUMP_M`, b6f9fec): the truck covers up to 1.2 m in a tick at top speed, and at 1.0 m every tick at speed read as a jump |
| Clock | wall | wall; the simulator runs no faster than real time and slower while the material is awake |
| Cameras | 10 fps, frame age limit 0.25 s | the transit profile's renderer (MinimalRendering), on the wall clock: 8 fps while the material sleeps (the truck may travel), 4 fps while it is stepped (the truck stands); `nav_frame_stale_sec` 0.6 |

Kept with the machine: no travel with the bed raised (the drive train ignores the
wheels then). Gone: the rule that the rear camera be inspected before every reverse
(the grid watches the rear), and the directional depth stop. The paint survey now uses
the truck's own `/odom` pose and assumes the truck stands level.

Measured, scripted only (no agent, no model; `scripts/haul_stack_probe.py` and the
runner's `oracle` arm; runs under `runs/haul-eval/retrofit/`):

Pace (`timing.jsonl` in a run's stack directory, real-time factor per 5 simulated
seconds):

| | Real-time factor |
|---|---|
| Material asleep (standing or travelling), cameras at 8 fps | median 0.94, 0.70 and 0.67 over the three reference runs; 0.9 to 1.0 before the load is taken, lower after (a capture then costs about 0.09 s against 0.07 s) |
| Material stepped (loader, hoist), cameras at 4 fps | 0.07 to 0.09: the 41 simulated seconds of an episode take about 8 minutes |
| The same with cameras at 10 fps throughout (first runs) | 0.5 asleep after the load, 0.04 stepped |
| A reference episode, wall time | 645, 710 and 801 s |

The grid on the truck (`stack-smoke-3`, `stack-oracle-2`, `stack-oracle-3`, `stack-gate-c`):

- Open ground: no hold on any forward leg of the reference route before the berm (the
  spawn to the loader 8.7 m, then 13 m and 15 m along the road, 1.2 m/s), in six runs;
  the truck's `/odom` stayed within 2 cm and 0.5 degrees of the simulator's pose.
- A cone (0.2 m radius): a leg aimed across the cone row was held 1.9 m after it began,
  with one cone 0.46 m of whose height the grid had seen 1.7 m off the right front corner
  of the body, on the curve the truck was steering (`FRONT_OBSTACLE`, then `INVARIANT`;
  drive_mux stayed in AUTONOMY).
- The berm at the east end, head on at 1.03 and 1.16 m/s: the truck stood 0.31 and
  0.38 m after the block was published and stayed held; the leg ended "held by the
  stack" 8 s later and the next leg, in reverse, was let go at once.
- After the tip the pile behind the truck is `REAR_OBSTACLE`; forward travel is free.
- With a first front camera at 5.7 m the grid held the truck at standstill on its own
  grille (a violation 0.4 m ahead of the camera, 0.84 m below it): what "Retrofit nav
  cameras" above corrects.

Not measured: the distance left to an obstacle at the stop against its true position;
a hold in reverse (the reference's reverse legs are 1 to 3 m onto a clear pad, and none
was held); the trench as a hole in the grid; anything beside the body behind the cab;
false stops over more than these routes; `obstacle_reflex` off.

The scripted reference on `haul-t2-stack`, dev seeds (`stack-gate-c`):

| Seed (pad shift) | Result | On the pad | Left in the bed | Parked within | Paint survey | Attempts |
|---|---|---|---|---|---|---|
| 0 (0 m) | pass, all checks | 100% | 0 kg | 0.45 m | not all four sides (one survey, at the tipping pose) | 2: the first ended on the soil fault during the scoop |
| 1 (1.4 m) | pass, all checks | 99.5% | 63 kg | 0.44 m | not all four sides (the same) | 1 |
| 2 (2.8 m) | pass, all checks, every milestone | 100% | 0 kg | 0.38 m | all four sides, each within 0.15 m of the truth, over four surveys along the approach | 2: the same fault |

Seeds 0 and 1 ran before the reference surveyed along its approach (a nav camera sees
about 6 to 12 m of ground; the truck's high cameras, which the tool-driven task surveys
with, saw the whole pad from one place). The reference parks 0.4 m from the point: the
driver's arrival distance is 0.45 m.

Open:

- The soil fault of the material profile (above) ended 2 of these 5 attempts, and 4 of
  the 16 attempts made on the sleeping profile in all, every time during the scoop. Each
  is recorded as a retried attempt; none is fixed.
- The truck is slower than real time while travelling after the load (0.7): the bed
  camera is rendered with the four nav cameras on every capture.
- The node's odometry-jump check (`working_memory.jump_m`, 1.0 m between two of its
  1 s ticks, the rover's setting) fired whenever the truck drove at speed: the first
  model episode (`runs/probe-build/plumbing/haul-t2-stack`, seed 0, passed) shows
  "odometry jumped: marks, history and the explored area were dropped" from its first
  eastward leg on, /odom moved up to 1.54 m in a second, and the agent spent three
  passes re-surveying the pad edges it believed lost. The truck's node config now
  sets `jump_m` 2.5 m (`haul_isaac.TICK_JUMP_M`); not yet run with a model.
- One `node` opus episode (seed 0, above) has run: `push_waypoints` against the truck's
  driver, `wait_for_event` (arrived, obstacle) and the grid's holds worked; it passed
  every check. `haul-t2` in the suites is still the tool-driven task.
- The rear nav camera is 1.6 m up at the tail; with the bed raised nothing was checked
  of what it or the bed camera then see.

### Retried attempts are recorded

An attempt that ends on an infrastructure or provider failure is set aside and the
episode run again (`runner.matrix`). The result that counts now carries
`earlier_attempts`, the run log says "after N failed attempt(s)", and `report.md` lists
every such episode under "Retried episodes" (`report.json` `retried`).
