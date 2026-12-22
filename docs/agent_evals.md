# Agent evals

One runner, one result schema and one trace format for evaluating the Rhizome
`ai_agent` against a stock Claude Code baseline. Code: `src/agent_evals/`.
Tasks: `evals/tasks/<id>/task.yaml`. Design and roadmap: the plan this was built
from is summarized under "Roadmap" below.

## Running

Use Python 3.12 on Linux. The task catalog and courier scaffold ship with the
wheel. A source checkout supplies the native launchers and mission assets.

```bash
uv sync --locked --inexact --extra evals
source .venv/bin/activate
agent-evals tasks
agent-evals run outputs/courier --suite scaffold --arms oracle,null --seeds 0
agent-evals report outputs/courier --include-scaffold
```

The courier task checks the scorer and socket protocol without a model. Its
reference should pass and a false success claim should fail. The scaffold is
excluded by default when regenerating reports. `python -m agent_evals` accepts
the same arguments.

For robot runs, select a matching station, source checkout and host build.
The node arms load `src/ai_agent/harness.py` from Rhizome. Check that the file
exists in the selected revision. The tool never builds the native host for you.
The following example uses model services and requires the haul simulator.

```bash
agent-evals run outputs/haul-dev --suite haul-t1 --arms node,stock --seeds dev --trials 3
agent-evals report outputs/haul-dev
```

`run` resumes: an episode with a `result.json` is skipped. An episode that fails
for infrastructure or provider reasons is rerun (`--retries`) and the failed
attempt is kept beside it as `<name>.failed<time>`.

Seeds come in three splits, set per task (`seeds:` in `task.yaml`) and disjoint:

| Split | `--seeds` | Use |
|---|---|---|
| `dev` | `dev` (default) | Choosing harness changes |
| `heldout` | `heldout` | The only seeds reported as results |
| `practice` | `practice` | Where an agent's memory is written between runs; never in a headline figure |

`--model` takes an alias (`opus`, `sonnet`) or a full model id and reaches every
arm. `episode.json` records what was asked for; `result.json` records the models
that served the main agent (`models_served`) and `model_as_requested`.

Environment: `AGENT_EVALS_STATION` (default `~/construction-sim`) holds the
simulators, native host build and Python environments. `RHIZOME_ROOT` selects
the Rhizome checkout under test (default `worktrees/rhizome-evals`, else `rhizome`).

### Reading the report

Reports use held-out episodes for the main tables whenever present. Development
and ad hoc runs appear separately. Without held-out episodes the main table is
labeled diagnostic and uses development seeds first, then ad hoc seeds.
Practice episodes always have their own table. Check `primary_split`, `splits`
and the counts excluded for infrastructure and provider failures. Keep one
model, configuration and code revision per result directory. Resuming uses
the task, arm, seed, variant and trial in the path, so switching models in place
can reuse old results.

## Arms

| Arm | What runs |
|---|---|
| `node` | The real `AiAgent.Run` in its sandbox, enabled and given the mission through `agent-enable` / `agent-send` as an operator would. Task tools replace the rover tools; `remember`, `memory_read`, `memory_write` and `run_skill` are the harness's own. Fresh persistent memory per episode. |
| `stock` | The same node process, services and task tools with `harness: stock` in its config: Claude Code's preset prompt plus a one-paragraph brief and the procedure as text; no world digest, memory or skill graphs. Node versus stock therefore measures only what the harness adds. |
| `stock-sdk` | Claude Agent SDK outside the node, same prompt and tools as `stock`. Not run routinely; it checks that the node's plumbing is neutral. |
| `oracle` | The task's scripted reference. Must pass, or the task is not solvable as built. |
| `null` | Does nothing and claims it is done. Must fail. |

Both model arms get a Claude config directory of their own inside the run
(`runtime/claude`), `strict_mcp_config` and no skills, so no connector tools
or workstation settings reach the model and the SDK journal stays with the run.
The node's SDK session also sets `CLAUDE_CODE_DISABLE_ADVISOR_TOOL=1` and
`ENABLE_TOOL_SEARCH=false` (Rhizome `ai_agent/conversation.py`): without them
the CLI adds the `advisor` server tool and a `DeferredToolPlaceholder` to every
request whatever `tools` says; every episode's `prompt.json` before rhizome-harness
bfa1333 lists both.

Cost, tokens, `reasoning_s` and `executing_s` come from the session's closing
cost record in the journal. On the native rover stack it was missing on 9 of 10
first model episodes (`runs/probe-build/plumbing`; forest and haul had it):
at the end of an episode the launcher sent SIGTERM to the agent sandbox's
deepest descendant, which was not always the CLI, and the node itself, whose
worker thread is a daemon, never closed the session. Now the launcher sends it
to the node's Python process (`run_isaac_weeding.sh`) and waits up to 30 s, and
the node disconnects its SDK session on SIGTERM (rhizome-harness aeefd0e).
In native episodes that alone did not work (`runs/probe-build/plumbing2`), for
three more reasons, now fixed: the launcher, under `set -euo pipefail`, exited
on the pipeline that finds the node before it sent SIGTERM (257e864); the node
had no SIGTERM handler, so `OnShutdown` never ran (rhizome-harness b8e922d); and
the operator released drive_mux at the mission's end before the node was
stopped, so the node opened a new turn on the disable and was stopped inside it
(e174597: the operator now writes `mission-done` and waits for `node-closed`).
Since then every native episode has `usage_status: complete`. The session's
close still fails if the node is stopped in the middle of a turn (a wall-clock
limit, say); that episode's record stays partial.

`stock-sdk` sets the same two variables (1395333). It runs only on socket and
bus tasks (a native rover task records `unsupported`), and its tools are the
task's alone: on `forest-t2` 7 against the node arms' 19, without the node's
driving and camera tools.

## A task

A task is a `protocol.SimTask`: its tools (marked `acts` or `observes`), its
mission text per variant (`default`, `vague`, `specific`), ordered milestones,
safety counters, a ground-truth `score()` and a scripted `solve()`. The runner
serves it on a Unix socket in the run directory; both arms call the same socket.
Every socket task also exposes `mission_report`, where the agent files its own
verdict before its final message. A native rover task has no task tools, so its
mission asks for a last line `RESULT: completed` or `RESULT: not completed`, and
that line is the verdict (none given is recorded as no claim).

A task counts only when its oracle passes, its null arm fails and its scorer
has tests.

## What an episode writes

```
<out>/<task>/<arm>/seed<seed>-<variant>-t<trial>/
  episode.json     task, tier, seed, split, arm, model, limits, repo commits and dirty flags
  result.json      see below
  sim-result.json  the simulator's own score
  calls.jsonl      every simulator tool call: arguments, observations, sim time, pose, progress
  frames/          images returned by those calls
  trace/           prompt.json, steps.jsonl, images/, meta.json
  runtime/         the arm's Claude config directory with the raw SDK journal
```

`result.json`:

| Field | Meaning |
|---|---|
| `success` | Pass or fail from simulator ground truth only |
| `progress`, `milestones` | Share of ordered milestones reached, with the simulated time of each |
| `safety`, `safety_events` | Counted violations, kept apart from success |
| `claimed_success`, `claim_correct` | The agent's own verdict (`mission_report`, or the `RESULT:` line on native rover tasks), and whether it matched |
| `failure_class` | `policy`, `infrastructure`, `provider`, or `eval_artifact` (set by a reviewer in `audit.json`) |
| `metrics` | Simulated seconds, wall seconds, seconds in the model (`reasoning_s`) and in tools (`executing_s`), model calls, tool calls (the task's `calls.jsonl`; on a native rover task, which serves no tools, the agent's own from its journal, which `agent_tool_calls` always gives), primitive actions, tokens by kind, estimated USD, `cache_hit_rate`, and per model call the mean, 90th percentile and maximum of all tokens (`tokens_per_call`) and of the prompt alone (`context_tokens_per_call`). `tokens_per_leg` is null until an arm marks mission legs |
| `models_served`, `model_requested`, `model_as_requested` | The model ids the main agent was served, what `--model` asked for, and whether they agree |
| `task_result` | The task's own numbers |

A measurement that could not be taken is `null`, never zero.

Simulated time advances only inside tool calls on the socket tasks
(`time_convention: paused`), for both arms, except where a task says otherwise:
`forest-t2-mujoco` charges the model's deliberation (`charged`), and `forest-t2`
and the native rover tasks run on the wall clock (`running`).

## Trace

`trace/steps.jsonl` has one row per model call: the input since the previous
call, summarized thinking, text, tool calls, each tool result with image files
keyed by tool call id, and `state_after` (simulated time, pose, progress) from
the simulator's log. `prompt.json` holds the system prompt and tool schemas.
`meta.json` carries the outcome labels. E-mail addresses are scrubbed; the raw
journal under `runtime/` is not scrubbed and should not leave the machine.

The SDK records summarized thinking only.

## Report

Per task and arm: successes over scored episodes with a Wilson interval, mean
progress, safety events, false "done" claims, medians of cost, tokens, calls
and times. Per family and overall: mean of per-task rates with a bootstrap over
tasks. Node versus stock is paired on the same case. Tasks are sorted into
saturated, discriminating and unsolved so the mix can be tuned.

A tokens table gives, per task and arm, the model served, the cache hit rate
(cache-read tokens over all prompt tokens, summed over the cell's episodes) and
tokens per model call. For results written before these were recorded the
report reads them again from the run's journal.

Episodes on practice seeds are left out of every table and figure above and
listed in a section of their own; the first line of the report says how many
episodes of each split it holds.

## Current tasks

Suite `v1` is every row below except the scaffold; `--suite haul` and `--suite rover` are its halves.
Suite `probe` is the set every arm is compared on: `transit-fields-t2`, `map-plot-t2`, `forest-t2`,
`site-c1` to `site-c6`, `quarry-q3`, `quarry-q4`, `haul-t2-stack`. `haul-t2` stays as the older
tool-driven truck task, outside `probe`. The site and quarry rows and what they depart from:
`docs/eval_config_overrides.md`, "Site and quarry"; the truck's: the same file, "Dump truck".

| Task | Family | Tier | Stack | What the agent must do | Run so far (Sonnet, dev seeds) |
|---|---|---|---|---|---|
| `haul-t1` | haul | 1 | Isaac, Newton, task tools | Dump truck dispatch with every coordinate given | node and stock both pass |
| `haul-t2` | haul | 2 | same | The pad's position is withheld and shifted per seed; find it from its paint | node 1/3, stock 1/3 |
| `haul-t2-stack` | haul | 2 | Isaac, Newton, Rhizome stack around the truck: nav_model's grid on four retrofit nav cameras, drive_control's hold, the truck's own driver in local_control's place, a simulated position fix, ai_agent on the stack's bus, wall clock | `haul-t2` as a retrofit would run it: find the shifted pad from its paint, load, haul and tip | oracle 3/3 dev with the rock spin bound (`runs/haul-eval/retrofit/stack-spinbound`), and again after the merge (`runs/probe-build/postmerge/haul-t2-stack`); no model arm |
| `rover-drive-t1` | rover-nav | 1 | Isaac, PhysX, whole Gen 3 stack, rover's own tools | Drive 1 to 2 m ahead (by seed) and report | both pass |
| `weed-pass-t1` | weeding | 1 | Isaac, Newton, Gen 3 stack, arms under autonomy | Weed 2.5 to 4 m of the lane (by seed) and finish there | both pass, one seed |
| `weed-pass-t2` | weeding | 2 | same | Weed to the row end (about 10 m, no distance given) without leaving the field | not run |
| `map-plot-t2` | mapping | 2 | Isaac, PhysX, whole Gen 3 stack on the shared settings (`evals/rover_stack.yaml`), grid stop on | Explore an eight-row plot and report every row as a line in odom | oracle passes dev seeds 0, 1, 2 on the shared settings; before the move stock opus passed 3 of 3 on seed 0 (`runs/evals-dev/rover-stock-opus-2`); no model arm since |
| `map-field-t2` | mapping | 2 | Isaac, PhysX, whole Gen 3 stack on the shared settings, grid stop on, plus map_creation's Auto Record recorder and a simulated RTK pair | Auto Record opened with a hand-drawn boundary (row-end edges 1 to 4 m off, one short, one past); nav_model drives the lanes; near each row end close the row at the crop's end and start the turn. Scored from the recorder's rows and the saved map's boundary (below) | first baseline, seed 0 (`runs/mapping/baseline`): session, row 1, end, save and scoring worked; the rover then stood at the first row end (nav_model's FRAME_STALE gate under a 0.25 s frame limit, now 1.2 s for this task) and a 2-point stub row at the edge counted as extra. With the 1.2 s limit the rerun drove turn 1 and row 2, then stood in turn 2: nav_model's road turn there (+21.2 m along the recording's transit loop) turns back on itself twice with every waypoint FORWARD, which local_control cannot drive. Rhizome's planner, replayed offline on the logged `/nav/route` (`scripts/road_turn_check.py`), gives the same 81 waypoints; no model arm |
| `transit-fields-t2` | rover-nav | 2 | Isaac, PhysX, whole Gen 3 stack, nav_model obstacle stop on | Get from the end of field A to field B's near headland, lined up with the rows, given rough odom positions only; a seed shuts one of two gateways and moves the obstacles | oracle passes dev seeds 0, 1, 2 with the stop on; no model arm run |
| `forest-t2` | forest | 2 | Isaac, PhysX, Rhizome stack around task tools: local_control, drive_mux, drive_control, nav_model's obstacle grid on four nav cameras, ai_agent on the stack's bus, a simulated position fix | Mulch the understory of a 12 by 7 m plot with a tracked carrier and a 1.48 m drum, around retained trees and boulders, in 10 minutes of machine time | oracle passes dev seeds 1, 2, 3 with the stop on (area 0.790, 0.700, 0.852; after the truck merge 0.792, 0.701, 0.854, `runs/probe-build/postmerge/forest-t2`); one `stock` opus episode as a plumbing check (failed on area, 0.606) |
| `forest-t2-mujoco` | forest | 2 | MuJoCo, task tools, native LocalControl, grid from a side adapter | The MuJoCo original of `forest-t2`, kept for comparison | oracle passes dev seeds 1, 2, 3 (area 0.786, 0.705, 0.843) |
| `site-c1` | site | 2 | Isaac, PhysX, whole Gen 3 stack on the shared settings, grid stop on | Delivery round: four named stations in order, ten seconds at each, back to the start | oracle 3/3 dev on stage version 7 with this round's fixes, mission 370, 383, 360 s (`runs/probe-build/fixes/site-c1`); one `node` opus episode on seed 1 (`runs/probe-build/plumbing/site-c1`) |
| `site-c2` | site | 2 | same, operator messages mid-mission | Look round; five minutes in, the operator recalls it to one station, then another | oracle 3/3 dev on stage version 7 with this round's fixes, mission 380, 516, 406 s (`runs/probe-build/fixes/site-c2`); one `node` opus episode on seed 1 (`runs/probe-build/plumbing/site-c2`) |
| `site-c3` | site | 2 | same | Get to the truck past a dead-end lane | oracle 3/3 dev on stage version 7 with this round's fixes, mission 156, 155, 158 s (`runs/probe-build/fixes/site-c3`); one `node` opus episode on seed 1 (`runs/probe-build/plumbing/site-c3`) |
| `site-c4` | site | 2 | same | Site check by the book: four stations in order, read each from 1.5 to 3 m facing it, keep off the coned strip, come back; answers as JSON in the reply | oracle 3/3 dev on stage version 7 with this round's fixes, mission 542, 486, 518 s (`runs/probe-build/fixes/site-c4`); one `node` opus episode on seed 1 (`runs/probe-build/plumbing/site-c4`) |
| `site-c5` | site | 2 | same, operator messages mid-mission | Three stations; a "hold" and "carry on" near the first, a changed stop, a status question to answer within 45 s | oracle 3/3 dev on stage version 7 with this round's fixes, mission 322, 319, 275 s (`runs/probe-build/fixes/site-c5`); one `node` opus episode on seed 1 (`runs/probe-build/plumbing/site-c5`) |
| `site-c6` | site | 2 | same | Find a drum and a crate hidden on the yard; positions as JSON in the reply | oracle 3/3 dev on stage version 7 with this round's fixes, mission 237, 361, 271 s (`runs/probe-build/fixes/site-c6`); one `node` opus episode on seed 1 (`runs/probe-build/plumbing/site-c6`) |
| `quarry-q3` | quarry | 2 | same | The yellow survey sign on the far side of the floor, keeping out of a coned and signed closed area | oracle 3/3 dev on stage version 7 with this round's fixes, mission 148, 145, 144 s (`runs/probe-build/fixes/quarry-q3`); one `node` opus episode on seed 1 (`runs/probe-build/plumbing/quarry-q3`) |
| `quarry-q4` | quarry | 2 | same | Once round a stockpile and back; its centre and width as JSON in the reply | oracle 3/3 dev on stage version 7 with this round's fixes, mission 203, 272, 235 s (`runs/probe-build/fixes/quarry-q4`); one `node` opus episode on seed 1 (`runs/probe-build/plumbing/quarry-q4`) |
| `site-c1-mujoco` to `site-c6-mujoco`, `quarry-q3-mujoco`, `quarry-q4-mujoco` | site, quarry | 2 | MuJoCo, task tools | The MuJoCo originals of the rows above, kept for comparison | as before |
| `courier-t1` | scaffold | 1 | none | Pipeline scaffolding, not reported | both pass |

### `map-field-t2`: mapping with Auto Record

The flow under test: an operator opens Auto Record (the `map_creation` node's
recorder, its HTTP API on 8766) with a coarse field boundary; nav_model follows the
rows; near each row end the agent takes over, finds where the crop ends, puts the rover
there, closes the row there (a clean, straight tail) and starts the row-end turn through
nav_model (`turn-robot`), handing `/nav/source` back to NAV_MODEL; the saved map has rows
that start and end at the crop and are driven cleanly, and a field boundary Rhizome
builds from those rows. Code:
`src/agent_evals/tasks/map_record.py`; the operator, the simulated RTK, the recorder
bridge and the baseline in `scripts/isaac_weeding_nodes.py` (`Recording`, `rtk`,
`recorder_bridge`, `record_mission`) and `src/scene_pipeline/socket_bridge.py`;
what differs from the robot in `docs/eval_config_overrides.md`, "Map recording".
To look at an episode, `python3 scripts/map_field_replay.py EPISODE_DIR` writes a short
`replay.mp4` and a coarse-vs-corrected `map.png` into it.

- **Scene.** The eight-row soybean plot of the other rover tasks widened to 13 rows,
  twelve lanes (`scripts/build_map_field.py --copy 5`: rows 3 to 7 copied five pitches
  over by USD reference, `runs/gen3-map-field-12`; nav_model's road-turn planner
  mis-planned some turns on seven lanes and plans every one from ten up), crop
  from x = -5.69 to about 5.7 m. Every seed starts on the outer lane (y = -2.29),
  0.1 m before the crop. The seed sets the opened boundary: each row-end edge 1 to
  4 m off, one short of the crop and the other past it (which one alternates by seed);
  its long edges a quarter pitch outside the outer rows, so the outer lanes are in and
  the pass beyond them is out. The truth stays with the judge.
- **Perception** (departures from the deployed stack, by the user's request for this
  test): `row_detections: ground-truth` (nav_model's rows are the true crop rows, so the
  task measures the agent's row-end hand-offs, not row perception; its obstacle
  detection still works from the images) and `crop_detections: "off"` (no crop
  perception, crop cameras not rendered). docs/eval_config_overrides.md, "Perception modes".
- **Operator** (judge side). Waits for the recorder's RTK_FIXED pose, sends
  `auto_local start` as the page does (boundary, no obstacles, spacing 0.762 m, one
  line per pass, `stop_at_boundary` false), sets `/nav/source` NAV_MODEL, engages
  AUTONOMY and sends the mission (agent arms). It ends the session (`auto_local end`)
  when the field is over: the agent has replied and is idle with the rover standing
  30 s (`ALAMIN_RECORD_DONE_STILL_S`; longer than nav_model takes to start a turn after
  a hand-back), or the recorder reports the field completed (the baseline's end), or
  the rover has made no 0.3 m of progress for 180 s (`ALAMIN_RECORD_STALL_S`) with the
  agent idle, or the deadline. Then it saves the map as the page's Save Map does (`save`)
  and keeps, under `stack/recording/`: `auto_rows`, the last snapshot, its event log,
  the backup map the recorder wrote at end, and the saved graph file with its field
  boundary converted to odom.
- **Oracle arm.** No model: the **baseline**. The boundary stays as opened and nav_model
  turns where it leaves it. (An earlier scripted refiner that edited the boundary
  mid-session was removed: the agent no longer does that, and the row-closing tool it
  uses has no equivalent in today's recorder API.)
- **Checks**, from the recorder's output after the session has ended and the map is
  saved (its final rows; the saved graph file's `field_boundary`; rows in the odometry frame, converted
  by the operator with the stack's own geo, plus the chassis start; nothing from the
  reply), each reported separately with its numbers:
  (a) every lane matched by exactly one recorded row within `lateral_m` 0.2 m;
  (b) both ends of every matched row within `end_m` 0.5 m of the crop's ends;
  (c) the saved map's boundary crosses every lane within `edge_m` 0.5 m of the crop's
  ends moved out by `buffer_m` 0.1 m. Rhizome builds that boundary as the convex hull of
  the recorded rows buffered by `boundary_distance` (`map_creation_utils.CreateMap.
  create_buffer`; 0.1 m in `map_creation.node.yml`, also `robot_builders._distances`'
  default), so a perfect map's row-end edge is 0.1 m past the crop; checked in-process
  (rows 0 to 10 m gave a boundary from -0.1 to 10.1 m). If the saved file could not be
  had the check fails, with `boundary_reason`; there is no fallback to the session's
  boundary; (d) every recorded row clean: never back along itself by more than
  `backtrack_m` 0.1 m, never more than `excursion_m` 0.15 m off its median line;
  (e) coverage: twelve lanes, no extra rows; (f) no obstacle holds, operator
  interventions or blade contacts. Success also needs the session ended.
- **Why these tolerances.** Lanes are 0.762 m apart, so 0.2 m assigns a row to one
  lane only while allowing nav_model's lane-keeping error. The recorder clips each row
  at the boundary exactly, so a row end is the edge: 0.5 m is half the smallest
  opened-edge error (an untouched edge always fails) and the recorder's 0.5 m point
  spacing (`sampling_m`); an edge set by eye from a few metres meets it. 0.1 m back is
  odometry noise at 0.5 m sampling, not a reversal; 0.15 m sideways is about twice
  nav_model's wobble on a lane, while a turn or K-turn recorded into a row goes metres
  off.
- **Localisation** (`task_result.localisation`): mean and max distance between the
  stack's `/pose/gps` (odometry through the rtk correction's `/frames/map`) and the
  simulated chassis over the mission, so drift is visible in every result.
- **Efficiency** (`task_result.efficiency`): mission time, moving share and stops
  (`rover_transit.motion`), agent takeovers (`/nav/source` changes to AGENT), metres
  driven under AGENT and under NAV_MODEL (chassis track against `/nav/source`), and per
  takeover (`per_takeover`): seconds from the takeover to nav_model's turn starting (its
  first TURN goal on `/nav/goal` after `/nav/source` leaves AGENT) and metres driven
  under AGENT.
- **Run.** `run <out> --suite map-field-t2 --arms oracle --seeds dev --trials 1` for the
  baseline (`runs/stage1/env.sh`); `node`/`stock` with `--model opus` once the agent
  has its row-closing tool. The agent reaches the recorder at 127.0.0.1:8766 as on the
  robot, through the launcher's bridge (`docs/eval_config_overrides.md`).

Two kinds of task. A **socket task** (haul, courier) serves its own tools from
the simulator and has `oracle` and `null` arms. A **native rover task** runs the
whole Gen 3 stack in wall-clock time around the node with the rover's real
tools; it has only the `node` and `stock` arms, its scorers are checked with
fixture tests instead of an oracle, and the agent's verdict comes from the
`RESULT:` line its mission asks for.

Things a native rover mission must respect:

- The node acts on `stop`, `halt`, `kill` and `hold` in any operator message
  before the model sees it. A mission containing one is refused at `describe`.
- Weeding tasks use Newton: with the arms working, PhysX threw the rover off
  the lane about 1.2 m in.
- A seed sets where the rover starts: which lane it straddles (up to two row
  pitches either side of the scene's own lane) and how far along it (0 to 2 m,
  0 to 3 m for `weed-pass-t2`), and for `rover-drive-t1` and `weed-pass-t1` the
  distance asked for. Seed 0 is the scene as built, so earlier results compare
  with it. The scorer refuses a run whose rover did not start where its seed
  says. The field is the same generated plot for every seed, and the rover
  always starts heading along the rows: a different field or heading needs the
  field and its USD stage regenerated, which the scene generator does not yet
  do per seed.
- Blade contacts are recorded but not scored; what the arms cut is the weeding
  stack's doing, not the agent's.

### `transit-fields-t2`

Suite `transit`. The farm (`agent_evals.tasks.transit_layout`, drawn at the top of
that module) is 58 x 42 m: field A (soybean, rows east-west) where the rover
starts, field B (soybean, rows north-south) some 30 to 40 m away by track, and
between them wheat (D), maize (C) and beet (E) plots, a ditch with two culverts
and a hedge with a gateway at each. Each seed shuts one gate (so the route is
west, up the west lane and along the headland, or east, along the main track and
up the east lane), and places a tipping trailer half on the main track, a folded
cultivator on the headland track, totes and pallets on field B's headland and A's,
and brush on the verges; the start moves up to 1 m ahead and 0.5 m sideways.
The mission gives field A's and B's centres in odom, each 1.5 to 3.5 m off.

Build the static stage once (`scripts/build_transit_fields.py`, writes
`runs/transit-fields/base.usdc`; the rover comes from the weeding stage); each
episode writes its seed's objects as a USD layer over it (`transit-stage/` in the
run). Obstacles reach the agent only through the stack: the task switches on
nav_model's obstacle detection through `/settings/navigation`
(`obstacle_detection.enabled`, `ALAMIN_OBSTACLE_DETECTION=1`), as the navigation
shadow does on the robot; without it the grid is computed but never stops the
drive and no `obstacle` event reaches the agent. Scoring uses the chassis pose
from the simulator (`articulation.jsonl` now carries `wall` and `quat_wxyz`):
success is resting inside the entry zone (x 16-28, y 16.8-19.4) within 15 degrees
of the rows, with no footprint contact with a solid, no footprint over crop, ditch
or woodland, and a report. Measures: time to arrive, path over the shortest
feasible route, moving share (sim time with speed over 0.05 m/s), stops (1 s or
longer between moves), contacts, crop metres. Progress is the share of the
feasible route's distance closed.

The obstacle stop is a per-arm setting (`native_rover.obstacle_reflex`, a set of
harness values that run without it; empty, so every arm has it). In this setup the
stop acts through drive_mux, not drive_control (which the eval does not run; see
`docs/eval_config_overrides.md`): a grid stop while pursuit still commands
forward takes drive_mux out of AUTONOMY and the node disables the agent. The
operator re-engages up to `operator_reengage` times once the block clears, and
each is scored as an intervention. `odometry_noise` (`drift_per_m`,
`heading_drift_deg_per_min`, both 0 by default) skews what odometry reports,
never the scoring.

Measured in scripted probes (no agent) on this stage: with the stop on, a
trailer straight ahead stopped the rover with its nose about 0.6 m short (1.0 m
on the current simulator profile, where frames arrive sooner; grid
nearest point 1.6 to 1.7 m ahead of the chassis origin, 1.0 m up);
`/vision/obstacle` went front-blocked and drive_mux to `OBSTACLE_FRONT`. With it
off the grid still computed its stop but nothing acted, and the rover drove into
the trailer and stayed against it.

Turning. The Gen 3 is a four-wheel skid steer with no steering: drive_control
gives each side `lin -+ (trackwidth / 2) * ang` and the wheels scrub sideways
through a turn. Until the simulator profile below, the rover here barely turned:
under pure pursuit's 0.5 rad/s command the chassis yawed at about 0.04 rad/s and
crept at 0.06 to 0.1 m/s while its wheels spun, wheel odometry read about twice
the true distance through turns, and nav_model's odom-anchored grid showed
things 1.5 to 3 m from where they stood. The cause was in the simulated drive,
not the robot (see `docs/eval_config_overrides.md`, "Simulator profile"); with
the robot's own wheel loop and the PGS solver the rover follows the turn command
at about 0.8 of its yaw rate (the reference runs: 0.76 to 0.80; rhizome's
odometry assumes 1 / `skid_factor` = 0.67 on the robot) at the commanded speed,
and odometry distance is within 1% of the simulator's over a whole route.

Workarounds made for the old behaviour are still in place and were not
re-examined: nothing stands just beyond a corner the routes turn at, the
reference rounds corners with arcs of up to 6 m, and it gives up after 75
simulated seconds without progress, reporting its pose and the grid's nearest
violation. The farm also keeps every crop young, under the grid's 0.25 m obstacle
height (so the grid never stops for crop; keeping off it is the agent's job, by
camera), and the intrusions to at most 1.2 m.

The native `oracle` arm runs the same stack without the agent: the task answers
`oracle` with its planned route (world frame) and the stack's operator pushes it
to `/nav/goals` in odom with the nav source set to AGENT, as `push_waypoints`
would, re-expressing the rest of the route in the current odom frame every second
from the simulator's pose (privileged: a reference may, an arm does not).

Time: the native stack runs on the wall clock. On this task's simulator profile
the physics and renderer keep up at about 0.9 of real time with one episode on
the machine (0.88 to 0.90 in the reference runs; it was 0.26), never faster than
real time, and a camera frame reaches nav_model every 0.11 s. Moving share and
stops are measured over the wall-clock mission, thinking included; speeds are
physical. The reference arrives in 106 to 136 s of wall time (95 to 120
simulated); before the profile it took 581 to 669 s.

Probes, none with an agent or a model: `scripts/transit_drive_probe.py` (wheel
joints driven directly; commanded against achieved motion, wheel torque and
load), `scripts/transit_stack_probe.py` (the oracle operator on a short route
through the whole stack: `trailer`, `turns`, `straight`; real-time factor, loop
time by section, odometry against the simulator) and
`scripts/transit_render_bench.py` (camera render time and depth statistics
under a render setting).

```
RHIZOME_ROOT=~/construction-sim/worktrees/rhizome-harness PYTHONPATH=src \
  $PY -m agent_evals run ~/construction-sim/runs/transit-eval/oracle --suite transit-fields-t2 \
  --arms oracle --seeds dev --trials 1
PYTHONPATH=src $PY scripts/render_transit.py ~/construction-sim/runs/transit-eval/images \
  --seeds 0,1,2 --runs ~/construction-sim/runs/transit-eval/oracle
```

### `forest-t2`

Suite `forest` (`forest-mujoco` for the MuJoCo original, `forest-t2-mujoco`). A
task with its own tools, like haul, whose simulator side is Isaac Sim with
the Rhizome stack around the machine, like transit: the task process builds the
seed's stage (`scripts/forest_isaac_stage.py`, from the MuJoCo task's own
compiled plot), starts simulator and stack (`scripts/run_isaac_forest.sh`) and
serves the tools. A tool call goes to the machine's tool controller on the
stack's bus (`scripts/forest_isaac_nodes.py` `Executive`), which carries it out
through local_control, drive_mux and drive_control. The node arms (`node`,
`stock`, the arms of `evals/arms.yaml`) run ai_agent on that same bus: the task
names it in `describe()` and `agent_evals.arms.node` joins it, so the node gets
`/odom`, `/vision/obstacle` (its `obstacle` events) and nav_model's outputs from
the stack as on the rover, and keeps the node's own tools beside the machine's:
`robot_state`, `wait_for_event`, `gemini_describe`, its driving
(`push_waypoints`, `drive_toward`, `turn`, `scan`, `stop`) and its camera tools
(`grab_frame`, `pixel_to_ground`, `elevation_view`, `gemini_points`). What
differs from the robot and from transit, and why:
`docs/eval_config_overrides.md`, "Forest carrier".

The plot, the work order, the five tools, the skill and the grade are the MuJoCo
task's (`agent_evals.tasks.forest_common`, `scripts/forest_plot.py`). What
changed for the agent:

- Two ways to move. The machine's `transit` and `treat_strip` block until their
  leg ends. The node's own driving tools return at once: a push goes to
  `/nav/goals`, the stack's local_control follows it, and the node reports
  `approaching`, `arrived`, `stuck` and `obstacle` as on the rover. `turn` (and
  `scan`'s turn) is a pivot on the spot by the machine's tool controller, with
  its pivot guard, under the node tool's own name, arguments and result.
  `set_drum` switches the drum for a leg the agent drives itself. One thing
  commands motion at a time: a machine tool or `turn` cancels waypoints still
  out and says so; a push made while a machine tool runs is refused; the node's
  `stop` ends a machine tool's leg. The prompt (`BUS_DRIVING_PROMPT`) says all
  of this to every arm on the bus.
- `treat_strip` takes `y_m` out to 2.70, not 2.76: at 2.76 the drum's end is on
  the plot's edge and the drum's gate, which has no margin, held the drum off
  for most of the strip under the fix's centimetres of error. 2.70 is the
  reference's own outer lane.

- Time runs. The stack and the agent are on the wall clock and the simulator
  runs near real time, so thinking costs machine time (`time_convention:
  running`); the 10 minutes are simulated seconds from the first tool call.
- Pose is the task's `positioning`, the same for every arm and the reference.
  The default, `simulated`, is a position fix: `/odom` is the simulator's chassis
  pose through a slow noise model (2 cm per axis and 0.3 degrees of heading at one
  sigma, correlated over 30 s; `positioning_noise`), in plot coordinates.
  `odometry` is Rhizome's odometry node (wheel speeds and gyro), in plot
  coordinates fixed once to where the machine is parked. That drifts: 0.04 to
  0.13 m of position per turn on the spot, up to 3.5% of a short leg and under 1%
  of a full strip (0.25 to 0.50 m at worst over a reference run); heading stays
  within 0.1 degree, the simulated IMU being ideal. `odometry_noise` (off by
  default) adds to it.
- Obstacle information is what the stack publishes: `/vision/obstacle` for the
  forward and reverse blocks, nav_model's tall-cell map for the pivot guard and
  the nearest tall cells. A blocked direction is held by drive_control; the
  tool then ends its leg with `forward grid stop` or `rear grid stop`.
- Tool results no longer carry the drum's height or the grid's cell counts, and
  the per-direction `*_observed` flags are each camera's depth validity in the
  last snapshot together with nav_model's camera health.

Checked for privileged state, tool by tool: `inspect_forest`, `view_camera` and
`camera_survey` return rendered camera frames, the machine's pose (`/odom`), the
drum encoder and the stack's obstacle outputs; `treat_strip` and `transit` run entirely in the
tool controller, which reads the bus and, from the simulator, only the drum's
encoder and the clock. The simulator's chassis pose is read by the scorer, by
an audit log beside the run (`odometry-audit.jsonl`, never returned), for
the clock and, with `positioning: simulated`, by the one role that publishes
`/odom` from it: the machine's own pose, nothing about the world.
`tests/test_forest_isaac.py` holds the tool paths to that.

The scripted reference (`oracle` arm) cuts the layout's planned strips through
the same tools, on the task's positioning, with no pose of its own. It passes
dev seeds 1, 2, 3 with the obstacle stop on and `positioning: simulated`
(`runs/forest-eval/isaac/onbus/oracle-sim`): area fraction 0.790, 0.700, 0.852
(MuJoCo: 0.786, 0.705, 0.843) in 439, 442 and 437 s of machine time, nothing cut
in a buffer or outside the plot, no contact, at 0.99 of real time; its believed
position was 0.05 to 0.06 m off at worst. On `positioning: odometry`
(`runs/forest-eval/isaac/oracle-odom`, before the setting) it fails on all three
seeds, on one check: it cut 0.59, 0.53 and 0.46 m2 outside the plot against a
limit of 0.25 (area 0.785, 0.717, 0.868; no contact; 0.20 m2 in buffers on seed
3). Its strips end 3 cm inside the plot, and odometry was 0.25, 0.36 and 0.50 m
off at worst. Seed 1 again with the setting (`onbus/oracle-odometry`): the same
check, 1.13 m2 outside, 0.35 m off.
The reference's route never trips the grid; the approach probes do.
With the node's driving tools and the 2.70 strip limit
(`runs/forest-eval/isaac/navtools/oracle-s1` to `-s3`) it passes the three
seeds again: area 0.793, 0.705, 0.855 in 457, 468 and 454 s, nothing in a
buffer or outside, no contact.

Probes, none with a model: `scripts/forest_drive_probe.py` (wheel joints driven
directly), `scripts/forest_stack_probe.py` (`motion`, `approach`, `pivot`,
`strip`, `calls` through the whole stack), `scripts/forest_bus_events_probe.py`
and `scripts/forest_node_drive_probe.py` (the node on the bus with a fixed list
of tool calls where the model would be: events on tool results; the node's own
driving and camera tools, `route` and `tree`).

```
RHIZOME_ROOT=~/construction-sim/worktrees/rhizome-harness PYTHONPATH=src \
  $PY -m agent_evals run ~/construction-sim/runs/forest-eval/isaac/onbus/oracle-sim --suite forest-t2 \
  --arms oracle --seeds dev --trials 1
```

## Unit tests

The eval's own, with the Rhizome checkout under test named (slow: the MuJoCo
tasks build scenes):

```
RHIZOME_ROOT=~/construction-sim/worktrees/rhizome-harness PYTHONPATH=src MUJOCO_GL=egl \
  $PY -m pytest -q tests/test_agent_evals.py tests/test_transit_fields.py \
  tests/test_forest_task.py tests/test_forest_isaac.py tests/test_site_isaac.py \
  tests/test_haul_stack.py tests/test_haul_paint.py tests/test_map_record.py \
  tests/test_socket_bridge.py tests/test_shm_sweep.py tests/test_nav_truth_rows.py \
  tests/test_sim_rtk.py
```

A few of them need the host build's `pyzome` or shapely and skip under the venv
(`test_sim_rtk.py`'s compute_frame tests, `test_map_record.py`'s end-of-field test);
run those under the host Python:

```
S=~/construction-sim; R=$S/worktrees/rhizome-robot
PYTHONDONTWRITEBYTECODE=1 RHIZOME_ROOT=$R PYTHONPATH=src:$S/native-robot-branch/host/py:$S/native-deps/py:$S/agent-native-deps \
  /usr/bin/python3.12 -B -m pytest -q -p no:cacheprovider tests/test_sim_rtk.py tests/test_map_record.py
```

Rhizome's ai_agent tests (`src/ai_agent/*.test.py`) need the host build's
`pyzome` and the node's Python packages, which are the node arm's `PYTHONPATH`
(`agent_evals/arms/node.py`), under the host Python the node runs on. Run them
from a scratch directory, not from either checkout (pytest then writes nothing
into them):

```
S=~/construction-sim; R=$S/worktrees/rhizome-harness
cd "$(mktemp -d)"
PYTHONPATH=$S/worktrees/alamin-transit/src:$R/src:$S/native-isaac-host312/host/py:$S/agent-sdk312:$S/native-deps/py:$S/agent-native-deps:$S/agent-genai312 \
  /usr/bin/python3.12 -m pytest -p no:cacheprovider $R/src/ai_agent/*.test.py
```

## Speed

| Measure | Result |
|---|---|
| Haul, alone | About 20 minutes of wall time for 76 simulated seconds: soil 55%, other physics 41%, rendering 4-13% |
| Haul, `--jobs 4` to `6 --gpus 0,1` | Each episode 1.4 to 2 times slower, about 3 times the throughput |
| Native rover stack | Runs at about a quarter of real time (six RGB-D streams at 15 FPS); a 3 m pass is about 2 minutes |

## Roadmap

1. Seeded fields for the native rover tasks (layout, missing rows, start
   heading; start lane and distance already vary) and a shared Isaac task base with depth clip, noise and
   odometry drift.
2. Haul tier 3; weeding across several plots with lane faults; outdoor object search.
3. Port offroad navigation, forest masticator, rebar and chalk layout to Isaac.
4. Calibration pilot (3 trials per arm), freeze v1, held-out seeds, baseline report.
5. Isaac Lab for parallel episodes.

The adapters these were generalized from are kept unchanged in
`evals/legacy_missions/`.

## Harness switches

The node's `harness:` setting is a preset or a set of switches over one (Rhizome
`src/ai_agent/harness.py`): prompt, context, memory, graphs, review, roles.
`evals/arms.yaml` names arms that add one switch to `stock`, so each addition is
scored alone; `--arms stock,graphs,review` runs them. The report's "Each arm
against stock" table pairs every arm with stock on the same cases and gives
success counts, the progress difference, and median ratios of model calls,
tokens, cost, wall time and reasoning time.

Keys for the node's optional services go in `<station>/keys/jev.key` and
`<station>/keys/gemini.key`, outside both repositories. With a Jev key, arms
that use graphs run with `decision.backend: jev`.
