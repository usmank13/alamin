# Legacy navigation adapter

`scripts/run_legacy_agent_nav.py` is the legacy agent adapter (Claude plans,
Gemini Robotics-ER picks image points) against an outdoor scene. It does not
instantiate the AiAgent node; the replacement is tracked in the
[host contract and handoff](rhizome_host_contract.md). The agent's
own `Conversation` and tools run behind a simulated `AgentInterface`; native
LocalControl drives the wheels and nav_model's obstacle grid runs in shadow
mode on rendered RGB-D, as on the rover. Agent time is simulation time: each
LLM call lands at its start plus its real latency, so the rover keeps rolling
while the agent thinks.

## Setup

- `uv sync --inexact --extra agent-nav` (torch CPU, the Anthropic/Gemini clients,
  dataclasses-json for rhizome's robot description).
- A rhizome checkout with `src/ai_agent` (`--rhizome` or `RHIZOME_ROOT`)
  and host extensions built from it:
  `.venv/bin/python -m scene_pipeline.rhizome_build --root "$RHIZOME_ROOT" --output outputs/rhizome_host --jobs 4`.
  Select it with `RHIZOME_HOST_BUILD` or `--host-build`. Rebuild after native
  source changes; Python-only changes load directly from the checkout.
- The nav_model obstacle-grid package (`--nav-package`, default
  `outputs/nav_obstacle_package/nav_grid_4_nav`); it runs on CPU.
- `GEMINI_API_KEY`. Claude runs on the Claude Agent SDK with the Claude Code
  login (`--llm sdk`, default; unset `ANTHROPIC_API_KEY`) or on an API key as
  on the rover (`--llm api`).
- Scenes: `scripts/build_outdoor_scene.py OUT construction|urban`.

## Run

```
GEMINI_API_KEY=... .venv/bin/python scripts/run_legacy_agent_nav.py \
  --scene outputs/outdoor_construction --host-build outputs/rhizome_host/host \
  --spawn -6 0 0 --target loader --seconds 1500 --output outputs/run1 \
  --mission "Find the front loader and stop about 2 m from it."
```

Type operator messages on stdin while it runs. `--target` scores a
goal-directed run (reached = within `--target-radius`, surface to surface).
The run ends on a collision (the failure names the contact geoms), the
duration, or Ctrl-C. The output directory holds `events.jsonl` (tool calls,
events, agent messages), the frames the agent looked at, the recorded state
(`rollout_scene.mjz` + `data.h5`), `trajectory.png` and `report.json` (path
length, camera coverage, objects seen, failure).

- `scripts/replay_video.py RUN` renders a run to a 1080p MP4: a chase view with
  who is driving (agent / nav_model), a mission timeline and a minimap, and a
  side panel with the robot's front nav camera (re-rendered at the run's own
  settings, nav_model's row lines while it drives) and the agent's trace
  (thinking, messages, tool calls, events). Playback runs at `--fast` (8x) and
  drops to `--slow` (2x) around agent activity. `--start/--end` cut a clip;
  `--scene DIR` draws the run in another build of the same layout; `--rhizome
  ROOT` gives runs recorded before the production skin the real robot look.
- For a photoreal chase view: `--export-hero DIR` writes the scene, poses and
  camera path; `vendor/blender/.../blender --background --python
  scripts/blender_hero.py -- DIR SKY.hdr SKY_YAW_RAD [--tree T.gltf --bush
  B.gltf]` renders `DIR/frames`; `--hero-frames DIR/frames` composites them
  under the same HUD. The robot-view panel always stays the simulator's image.
- Splat captures (`capture_object`, `capture_area`) land in
  `RUN/captures/<name>`; `scripts/splat.py prep|train|eval` turns one into a
  Gaussian splat and scores it against MuJoCo ground truth.

## What is and isn't simulated

- Simulated by the harness: `/nav/source`, drive_mux and `/agent/enable`
  (as `aigen_cli` replies), the operator (re-engages AUTONOMY 15 s after the
  agent's own cancel_nav), and drive_control's `/drive/limits` lease.
- Not run: navigation (no GPS route; map == odom), drive_mux invariants,
  hardware drive control. Depth is ideal (no stereo noise or holes).

## Inboard xArm construction simulator on Thunder

The construction runner uses Rhizome's SdkConversation, its rover system prompt, and its per-session tool dispatcher. A natural-language operator message can request a straight chalk partition and a rebar placement. A fresh MuJoCo fixture handles each call. The chalk controller uses a prescribed base path and closed-loop arm control. The rebar controller uses inverse kinematics, gripper contacts, and a free steel bar. Model decisions are at the task and dimension level. This runner operates independently of the native AiAgent daemon and rover navigation stack.

On Thunder, run:

```sh
~/construction-sim/run --mission "Mark a 3.2 m partition with an 800 mm opening centered 1.4 m from the start."
```

Omit the mission to run the original two-task trial with video. Each mission gets a fresh directory below `~/construction-sim/runs` with the operator request, measured tool calls, reply, and task artifacts. The launcher uses the workstation's Claude login. Each live call uses that account's model quota.

To run from a different layout, use the Python entry point and select the interpreters and model directory explicitly. The agent interpreter needs Rhizome's claude-agent-sdk dependency; the physics interpreter needs the existing Element construction simulation dependencies. ELEMENT_MODEL_DIR points to the existing Gen 3 xArm scene and its controller scripts (the directory containing xarm6.xml, base/, arm/, cover_blocks.py, xarm6_rebar_place.py and related imports).

```sh
export ELEMENT_MODEL_DIR="$HOME/alamin/mujoco/element_gen3_franka"
~/construction-sim/model-env/bin/python scripts/run_construction_agent.py \
  --rhizome ~/construction-sim/rhizome \
  --sim-python ~/alamin/.venv/bin/python \
  --output /path/to/fresh/mission-directory --video
```

## Sensor-guided rebar transfer

`scripts/run_sensed_rebar.py` starts a fresh Rhizome SDK conversation and a persistent, parked dual-xArm MuJoCo scene. The left arm manipulates the bar. The operator specifies the outcome. Four tools provide camera inspection, Cartesian pinch-center motion, and gripper open/close. Artifacts include a JSONL record of every tool's arguments and returned observations, the exact annotated JPEGs delivered to the agent, a separate overview video, the agent's final reply and the independent post-run score.

On Thunder, `~/construction-sim/sensed-rebar` starts a trial with a random seed. Add `--miss-first-close` to drop one close command in physics; the tool returns normal encoder readings. Set `--seed` for reproducibility. Each invocation writes into a new directory under `~/construction-sim/runs`.

The fixed chassis-mounted RGB-D camera uses ideal extrinsic calibration and depth rounded to 1 mm. The geometric fitter assumes the rod diameter, nominal lengths, approximate directions, and contrasting materials. It estimates stock and support positions from visible pixels. Tool motion uses encoder forward kinematics and inverse kinematics. No free-bar pose, contact identity, score or randomized fixture coordinates are sent to the agent. Scoring replays private state after the session disconnects. A pass requires a bilateral grasp during lift, at least 75 mm lift, release onto both supports, each bearing at least 0.1 N, settling, final center error at most 10 mm, axis error at most 5 degrees and no MuJoCo warnings. The operator requests at least 80 mm of lift. The test advances physics during actions and pauses while the model deliberates.

## Mobile rebar strip and shift handoff

A straight reinforcement strip has three missing crossbars, with stock staged at each gap. The inboard arm works from a chassis-mounted RGB-D camera. Yellow marks on the longitudinal bars identify each placement. Four driven wheels move the chassis along the strip. The base has passive forward and vertical degrees of freedom and follows a straight lane.

Run from this checkout on Thunder with a fresh output directory.

```sh
export PATH="$HOME/.local/bin:$PATH"
export ELEMENT_MODEL_DIR="$HOME/alamin/mujoco/element_gen3_franka"
../model-env/bin/python scripts/run_mobile_rebar.py --seed 7319 --video \
  --output ../runs/mobile-strip-7319
```

The first session receives the work order and writes a handoff. A fresh session resumes with access to the note and sensors in the same simulated world. The independent score records each physical lift and final placement, measured chassis travel, wheel odometry and simulator warnings. The optional replay renderer takes the saved physics NPZ and an output MP4 path.

## Turning between the timber laydown and the receiving strip

The robot starts at the aisle corner, 1.8 m from the stock dock and facing 90 degrees away from its pickup heading. Three short bars rest together on two timbers. The rail docks lie on the perpendicular aisle, with three marked slots 250 mm apart. The work order supplies surveyed dock coordinates. The model selects a dock, a visible stock bar or an observed empty slot. The navigate controller uses simulated dual-antenna RTK and wheel servos to follow the aisle and settle at the requested heading. Camera-based manipulation runs in chassis coordinates. The gripper carries each bar through the turn.

To run both harnesses, use a distinct fresh output directory for each invocation from the Alamin checkout. Use the same seed and model for both. The stock mode loads the native side-laydown skill. The graph mode adds Rhizome's checks around the same camera, pickup and placement operations.

```sh
export PATH="$HOME/.local/bin:$PATH"
export ELEMENT_MODEL_DIR="$HOME/alamin/mujoco/element_gen3_franka"
../model-env/bin/python scripts/side_laydown_agent.py --mode graph --seed 7319 --video --output ../runs/side-graph-example
../model-env/bin/python scripts/side_laydown_agent.py --mode stock --seed 7319 --video --output ../runs/side-stock-example
~/alamin/.venv/bin/python scripts/render_side_laydown.py ../runs/side-graph-example/side_laydown_physics.npz ../runs/side-graph-example/replay.mp4
```

The private score checks final bar support loads, alignment, settlement and bilateral gripper contact during each loaded turn. Trace visualization uses reconstructed physics poses. Steering assumes flat terrain, constrained body roll and pitch, and an uncalibrated tire friction coefficient of 0.50. The RTK model uses millimetric errors and assumes continuous coverage.
