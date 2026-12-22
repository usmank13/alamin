# Forest mastication with the Rhizome agent

The forestry mission uses an original RCU75-class rigid tracked carrier, a powered 1.48 m front drum and five proposed RGB-D cameras. FAE’s RCU75 outline and BL2 head dimensions are the mechanical reference. BurnBot describes using RCU75 machines in its remote mastication teams. The tracked running gear, hydraulics equivalent and instrumentation are simulation design choices. [FAE carrier](https://www.fae-group.com/en_US/products/land-clearing/tracked-carriers/compact-remote-controlled-tracked-carriers/rcu75) · [BurnBot equipment brochure](https://burnbot.com/wp-content/uploads/2025/07/2025_BurnBot_Equipment_Brochure_4-21.pdf)

## What the agent drives

Alamin runs MuJoCo on Thunder, with separate native Rhizome LocalControl and Claude SDK processes. Sonnet runs through Rhizome’s SdkConversation, tool dispatcher and memory. It sees the public treatment rectangle, ideal chassis odometry, rotor encoder, a swath estimate from the moving drum, RGB images, view-health readings and the depth-grid decisions. The evaluator owns the fuel identities, true cut state, retention buffers and protected-object contact score. Tool calls and their results are recorded in agent-calls.jsonl.

The agent chooses a direction, lateral offset and endpoints for each working strip. A strip tool stages the carrier, aligns it, powers the drum, follows the line and stops. A separate transit tool moves the parked head to a point selected by the agent. Native LocalControl generates translation commands from waypoints. A local heading controller handles stationary turns. Four navigation cameras update a common elevation and obstacle grid at four simulated frames per second. Forward, reverse and turning guards can interrupt these actions. Physics pauses while the language model deliberates. There is no installed row-following policy in this mission.

The grid runs the OctoNetNav depth postprocessor, with Rhizome footprint dimensions. It uses calibrated camera depth and ideal odometry. The default forward and reverse sweeps include a 0.40 m lateral stand-off. Set FOREST_LATERAL_STANDOFF_M=0 to reproduce the baseline envelope. Independent sensor replay showed the wider sweep reporting the baseline south-edge rock one second before its recorded contact. This is an empirical setting from the present plot. The cutoff for tall obstacles is 0.75 m. Low brush can enter the drum, and a low rock can also fall below the cutoff. The hardware setup and grid tests are distinct from real forest perception validation.

## Masticator cameras

| Camera | Height | Downward pitch | Vertical field of view | Use |
|---|---:|---:|---:|---|
| Front navigation | 1.72 m | 9° | 65° | Upcoming obstacles and approach |
| Rear navigation | 1.50 m | 30° | 86° | Backing and rear clearance |
| Left and right navigation | 1.47 m | 34° | 86° | Each track flank and turning clearance |
| Drum | 1.40 m | 70° | 68° | Intake, stems and ground immediately ahead |

The forest-camera-check skill is installed in Rhizome. Its decision graph acquires fresh readings and checks the sensors needed for a survey, forward travel, backing or a pivot. It escalates failed views and blocked directions. The agent can inspect the five-view contact sheet or request one camera. Camera checks against calibrated targets found roughly 0.20 m of near-ground blind space outside either flank and 0.40 m behind the carrier. The dedicated drum camera covers the leading edge.

## Field and scoring

The 8 × 4.2 m treatment polygon contains 175 targets. Inicio supplied terrain and twelve L-Py plant templates from four species, instanced as 125 grasses and forbs. Alamin supplied 25 woody seedlings, 25 slash pieces, retained canopy trees and rocks. The physical canopy and trunks are procedural; the surrounding panorama and ground texture are CC0 Poly Haven assets. The serialized world combines the robot and field geometry. The terrain seed, source hashes and asset references are in the field bundle.

The evaluator intersects the measured spinning drum with fuel geometry. A first intersection changes the standing fuel visual to a mulch patch. Coverage is scored on a 0.10 m grid. It also records active treatment outside the prescription and inside retained buffers, and direct machine contacts with protected objects. Mulching is a geometric state transition. The scenario does not predict fire behavior or quantify wildfire risk reduction.

## Measured missions

| Mission | Fuel cut | Eligible area treated | Outside plot | Inside retention buffer | Protected contacts |
|---|---:|---:|---:|---:|---:|
| 02 | 143 / 175 | 27.45 / 32.79 m² | 0.30 m² | 0.03 m² | 1 rock |
| 03 | 149 / 175 | 28.17 / 32.79 m² | 0.00 m² | 0.00 m² | 0 |

Mission 03 added the 0.40 m travel margin, a check on the full drum at plot edges, and guidance on choosing a starting lane. Sonnet chose fresh routes on the same plot. It used the camera skill three times, inspected the front, rear and right views individually and backed away from a blocked pivot. The agent estimated 83% swath coverage and stopped after approaching the retained tree from both directions. The independent scorer measured 85.9% of eligible area treated. The model drove 41.53 m in 108.76 simulated seconds. Replaying 1,087 stored poses reproduced the logged drum positions and confirmed 149 unique cut events. This single comparison does not isolate the effect of the margin or validate performance in other forests.

## Run on Thunder

From `~/construction-sim/alamin`, choose a fresh output path. The launcher uses the existing Rhizome checkout, verified host modules, isolated SDK environment and staged OctoNetNav grid source.

```sh
scripts/run_forest_mission.sh ../runs/forest-masticator/my-mission
~/ml-aigen-tools/venv/bin/python scripts/forest_treatment_map.py ../runs/forest-masticator/my-mission
```

The default carrier is in `../runs/forest-masticator/robot-bogie`; the field is in `../runs/forest-treatment`. Mission outputs include the video, full native messages, camera calls, grid log, measured trajectory, independent treatment events and score. Original field asset credits and rebuild instructions are in `mujoco/forest_treatment/README.md`.

## Render the forestry hero replay

Mission 03 has a 1080p, 24 fps film. The exterior uses the Element two-plot Blender renderer, HDR illumination and scanned tree asset. Tree visuals are placed at the recorded trunk locations. A single elevated exterior camera translates with a smoothed point between the chassis and drum. Its world heading, tilt and distance stay fixed through pivots and reversals. The same foreground tree set is hidden for the whole exterior shot to keep the machine visible. The camera panel uses the five calibrated mounts. Front and drum views occupy the top row and left, rear and right views occupy the lower row. A violet border identifies the inspected camera, all five during a surround scan, and the required views during each directional check. All views share the simulation clock, HDR lighting, terrain and cut state. The lower-right exterior inset shows measured depth returns reconstructed by the native obstacle grid, with the guard status read from the original log. The trace uses recorded tool calls, outcomes and the final operator report. Vehicle motion plays at 3×, and editorial holds separate decisions made at the same simulation time. The fuel counter comes from the independent treatment log.

From the Alamin checkout in the mission environment, export the terrain, carrier, fuel states and selected simulation poses into a fresh render directory. Blender resumes from any frames already present there.

```sh
run=../runs/forest-masticator/mission-03
field=../runs/forest-treatment
bundle="$run/follow-export"
python scripts/export_forest_hero.py "$run" "$field" "$bundle"
python scripts/forest_hero.py "$run" --write-indices "$bundle/selected.json"
python scripts/forest_grid_film.py "$run" "$bundle/grid"
```

Copy the export to the Blender workstation. In the original workstation asset directory the HDR is `polyhaven/4k.hdr` and the tree is `polyhaven/tree_small_02/tree_small_02.gltf`. Use Blender 4.2 and the updated Alamin script.

```sh
blender -b -P scripts/blender_hero.py -- "$bundle" "$hdri" 0 \
    --tree "$tree" --samples 6 --fast
blender -b -P scripts/blender_hero.py -- "$bundle" "$hdri" 0 \
    --tree "$tree" --samples 6 --fast --surround
python scripts/forest_hero.py "$run" "$run/masticator-hero.mp4" \
    --hero-frames "$bundle/frames"
```
