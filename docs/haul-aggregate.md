# Aggregate delivery comparison

All three variants use the same scene, operator dispatch, starting pose and 900 kg load. The independent score requires at least 810 kg on the pad, driving in reverse for at least 2 m, zero cargo or vehicle incursions into the trench, no recorded fixture overlap, and parking within 1.5 m with the bed down. See `Haul.finish` for the complete checks.

The scene generator reuses the generated Inicio haul terrain and loads locally converted material and mesh files. Fetch UID `781c616da8f44982a59cb3fc3fa67f98` with Inicio's `src/site/asset_fetch.py`. Its standard Hugging Face client uses the login on the downloading workstation. Translate the downloaded model with Blender and build a fresh scene.

```sh
blender -b -P scripts/tipper_mesh.py -- /path/to/raw/781c616da8f44982a59cb3fc3fa67f98.glb /path/to/tipper-parts
python scripts/upgrade_haul_site.py ORIGINAL_HAUL_SITE /path/to/tipper-parts NEW_SITE
```

The visual mesh is rescaled to the existing carrier envelope, partitioned into frame, bed and tailgate, and attached to the existing collision and kinematic model. Cargo consists of 180 rigid convex clumps with friction and gravity. While driving the simulator carries bed contents with the kinematic chassis. Soil cohesion, compaction and wheel traction are outside this model.

The graph `haul-spot` in Rhizome registers cyan boundary detections against the operator's surveyed pad. Each check reads prior sightings from a mission memory note and updates coordinates and timestamps. Four cameras provide RGB-D. The simulated spotter uses calibrated transforms and ideal truck odometry. The envelope is calibrated offline from a separate instrumented stationary tip with the same material. It is a single-pose empirical estimate. The online agent sees the resulting offsets. Final parcel positions and the independent score are available to the evaluator only.

```sh
python scripts/calibrate_spotter.py CALIBRATION_RUN NEW_SITE/spotter_calibration.json
scripts/run_haul_mission.sh DIRECT_OUT --field NEW_SITE --direct
scripts/run_haul_mission.sh SPOTTER_OUT --field NEW_SITE --spotter
scripts/run_haul_mission.sh PLANNER_OUT --field NEW_SITE --planner
```

Calibrated scenes select the planner by default. Legacy sites without calibration use the direct tools.

The planner evaluates bicycle-model approaches through an intermediate waypoint to staging poses, then predicts a straight reverse. It also evaluates straight reversing from the current measured pose, including the driver's stopping tolerance. Each leg remains subject to front or rear depth stops. The projected envelope and swept road-side margin do not certify terrain clearance.

Each run writes five separate RGB MP4s, paired semantic and metric depth PNGs, timestamps, camera poses and a manifest under `sensors/`.

## The eval's copy and material profile

The agent eval tasks (`haul-*`) run the Isaac truck simulator from
`evals/legacy_missions/soil-dispatch`, the repo's copy of the station's
`missions/soil-dispatch`. `haul-t2` runs it on an eval material profile: the soil and
rocks are stepped only while loading, tipping and settling, and ride with the bed in
transit. The paint survey no longer uses the pad's true position, and the trench and
fixture checks described above are scored on the Isaac path. Settings, measurements and
what is not yet done (the Rhizome stack on the truck) are in
`docs/eval_config_overrides.md`, "Dump truck".
