# Mission camera archives

The forest and haul mission runners write a `sensors/` directory by default. Each mounted camera has an RGB H.264 MP4 and two numbered PNG sequences. Decode semantic PNGs in palette-index mode to obtain integer class IDs. The embedded RGB palette matches the manifest. Read depth PNGs as unsigned 16-bit optical-axis millimeters. Zero represents sky, invalid depth or a return beyond 65.535 m. RGB compression is lossy. The maps are lossless at their stored precision.

Frame zero of every MP4 corresponds to `000000.png` in both sequences. Each row in `frames.jsonl` supplies the authoritative simulation time and world camera poses. Intrinsics are in pixels with the origin at the upper left. For camera-to-world rotation the local axes point right, up and backward. Forest records the five mounted cameras at the nominal 4 Hz sensor update, suppressing duplicate timestamps during a stationary inspection. Haul records all five at 5 Hz. Hero-film holds and accelerated playback have their own timeline.

The forestry palette retains Inicio weed foliage and stem IDs and adds local classes for living trees, rock, leaf mulch and terrain. Haul reads the `SITE_19` IDs and RGB values from the Inicio construction checkout. A single terrain collider can contain many classes. The labeler projects ground hits into the same Inicio terrain raster used to build the scene. Soil parcels use the stockpile class. Survey paint uses rough ground. ID 255 flags an unmapped visible geometry in either profile.

Run the verifier to decode every RGB frame, validate map pairing and palettes, and generate a synchronized review movie.

```sh
python scripts/review_sensor_archive.py RUN/sensors RUN/sensor-review.mp4
```

To backfill a recorded truck run, supply the original generated site. Replay checks command results, timestamps and the independent mission score.

```sh
python scripts/replay_haul_sensors.py ORIGINAL_RUN SITE NEW_OUTPUT
```

For the forest HUD, generate the grid inset and assemble the film. The five onboard panels use recorded RGB. The exterior is a clean chase replay rendered from recorded poses and cutter events. It is also saved at simulation speed as `exterior.mp4`.

```sh
python scripts/forest_grid_film.py RUN RUN/film/grid
python scripts/forest_archive_hero.py RUN RUN/film
```
