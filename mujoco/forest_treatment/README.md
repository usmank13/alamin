# Forest treatment assets

The work order in `forest_inicio.json` uses the native Inicio L-Py smooth brome, wild oat, western wheatgrass and kochia grammars plus the Inicio terrain generator. The pinned checkout is `067cb575602eba85aecd3f317c8595b8938a3c90`. Run its `src/tools/export_sim_bundle.py` under Blender 5.1.1 with an Inicio L-Py host interpreter configured. Use the work order as `--config`, an empty bundle directory for `--output` and the checkout for `--inicio-root`. Then run the Alamin builder with that bundle and a new destination directory.

```sh
python scripts/forest_treatment.py PATH_TO_NATIVE_BUNDLE NEW_FIELD_DIRECTORY --weed-source PATH_TO_ADDITIONAL_INICIO_BUNDLE
```

The builder loads Inicio terrain in metres and instantiates native weed specimens from the field bundle and the optional additional bundle. The Thunder forest uses kochia from the forest bundle and Palmer amaranth and parthenium from the soybean bundle. The cutter reveals flattened patches sampled from the source plant's leaf triangles. Retained trunks and crowns come from Alamin's woodland generator. The new obstacle geometry includes retained rocks. The public `mission.json` provides the surveyed treatment rectangle and operating bounds. `forest.json` contains private evaluation geometry and source provenance.

The treatment scorer requires both an active head command and measured rotor speed of at least 8 rad/s. It intersects the measured drum cylinder with the lower 18 cm of each stem (or the full height for shorter fuels). Each first cut reveals a mulch patch and removes the upright object from subsequent camera images. The scorer records cut IDs and times, protected obstacle contacts, coverage on a 0.10 m grid, and active-head treatment in retained buffers or outside the plot. Loading an event-derived absolute cut mask with `Treatment.apply_cleared(ids,data)` reproduces the visual state for replay. Ground fuel mass, individual chips, soil response, and wildfire spread are outside this geometric model.

## Image credits

* `floor.jpg` is a resized diffuse map from Poly Haven's [Forest Floor](https://polyhaven.com/a/forest_floor), licensed [CC0](https://polyhaven.com/license).
* `sky.jpg` is a resized tonemapped panorama from Poly Haven's [Autumn Forest 02](https://polyhaven.com/a/autumn_forest_02), also licensed CC0. The background panorama is visual scenery. Physical obstacles and sensor-depth returns within the terrain come from the modeled environment.
