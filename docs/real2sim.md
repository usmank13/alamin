# Reconstruct and check measured geometry

Start with the decision. A rover clearance study needs a registered surface and a
vehicle envelope. A plant perception study needs calibrated views and a depth
error on unseen pixels. A traction study also needs measurements of slip and
contact response. These tools address the first two geometry problems.

## Build the Cane Creek example offline

The checkout contains a crop of the [USGS 3DEP source tile](https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/1m/Projects/MO_SE11County_B24/TIFF/USGS_1M_16_x26y415_MO_SE11County_B24.tif)
and six plan stations transcribed in the [construction study](../examples/cane-creek/source.json).
The source notes identify the original MoDOT plan sheets. PDFs and login-only
deliverables are outside the repository. No network or model calls occur during reconstruction.

From a checkout, install the optional dependencies and choose a fresh output path.
The USD writer uses OpenUSD. Isaac Sim is only needed to run that stage.

```bash
uv sync --locked --inexact --extra real2sim
source .venv/bin/activate
export MUJOCO_GL=egl  # or osmesa with libosmesa6
pipeline real2sim terrain examples/cane-creek/site.json --output outputs/creek
pipeline validate outputs/creek
pipeline inspect outputs/creek --no-open
pipeline real2sim evidence outputs/creek
```

Open `outputs/creek/index.html` to review the plan points and terrain. The
overhead camera sees a central patch so its returns fit in the archive's
65.535 m depth range. The collision geometry covers the complete grid.
For camera capture install ffmpeg.

```bash
sim-runtime outputs/creek/mujoco.json --seconds .01 --archive outputs/creek-mj
PYTHONPATH="$PWD/src" "$HOME/isaacsim/python.sh" -m sim_harness.runtime \
  outputs/creek/isaac.json --seconds .01 --archive outputs/creek-isaac
```

The same checksummed Inicio v1 bundle accepts a vehicle. For a compatible
[Rhizome checkout](gen3.md) with `RHIZOME_ROOT` set, run the following.

```bash
uv sync --locked --inexact --extra real2sim --extra rhizome
pipeline agriculture import outputs/creek/bundle --embodiment element_gen3 \
  --engine both --output outputs/creek-gen3
pipeline validate outputs/creek-gen3
pipeline real2sim evidence outputs/creek-gen3
```

The default spawn at local XY zero is a composition check. Select and check a
safe spawn against the actual terrain before driving. This bare-earth model
excludes bridge decks, pavement layers and vegetation. The proposed alignment
does not establish as-built conditions. Friction is a simulator assumption.

### Supply another site

Copy the [site descriptor](../examples/cane-creek/site.json) and replace
the inputs. Both paths must resolve under its directory. Supply the GeoTIFF
SHA-256 and declare the elevation unit, vertical datum and projected EPSG codes.
The reader accepts one north-up band in metres with unit scale, zero offset and
no missing cells. Reproject or fill holes upstream and document those decisions.
No vertical datum correction is applied.

The source JSON carries `coordinates.alignment_ne_ft`, a map from station to
**northing, easting** in ground US survey feet. Multiply both by
`ground_to_grid × 1200 / 3937`, then transform **east, north** from the plan
grid to the DEM grid. The adapter rejects out-of-bounds stations. Inspect
`bundle/registration.json` for the geotransform, local points and origin.
Local X is east, Y north and Z up. Subtract the grid centre and median
elevation before converting to simulator precision. Heights span pixel
centres, so 600 × 400 samples at 1 m occupy 599 × 399 m between outer centres.

## Replay a calibrated plant fit

The plant adapter consumes the editable OBJ and same-stem JSON from the
Cauliflower Real2Sim fitter. Keep the fitter, its bank of templates, any
learned weights and private captures in their own environment. The adapter
reads triangle positions in mm and part names, retains the template and
edits and registers a 512 × 448 optical camera. The bed is a fitted plane.
Leaves are two-sided visual surfaces with no collision or deformation model.
Grammar settings such as wilt and curl are fitted controls. Inferring a
physiological state would require additional observations.

For the existing four-view study set `STUDY` to its local root. These commands
use a fit from two source views assisted by a predicted third view. Use
`flexbase.obj` in a fresh scene to compare a two-source fit. The camera file
includes the fourth pose and historical scores. Only calibration enters the
bundle. The fourth depth image is read separately during scoring.

```bash
export STUDY="$HOME/plant-rsi"
pipeline real2sim plant "$STUDY/assets/curved/plant043/flex.obj" --output outputs/plant
pipeline inspect outputs/plant --no-open
sim-runtime outputs/plant/mujoco.json --seconds .01 --archive outputs/plant-mj
pipeline real2sim score outputs/plant outputs/plant-mj --study "$STUDY" \
  --tolerance-mm 20 --report outputs/fourth-view.json
```

The last command is an intentional example of exit 1. On this fit the
mean capped axial error was 20.42 mm across 1,274 returns. The 20 mm limit
is illustrative. Select a task-specific limit before looking at the results.
The five exported plants were selected after inspecting the study. They
exercise interoperability and cannot establish generalization to new drives.

For a new fit, run the study's portable `reconstruct/plant_fit.py` in its own
environment, then pass the exact input NPZ with the exported OBJ. For example,
the supplied synthetic example uses the fitter's default inputs.

```bash
"$FITTER_PYTHON" "$STUDY/reconstruct/plant_fit.py" --output outputs/fits
pipeline real2sim plant outputs/fits/assisted.obj \
  --views "$STUDY/reconstruct/example.npz" --kind simulated --output outputs/demo
```

The NPZ supplies two source depth crops (`z`, uint8, 4 mm per code, 0 and 255
invalid) and three calibrations (`K`, `P`). The third is the query. Use
`--kind measured` only for actual sensor inputs. P maps local coordinates
into optical coordinates in mm. The runtime uses the inverse with translation
in metres. Preserve `local_to_original` and any `crop_to_world` when moving
a fitted plant into a larger scene. An assisted prediction is never a reference.

## Read the checks separately

* **Export fidelity.** `pipeline validate` verifies artifact digests and
  reopens both stages. It compares USD terrain vertices and sampled MuJoCo
  ground rays to the local grid, plus plant positions where present. The
  0.1 mm tolerance measures numerical transfer only. The grid can still be
  shifted relative to the real site.
* **Depth accuracy.** `pipeline real2sim score SCENE ARCHIVE --reference FILE.npz
  --tolerance-mm N` compares frame zero against an independently registered
  camera with `K` (3 × 3), `world_from_optical` (4 × 4, translation in metres)
  and `depth_m` (H × W axial metres, nonpositive or nonfinite for missing).
  This uses uncapped mean absolute error. Supply a separate measured view
  and document its independence. The tool checks alignment and hashes, but
  cannot infer how a reference was collected.
* **Study protocol.** `--study` looks up the specimen in
  `results/test_assets/review_map.json` and reads view four of
  `data/real/<src>.npz`. It uses every fourth pixel starting at (2, 2),
  the nominal 100 mm radius, classes 2 and 6, and caps each absolute
  residual at 50 mm. The report also includes uncapped MAE, signed bias
  (simulated minus observed) and the 95th percentile of absolute error.
  Camera resampling and millimetre archive quantization can change the result
  slightly from the research rasterizer.
* **Physical response.** Use a [joint trace](contracts.md#joint-response)
  or independent trajectory data. Geometry alone cannot verify forces,
  contact, actuator delay or compliance.

Both depth checks require at least 25 valid observations, reject missing
simulated returns there and check the runtime stage and manifest hashes.
Exit 0 means the requested check passed, 1 records a missed tolerance, and
2 indicates invalid input. Save failed reports along with successful runs.

## Evidence contract

`pipeline real2sim evidence PATH` also reads older floorplan, generated
workspace and vehicle directories and single-joint response reports.
For workspaces it lists explicit program dimensions per axis. Implicit catalog
values remain in the registry. A vehicle assembled on a reconstruction keeps
the environment evidence alongside the robot provenance.

The v1 inventory has a scope, frame, hashed sources, claims and unresolved
questions. Each claim records a property, value, unit, basis, source key and
uncertainty. Null uncertainty means unknown. The source filenames are labels
and need not exist on another host. New reconstructions include hashes for
their packaged artifacts, which the reader rechecks. Keep original raw data
separate. Hashes identify bytes and cannot certify sensor accuracy.
