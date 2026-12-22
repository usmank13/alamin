# Wheeled tractor soybean pass

The wheeled variant uses the CC0 Row-Crop Tractor by MistyStormRain. Each front wheel has a steering hinge. Its drive speed and steering angle are calculated from the requested vehicle speed and yaw rate using Ackermann geometry. The four wheel motors act through MuJoCo contacts. The assembled model uses a 2.40 m wheelbase, 2.286 m wheel-centre gauge, 380 mm front tires and 420 mm rear tires. The tire widths follow a documented 6120M configuration. Tractor mass, inertia, hitch stiffness and soil interaction remain simulation assumptions. [Creator's model](https://mistystormrain.itch.io/row-crop-tractor) · [6120M tire configuration](https://edge.machinefinderpro.deere.com/ww/en-US/machines/2024-john-deere-6120m-tractor-11482503)

## Drive

The loopback console listens on port 8885. Hold forward and left or right to make rolling turns. Release to stop. The eight native payload controllers are active. This pass uses class and root information from the scene for plants visible in the rendered payload cameras.

To start a separate session on Thunder from the Alamin checkout, run

```sh
BOOM_PORT=8886 scripts/drive_boom_tractor.sh --robot ../runs/boom-tractor/robot-wheeled
```

To forward the existing session to another workstation or phone with SSH port forwarding, use

```sh
ssh -N -L 127.0.0.1:8885:127.0.0.1:8885 aigen@thunder
```

## Comparison

Both chassis carried the same eight-arm toolbar down the same surveyed line in the same Inicio field, with the same 0.20 m/s requested speed and 0.381 m offset. Exposure estimates come from sweeping each wheel or roller centre path by its nominal half-width and checking against the 8 mm plant-root radius. Blade contacts require positive simulated contact force.

| Result | Tracked | Wheeled |
|---|---:|---:|
| Distance traveled | 18.292 m | 18.286 m |
| Soybean roots in wheel or track paths | 155 | 0 |
| Distinct weed roots touched by blades | 26 | 28 |
| Distinct soybean roots touched by blades | 1 | 0 |
| RMS chassis deviation from surveyed line | 65.7 mm | 0.22 mm |

The run starts aligned to a straight line and supplies exact simulated odometry to navigation. Its lateral error describes this fixture. The 28 weed contacts all matched recent native target locks from the contacting arm. Those contacts measure interaction with a root proxy. Crop canopy clearance and plant mortality require separate measurements.

The full run is archived at `~/construction-sim/runs/boom-tractor/wheeled-surveyed/` on Thunder. The source asset, license and builder are under `mujoco/rowcrop_tractor/` and `scripts/boom_wheeled.py` in Alamin. To repeat the autonomous run, use a fresh output directory or let the launcher allocate one.

```sh
scripts/drive_boom_tractor.sh --robot ../runs/boom-tractor/robot-wheeled --manual-port 0 --seconds 125
```
