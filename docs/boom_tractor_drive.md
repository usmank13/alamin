# Drive the mechanical weeding tractor

On the workstation, open [the tractor drive console](http://127.0.0.1:8879/). Hold **W** or the up arrow to drive into the field. Combine it with **A** or **D** to steer. Hold **S** to reverse. Release the controls or press **Space** to stop. The touch controls support holding forward and steering together. The camera looks forward from behind the toolbar.

The session waits at the initial pose for the first drive command. Release or disconnect drops the requested speeds to zero within 0.55 wall-clock seconds. The simulated tractor takes time to decelerate. The default live session has ten minutes of simulated time. The terminal prints the directory containing its trace, native worker logs and final score.

## Connect or restart

The server binds to Thunder's loopback interface. The workstation has ports 8879 and 8882 forwarded. [The learned RGB-D console](http://127.0.0.1:8882/) runs arm 4 with the other seven stowed. To view the console from a different computer or an iOS SSH client with port forwarding, forward local TCP port 8879 to Thunder's 127.0.0.1 port 8879 and open the link on that device. The equivalent OpenSSH command is

```sh
ssh -N -L 127.0.0.1:8879:127.0.0.1:8879 aigen@thunder
```

To start another session while the original is running, use a fresh port on Thunder and the same port in the tunnel.

```sh
ssh aigen@thunder
cd ~/construction-sim/alamin
BOOM_PORT=8883 scripts/drive_boom_tractor.sh
# Select the actual learned soybean detector on arm 4
BOOM_PORT=8884 scripts/drive_boom_tractor.sh --neural-arm arm_4
```

## Field and robot

The original Inicio field bundle and Blender log are under `~/construction-sim/runs/boom-inicio-source/` on Thunder. The compiled Alamin field is in `~/construction-sim/runs/boom-inicio-field/`. Seed 7319 produced 427 soybeans, 52 Palmer amaranth and 36 parthenium plants in eight rows spaced 0.762 m apart. The selected robot package is `~/construction-sim/runs/boom-tractor/robot-steer-rowcrop/`. It places an eight-station toolbar behind the tractor. Each station has an Element Gen 3 yaw/pitch mechanism, hammerhead blade proxy and fixed payload camera. The working width is 6.096 m.

The row-crop variant moves the visible and simulated track assemblies to a 2.286 m gauge. The manual session starts 0.381 m off the field centreline. This places the tracks between plant rows on a perfectly straight pass. The field-audit JSON describes the original, wider tractor at zero offset. Actual track exposure in a recorded run is calculated by sweeping the roller paths from its measured trajectory.

## What runs

The default live console sends forward velocity and yaw requests to the simulated drivetrain. Each payload runs the native Rhizome tracker and weeding planner with measured joint feedback. Rendered segmentation determines which plants its camera can see. For those plants the simulator supplies the class, root coordinates and visible row geometry. Each arm's optical-frame detections pass through its own native frame graph. The native controller commands the simulated yaw and pitch motors.

The field records positive-force contacts between the blade collision shape and each plant's 8 mm radius, 25 mm tall root proxy. A target-confirmed weed contact additionally requires a same-arm track association and recent lock. Plants stay in the scene after contact. This model supports measuring physical contact and crop exposure. Plant death, severing, yield and soil mechanics require other measurements.

The separate learned trial used the soybean model with rendered RGB, aligned metric depth and calibrated camera/arm poses. Read `neural-control.json` for that recorded run. The other seven arms were stowed. The model emitted predictions, the native tracker and planner ran, and the selected arm moved under physical feedback.

## Recorded surveyed pass

The full scene, native logs, calibration audit, measured contacts and trace are on Thunder in `~/construction-sim/runs/boom-tractor/pass-06-surveyed/`. The tractor drove 18.292 m in 101.43 s with the eight native payloads active. Cameras saw 82 of the 88 weeds. Blades contacted 26 distinct weeds and one soybean. Each contacted weed had a recent native target lock on the same arm. The recorded track paths overlapped 155 soybean root positions. RMS lateral error was 0.066 m. Each 0.70 m track has only 0.031 m nominal clearance to a row centre at this gauge and row pitch.

The geometry checks transformed optical and arm basis vectors independently through Rhizome and MuJoCo, then compared native blade kinematics at three signed yaw/pitch combinations per arm. Maximum blade XY error was below 0.000001 m. All 2,536 replayed blade poses matched the recorded trace. This is a numerical agreement test using the simulated mounting dimensions.

To reproduce the surveyed run on Thunder, use the launcher's environment and select autonomous mode by overriding the manual port. Each launch writes to a fresh output directory.

```sh
cd ~/construction-sim/alamin
scripts/drive_boom_tractor.sh --manual-port 0 --seconds 115 --speed 0.20
```

## Asset credit

The adapted tractor visual is *John Deere Trekker 9RX* by Daan van Leeuwen, used under Creative Commons Attribution 4.0. The model combines that visual with an Alamin simulation chassis, track contact approximation, rigid rear toolbar and eight mechanical payloads. See `tractor_LICENSE.txt` in the downloadable model bundle for source, license and change details.
