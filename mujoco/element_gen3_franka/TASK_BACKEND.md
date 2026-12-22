# xArm6 construction task backend

Each JSON command starts a fresh Element Gen 3 MuJoCo scene. The chalk task marks a straight two-face partition and lifts both tools independently at the specified doorway. The rebar task grasps one loose 600 mm crossbar from a rack and seats it on two lower bars.

Use the Alamin Python environment with MuJoCo, NumPy and Pillow. Point `ELEMENT_MODEL_DIR` at the dual xArm6 model bundle, including its `base/`, `arm/`, `xarm6.xml` and construction scenario helpers. On Thunder the bundle lives at `/home/aigen/alamin/mujoco/element_gen3_franka`. The checked-in controllers take precedence over bundle helpers. Each invocation stages its inputs in a fresh temporary working directory and leaves the model bundle untouched.

From the integration checkout on Thunder:

```sh
export ELEMENT_MODEL_DIR=/home/aigen/alamin/mujoco/element_gen3_franka
backend=mujoco/element_gen3_franka/xarm6_task_backend.py
printf '%s\n' '{"action":"mark_partition","length_m":4,"door_start_m":1.543,"door_end_m":2.457}' | ~/alamin/.venv/bin/python "$backend"
printf '%s\n' '{"action":"place_rebar"}' | ~/alamin/.venv/bin/python "$backend"
```

For chalk, the wall length must be 1–8 m, with at least 0.25 m of marked wall at each end and an opening of at least 0.15 m. Its result includes both actual opening lengths, measured line spacing and contact positions from each stroke. Crossbar results include lift height, measured bilateral pad contact while lifted, release-position error and normal force on each support. Both tasks report simulated joint-torque peaks.

Success returns one JSON object with `ok`, `action`, `backend` and `measurements`; failures return `ok=false`, a diagnostic and nonzero process status. Set `ELEMENT_TASK_OUTPUT_DIR` to keep reports and (for chalk) the contact replay in a unique subdirectory per invocation. Set `ELEMENT_TASK_VIDEO=1` as well to render a video from that run (requires FFmpeg and EGL). The response's `artifacts` object lists the resulting paths.
