Settled-soil haul mission

This is a reconstruction of the recorded Rhizome planner dispatch from haul-aggregate-planner. The historical agent commands, observations and route are in source/. replay-events.json maps the original tool events to the new simulation clock. The 20-second physical excavator scoop replaces the original 9.264-second loading interval.

dispatch.py rebuilds scene/dispatch.xml from the settled MuJoCo scene and the original truck joint definitions. It starts the 15.69-tonne bed preload at the recorded spawn and leaves the mound at its site coordinates. The truck follows the recorded planar chassis trajectory with terrain-derived height and tilt. Chassis pose and velocity are prescribed. A position controller drives the hoist and tailgate. Gravity and contact move the soil throughout the mission. Grain provenance distinguishes the mound from the preload.

result.json measures on-pad mass using final clump centers within the painted rectangle and within two metres of terrain elevation. metrics.json records time, truck x and y, hoist angle and tailgate angle (radians), and in-bed mass in kilograms. The result describes this route under the updated physics. The agent's historical camera observations and original score are retained in source/ for provenance.

From the unpacked kit on Linux with FFmpeg, EGL, and Python 3.12:
    python -m venv .venv
    .venv/bin/pip install mujoco==3.13.0 scipy==1.18.1 numpy==2.5.5 pillow==13.0.0
    OPENBLAS_NUM_THREADS=1 .venv/bin/python dispatch.py
    OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl .venv/bin/python render.py

To render just the recorded run, the kit includes playback.npz with the new trajectory of all generalized coordinates and excavator mocap poses. render.py reads it and generates dispatch.mp4 plus sensors/. Render into a working directory without an existing sensors/ directory. The six 640x480 camera streams include RGB video at 5 Hz, metric depth, semantic class indices, camera poses and construction class colors. The overview video runs at 12.5 Hz. It labels the replayed tool action and fresh simulation measurements.
