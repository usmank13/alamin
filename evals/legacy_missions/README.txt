Local Aigen construction simulation

Run the soil dispatch with the local Rhizome harness, existing Claude login, and MuJoCo simulator:
    ~/construction-sim/run-soil-dispatch run

Each run gets a new directory under ~/construction-sim/runs/ containing the agent trace, exact simulator playback, mass and route measurements, exterior replay, and a six-view sensor-archive.tar.gz. RGB, depth and construction semantics are recorded at 640×480. The settled scene and simulator entry points live in missions/soil-dispatch/.

For a short end-to-end connection check:
    ~/construction-sim/run-soil-dispatch check
To render and package a recorded local run separately:
    ~/construction-sim/run-soil-dispatch render /absolute/path/to/run

The full mission uses SdkConversation with Sonnet, the haul-spot skill and waypoint planner. Physics, rendering, trace storage and skill execution take place on this machine. Sonnet inference uses the Claude service. The CLI must be signed in locally. The repositories in this directory are pinned to the tested revisions:
    alamin      eee2d86b321ec4bd86c5ac57fc51dff26fa68479
    rhizome     de4ec034f7afbddf32f7a78e43490095e50ab499
    inicio-site db05fd93e5f61f7dbaf69116bbc6f88cc1800908

The Python 3.12 environment is .venv/. The launcher uses headless EGL rendering. No SSH connection is required to run a mission.
