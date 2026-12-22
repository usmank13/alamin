import gzip
import json
from pathlib import Path
from ai2thor.controller import Controller
from ai2thor.platform import CloudRendering

HERE = Path(__file__).resolve().parent
EPISODES = json.loads(gzip.decompress((HERE / "FloorPlan_Val1_1.json.gz").read_bytes()))


def controller():
    return Controller(
        scene="FloorPlan_Val1_1",
        platform=CloudRendering,
        width=640,
        height=480,
        agentMode="locobot",
        fieldOfView=63.453048374758716,
        gridSize=0.25,
        visibilityDistance=1.0,
        rotateStepDegrees=30,
        snapToGrid=False,
        applyActionNoise=False,
    )


def reset(c, episode):
    return c.step(
        action="TeleportFull",
        position=episode["initial_position"],
        rotation=dict(x=0, y=episode["initial_orientation"], z=0),
        horizon=episode["initial_horizon"],
        raise_for_failure=True,
    )


if __name__ == "__main__":
    c = controller()
    try:
        for i, e in enumerate(EPISODES):
            event = reset(c, e)
            visible = [
                o["objectType"] for o in event.metadata["objects"] if o["visible"]
            ]
            if visible and 1.1 < e["shortest_path_length"] < 3:
                print(
                    i,
                    e["object_type"],
                    round(e["shortest_path_length"], 2),
                    visible,
                    flush=True,
                )
    finally:
        c.stop()
