"""A stand-in for crop_ie_0/1 under a task's `crop_detections: off`: no crop perception.

A DEPARTURE from the robot's stack, for tasks that do not test weeding (map-field-t2,
by the user's request, to cut a run's load): the weeding model is not run and the crop
cameras are not rendered. What downstream needs to stay healthy is published instead:
`/vision/crop_infs/<slot>` with no detections at the cameras' 10 Hz, stamped 50 ms in
the past as a capture would be (the tracker ticks on it, looks its transforms up at that
stamp and publishes `/vision/crop_trks/<slot>`, which the physics node and through it
drive_mux's `physics_*/health` invariants require), and `crop_ie_<slot>/health`, healthy
(the tracker requires it). The arms see no plants, so nothing is weeded; the arms are
parked on such a task anyway.

Truth detections (the simulator's plants projected into the crop cameras, as
scene_pipeline.isaac_oracle does inside the simulator) would need the crop cameras'
models and arm frames here; not built, as nothing in a mapping test consumes them.
"""

import os
import time

PERIOD_S = 0.1  # the cameras' 10 frames per second (evals/rover_stack.yaml capture.fps)
LATENCY_S = 0.05  # capture to publish, as a live frame would arrive


def slot_of(name: str) -> str:
    """crop_ie_0 -> "0"."""
    prefix = "crop_ie_"
    if not name.startswith(prefix) or not name[len(prefix):].isdigit():
        raise ValueError(f"not a crop_ie node name: {name!r}")
    return name[len(prefix):]


def main():
    from pyzome import core

    name = os.environ["NODE_NAME"]
    slot = slot_of(name)
    node = core.BaseNode(core.NodeConfig(name))
    print(f"[crop_standin] {name}: empty /vision/crop_infs/{slot} at {1 / PERIOD_S:g} Hz, no model", flush=True)
    while True:  # until the stack stops this process
        now = core.now()
        msg = core.TrackerMsg()
        msg.header.timestamp = now
        msg.camera_timestamp = core.nanoseconds(now.nanoseconds() - int(LATENCY_S * 1e9))
        msg.camera_latency = LATENCY_S
        msg.inference_latency = 0.0
        node.Publish(f"/vision/crop_infs/{slot}", msg)
        health = core.NodeHealth()
        health.header.timestamp = now  # no invariant failures, no stale topics: healthy
        node.Publish(f"{name}/health", health)
        time.sleep(PERIOD_S)


if __name__ == "__main__":
    main()
