"""Summarize the native waypoint test from measured motion and observed bus traffic."""

from collections import Counter
import json
import math
from pathlib import Path
import sys


def summarize(directory):
    launch = json.loads((directory / "launch.json").read_text())
    mode = launch.get("plant_observations", "rgbd")
    checked = Counter()
    mismatches = 0
    totals = Counter()
    detections = Counter()
    mux = {}
    commands = Counter()
    odom_start = None
    odom_end = None
    goal = None
    for line in (directory / "node-logs/evidence.jsonl").open():
        row = json.loads(line)
        topic, msg = row["topic"], row["message"]
        totals[topic] += 1
        if "/state" in topic and "_mux/" in topic:
            mux.setdefault(topic, []).append(msg["requested"])
        if topic.startswith("/vision/crop_infs/") or topic.startswith(
            "/vision/crop_trks/"
        ):
            if msg.get("detections") or msg.get("tracks"):
                detections[topic] += 1
        if mode == "ground-truth" and topic.startswith("/vision/crop_infs/"):
            slot, device = topic.rsplit("/", 1)[1].split("@")
            stamp = msg["camera_timestamp"]
            ns = stamp["secs"] * 1_000_000_000 + stamp["nsecs"]
            roots = json.loads((directory / "ground-truth" / f"{ns}.json").read_text())
            expected = roots[f"crop_{slot}_{device}"]
            actual = msg["detections"]
            checked[topic] += 1
            if len(actual) != len(expected) or any(
                det["class_label"] != plant["category"].upper()
                or det["keypoint"]["kp"]["frame"] != f"arm_{slot}"
                or math.dist(plant["xyz"], [det["keypoint"]["kp"][k] for k in "xyz"])
                > 1e-5
                for plant, det in zip(expected, actual)
            ):
                mismatches += 1
        if topic == "/drive" and abs(msg["lin"]) > 0.01:
            commands[topic] += 1
        if topic.startswith("/arm/") and "pitch" in msg and "yaw" in msg:
            commands[topic] += 1
        if topic == "/odom":
            odom_end = [msg["pose"][key] for key in ("x", "y")]
            if odom_start is None:
                odom_start = odom_end
        if topic == "/nav/goals" and msg["waypoints"]:
            goal = [msg["waypoints"][-1]["point"][key] for key in ("x", "y")]
    samples = [json.loads(line) for line in (directory / "articulation.jsonl").open()]
    moving = [s for s in samples if abs(s["drive"][0]) > 0.01]
    travel = math.dist(moving[0]["xyz"][:2], samples[-1]["xyz"][:2]) if moving else 0.0
    errors = []
    processes = directory / "processes.json"
    if processes.exists():
        for child in json.loads(processes.read_text()):
            if child["exit"] is not None and (child["name"] != "operator" or child["exit"] != 0):
                errors.append(f"{child['name']}@{child['device']} exited with {child['exit']}")
    if mismatches:
        errors.append(
            f"{mismatches} detection messages disagreed with the capture-time oracle"
        )
    if goal is None or odom_end is None or math.dist(odom_end, goal) > 0.3:
        errors.append("Waypoint outside arrival tolerance")
    if travel < 2.5:
        errors.append("Chassis traveled less than 2.5 m on the 3 m pass")
    for key in ("/drive_mux/state", "/arm_mux/state@1", "/arm_mux/state@2"):
        states = mux.get(key, [])
        if "AUTONOMY" not in states or states[states.index("AUTONOMY") :] != [
            "AUTONOMY",
            "NONE",
        ]:
            errors.append(
                f"{key} did not sustain autonomy through one selection and stop"
            )
    if not commands["/drive"]:
        errors.append("Missing selected drive commands")
    for dev in (1, 2):
        for slot in (0, 1):
            suffix = f"/{slot}@{dev}"
            if (
                not all(
                    detections[t + suffix]
                    for t in ("/vision/crop_infs", "/vision/crop_trks")
                )
                or not commands["/arm" + suffix]
            ):
                errors.append(
                    f"Missing native detections, tracks, or selected commands for {suffix}"
                )
    contacts = json.loads((directory / "blade-contacts.json").read_text())
    return dict(
        plant_observations=mode,
        oracle_messages_verified=sum(checked.values()) - mismatches,
        integration_passed=not errors,
        errors=errors,
        goal_odom_xy=goal,
        final_odom_xy=odom_end,
        physical_displacement_m=travel,
        odom_displacement_m=math.dist(odom_start, odom_end) if odom_start else None,
        selected_commands=commands,
        nonempty_perception_messages=detections,
        mux_states=mux,
        blade_contacts=Counter(e["category"] for e in contacts),
    )


if __name__ == "__main__":
    out = Path(sys.argv[1])
    result = summarize(out)
    print(json.dumps(result, indent=2))
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    sys.exit(0 if result["integration_passed"] else 1)
