import base64
import io
import json
import math
import socket
import sys
from pathlib import Path
from PIL import Image
from scene import controller, reset, EPISODES
from interface import ACTIONS, PROCEDURE


def run(index, out):
    out.mkdir(parents=True, exist_ok=False)
    ep = EPISODES[28 if index == 128 else index]
    recall = index in (67, 128)
    goals = [ep["object_type"]] + (["GarbageCan"] if recall else [])
    if index == 128:
        goals = ["Desk", "CellPhone"]
    mission = (
        f"Find the {goals[0]} in this apartment. "
        + ("Expect a second request after the first stop. " if recall else "")
        + PROCEDURE
        + " You have 48 primitive actions per goal."
    )
    if index == 128:
        mission = (
            "Begin by inspecting the starting view. Drive to the desk: turn left four 30-degree ticks, then move forward eight 0.25 m steps. Stop at the desk for a second request. "
            + PROCEDURE
            + " You have 48 primitive actions per goal."
        )
    (out / "mission.txt").write_text(mission)
    c = controller()
    try:
        ev = reset(c, ep)
        origin = ev.metadata["agent"]["position"]
        trace = []
        legs = []
        step = leg = leg_start = 0
        distance = 0.0
        done = False
        reason = "agent finished"

        def visible():
            return [o["objectType"] for o in ev.metadata["objects"] if o["visible"]]

        def pose():
            a = ev.metadata["agent"]
            return (
                a["position"]["z"] - origin["z"],
                origin["x"] - a["position"]["x"],
                math.radians(-a["rotation"]["y"]),
            )

        def observation(action, message=""):
            path = out / f"frame-{step:03}.jpg"
            Image.fromarray(ev.frame).save(path, quality=85)
            x, y, yaw = pose()
            sensor = dict(x=x, y=y, yaw=yaw)
            tmp = out / "pose.tmp"
            tmp.write_text(json.dumps(sensor))
            tmp.replace(out / "pose.json")
            trace.append(
                dict(
                    step=step,
                    action=action,
                    leg=leg,
                    visible=visible(),
                    sensor=sensor,
                    frame=path.name,
                    path_m=distance,
                )
            )
            text = dict(
                goal=goals[leg],
                odom_m=[round(x, 2), round(y, 2)],
                yaw_deg=round(math.degrees(yaw)),
                steps_left=48 - (step - leg_start),
                message=message,
                episode_ended=done,
            )
            return [
                dict(
                    type="image",
                    source=dict(
                        type="base64",
                        media_type="image/jpeg",
                        data=base64.b64encode(path.read_bytes()).decode(),
                    ),
                ),
                dict(type="text", text=json.dumps(text)),
            ]

        def end_leg(success, why):
            legs.append(
                dict(
                    goal=goals[leg],
                    success=success,
                    actions=step - leg_start,
                    distance_m=distance - sum(row["distance_m"] for row in legs),
                    reason=why,
                )
            )

        observation("initial")
        if recall:
            assert goals[1] in visible()
        with socket.socket(socket.AF_UNIX) as server:
            server.bind(str(out / "bench.sock"))
            server.listen()
            while True:
                conn, _ = server.accept()
                with conn, conn.makefile("rwb") as wire:
                    req = json.loads(wire.readline())
                    op = req["op"]
                    if op == "finish":
                        if not done:
                            end_leg(False, "agent finished without Stop")
                        (out / "reply.txt").write_text(req.get("reply", ""))
                        wire.write(b'"ok"\n')
                        break
                    if done:
                        result = [
                            dict(type="text", text="Episode ended. Finish your turn.")
                        ]
                    elif op == "inspect":
                        result = observation(op)
                    else:
                        action = req.get("action")
                        count = req.get("count", 1)
                        if (
                            action not in ACTIONS
                            or type(count) != int
                            or not 1 <= count <= 4
                        ):
                            result = [
                                dict(type="text", text="Invalid action or count.")
                            ]
                        else:
                            msg = ""
                            for _ in range(count):
                                old = pose()
                                step += 1
                                if action == "Stop":
                                    success = goals[leg] in visible()
                                    end_leg(success, "Stop")
                                    if success and leg + 1 < len(goals):
                                        leg += 1
                                        leg_start = step
                                        msg = (
                                            "New request: return to the "
                                            + goals[leg]
                                            + " you saw earlier."
                                        )
                                    else:
                                        done = True
                                        msg = "Episode ended."
                                    break
                                ev = c.step(action=action)
                                distance += math.dist(old[:2], pose()[:2])
                                if step - leg_start >= 48:
                                    done = True
                                    end_leg(False, "action budget")
                                    msg = "Episode ended."
                                    break
                                if not ev.metadata["lastActionSuccess"]:
                                    msg = "Motion blocked."
                                    break
                            result = observation(action, msg)
                    wire.write(json.dumps(result).encode() + b"\n")
        ref = ep["shortest_path_length"]
        first = legs[0]
        score = dict(
            episode=ep["id"],
            custom_return=recall,
            legs=legs,
            all_goals=len(legs) == len(goals) and all(l["success"] for l in legs),
            first_goal_spl=(
                None
                if index == 128
                else (ref / max(ref, first["distance_m"]) if first["success"] else 0)
            ),
            steps=step,
            path_m=distance,
        )
        (out / "score.json").write_text(json.dumps(score, indent=2))
        (out / "trace.json").write_text(json.dumps(trace, indent=2))
    finally:
        c.stop()


if __name__ == "__main__":
    run(int(sys.argv[2]), Path(sys.argv[3]).resolve())
