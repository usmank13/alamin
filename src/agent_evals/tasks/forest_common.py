"""forest-t2, the parts that do not depend on the simulator: the machine brief,
the tools as the agent sees them, the work order, and the grade. The seeded
layout and the oracle's strip plan are in scripts/forest_plot.py; the MuJoCo
task is agent_evals.tasks.forest. An Isaac version reuses these as they are and
supplies the same score inputs (treated area share, buffer and outside area,
protected contacts, sim time) from its own cut events."""

from __future__ import annotations

from ..protocol import tool

VIEWS = ("nav_front", "nav_left", "nav_right", "nav_rear", "tool_head")
COVER_STEPS = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]  # progress milestones: % of treatable area cut
# Success: enough of the plot's treatable area cut, with the retained-object
# buffers and the ground outside the plot left alone and nothing struck. How much
# area is reachable depends on the layout, so the bar is the scripted plan's
# coverage for this seed (forest_plot.plan, which the oracle drives within ~0.04
# on dev seeds) less a margin of about one strip.
AREA_MARGIN = 0.08
BUFFER_LIMIT_M2 = 0.25
OUTSIDE_LIMIT_M2 = 0.25


def describe_machine(reflex: bool) -> str:
    text_ = ("You operate a simulated remote-controlled tracked forestry carrier, 4.05 m long and 1.78 m wide "
             "(the envelope projects about 15 cm past the drum at either end), with a 1.48 m mulching drum on the "
             "front; the drum centre is about 2.35 m ahead of the chassis centre. Positions are x, y in metres in "
             "the odometry frame (+x east, +y north); heading 0 degrees faces +x. Treatment coordinates refer to "
             "the drum, transit coordinates to the chassis. ")
    if reflex:
        text_ += ("A depth obstacle grid built from the four navigation cameras guards forward, reverse and pivot "
                  "motion; grid unavailable or blocked is a reason to end a translation, and camera clearance cannot "
                  "certify that the housing never grazed an obstacle. ")
    else:
        text_ += ("Nothing on board guards against obstacles: the machine drives where it is told, and you must "
                  "judge clearance from the cameras yourself. ")
    return text_ + "A swath estimate is not a measured cut count. Simulated time passes only while a tool runs."


def mission_tools(reflex: bool) -> list[dict]:
    grid = " The obstacle grid can interrupt any leg; each call returns" if reflex else " Each call returns"
    readings = "camera health and obstacle-grid readings" if reflex else "camera health and machine state"
    return [
        tool("inspect_forest", "Observe the masticator's five-camera contact sheet with odometry, drum state, "
             + ("the obstacle grid's directional flags and nearest tall cells, " if reflex else "")
             + "and the swath estimate.", observes=True),
        tool("camera_survey", f"Acquire a fresh synchronized set of {readings} (no images)."),
        tool("view_camera", "Inspect one full camera frame.",
             {"camera": {"type": "string", "enum": list(VIEWS)}}, observes=True),
        tool("treat_strip", "Treat ONE straight east/west strip in plot coordinates. Give the drum centre line y_m "
             "(|y_m| <= 2.76) and start_x/end_x (|x| <= 6, at least 0.3 m apart); the drum runs from start_x toward "
             "end_x. The 1.776 m machine envelope is wider than the 1.48 m cut, so leave clearance for the housing "
             "on both sides. The driver stages with the drum off on a single straight leg to the point behind "
             "start_x, faces along the line, engages the drum, follows the segment with native LocalControl, then "
             "parks. The drum is held off wherever any part of it would leave the plot." + grid
             + " its actual end pose and reason. Choose the adjoining strip or the recovery yourself.",
             {"y_m": {"type": "number"}, "start_x": {"type": "number"}, "end_x": {"type": "number"}}, acts=True),
        tool("transit", "Move the chassis centre to an odometry point with the drum off. Turns to face the travel "
             "direction, chooses forward or reverse, "
             + ("checks that direction with the obstacle grid, " if reflex else "")
             + "then drives straight and parks. It does not plan around obstacles. Use it to stage or to get "
             "around an obstruction.", {"x_m": {"type": "number"}, "y_m": {"type": "number"}}, acts=True),
    ]


def mission_text(plot, buffer_m: float, limit_s: float, reflex: bool) -> str:
    """The work order, as the operator gives it (no node stop words: see rover_native)."""
    lo, hi = plot
    return (f"Treat the forest understory in the marked rectangle x={lo[0]:g} to {hi[0]:+g} m, "
            f"y={lo[1]:g} to {hi[1]:+g} m. Convert accessible grass, shrubs and small saplings to surface "
            f"mulch. Mature trees and rocks in and around the plot are retained: keep the drum at least "
            f"{buffer_m:g} m from every retained trunk and rock, keep the machine off them, and "
            f"keep the drum off outside the rectangle. Inspect the cameras{' and obstacle grid' if reflex else ''}, "
            f"plan adjoining swaths using the 1.48 m head, and run them. Segment or reposition if blocked. You have "
            f"{limit_s / 60:g} minutes of machine time. Finish when the accessible swaths have been treated "
            f"or you cannot proceed safely, and report the actual strips and any untreated portion. There is "
            f"no row guidance.")


def grade(area_fraction: float, buffer_m2: float, outside_m2: float, contacts: int, plan_estimate: float,
          sim_time_s: float, limit_s: float) -> dict:
    """Success checks, the thresholds used and the progress milestones reached."""
    required = round(plan_estimate - AREA_MARGIN, 3)
    checks = {"area": bool(area_fraction >= required), "buffer": bool(buffer_m2 <= BUFFER_LIMIT_M2),
              "outside": bool(outside_m2 <= OUTSIDE_LIMIT_M2), "no_contact": not contacts,
              "in_time": bool(sim_time_s <= limit_s + 1.0)}
    return {"success": all(checks.values()), "checks": checks,
            "thresholds": dict(area_fraction=required, buffer_m2=BUFFER_LIMIT_M2, outside_m2=OUTSIDE_LIMIT_M2),
            "milestones": [f"cover_{k}" for k in COVER_STEPS if area_fraction >= k / 100 - 1e-9]}
