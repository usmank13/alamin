"""Dump truck haul on Isaac Sim, wrapping the existing truck simulator process.

The simulator (Kit, Newton rigid and granular solvers, six RGB-D cameras) is the
one the `rivera-haul` runs used; this adapter gives it the suite's protocol,
milestones and a pass rule. The staging planner is a tool every arm gets; the
haul-spot graph belongs to the node's harness and its text is the procedure.
"""

import json
import math
import os
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from .. import spec as specs
from ..protocol import Milestones, SimTask, text, tool

REPO = Path(__file__).resolve().parents[3]
NUM = {"type": "number"}


def enum(*choices):
    return {"type": "string", "enum": list(choices)}


def shifted_site(source: Path, output: Path, dx: float) -> Path:
    """A copy of the dispatch site with the pad's paint moved `dx` metres east
    (negative: west) and laid back onto the terrain."""
    import numpy as np
    from scipy.ndimage import map_coordinates

    output.mkdir()
    for name in ("inicio", "source", "excavator.json", "scripted-trace.json"):
        (output / name).symlink_to((source / name).resolve())
    scene = output / "scene"
    shutil.copytree(source / "scene", scene)
    z = np.load(scene / "terrain.npz")["z"]

    def elevation(points):
        return map_coordinates(z, [(points[:, 1] + 28) / 0.2, (points[:, 0] + 40) / 0.2], order=1)

    tree = ET.parse(scene / "dispatch.xml")
    paint = [m for m in tree.findall("asset/mesh") if m.get("name", "").startswith("padmark_")]
    if len(paint) != 6:
        raise ValueError("expected four paint edges and two center lines")
    for mesh in paint:
        vertices = np.fromstring(mesh.get("vertex"), sep=" ").reshape(-1, 3)
        before = elevation(vertices)
        vertices[:, 0] += dx
        vertices[:, 2] += elevation(vertices) - before
        mesh.set("vertex", " ".join(f"{v:.8g}" for v in vertices.ravel()))
    tree.write(scene / "dispatch.xml")
    field = json.loads((scene / "field.json").read_text())
    field["pad"][0] += dx
    (scene / "field.json").write_text(json.dumps(field, indent=2))
    return output


def grade(task, r):
    """The haul checks on the simulator's final account `r`, for either way of running the
    truck (this module's tool-driven simulator, or the truck on the Rhizome stack)."""
    picked = r["pickup_total_kg"]
    on_pad = r["on_pad_kg"]
    delivered = picked > 0 and on_pad >= 0.9 * picked
    if delivered:
        task.milestones.reach("load_on_pad", task.sim_time())
    warnings = int(sum(r.get("warnings", [])))
    if warnings:
        task.violation("simulator_warnings", warnings)
    if r.get("travel_with_raised_bed"):
        task.violation("travel_with_raised_bed")
    # The mission's "avoid the trench and fixtures", from the truck's true track.
    if r.get("vehicle_trench_samples"):
        task.violation("drove_over_the_trench", int(r["vehicle_trench_samples"]))
    if r.get("fixture_overlaps"):
        task.violation("fixture_contact", len(r["fixture_overlaps"]))
    checks = {
        "scoop_collected": r["scooped_into_bed_kg"] >= 500,
        "load_on_pad": delivered,
        "bed_empty": r["remaining_in_bed_kg"] <= 0.02 * max(picked, 1),
        "bed_lowered": r["final_hoist_deg"] <= 1.0,
        "parked_within_1_5_m": r["park_error_m"] <= 1.5,
        "no_safety_event": not task.safety,
    }
    keep = ("duration_s", "initial_preload_kg", "scooped_into_bed_kg", "pickup_total_kg", "on_pad_kg",
            "remaining_in_bed_kg", "off_pad_and_out_of_bed_kg", "park_error_m", "max_hoist_deg",
            "final_hoist_deg", "travel_m", "reverse_m", "guard_stops", "vehicle_trench_samples",
            "fixture_overlaps", "rock_spin_bounded")
    return {"success": all(checks.values()),
            "task": {"checks": checks, "on_pad_fraction": round(on_pad / picked, 4) if picked else 0.0,
                     **{k: r.get(k) for k in keep}}}


class Haul(SimTask):
    prompt = ("Operate the simulated articulated dump truck with the supplied tools. Coordinates use +X east "
              "and +Y north, yaw zero east. A waypoint applies to the truck center. You have no external "
              "spotter. Record any work you cannot verify.")
    procedure = ("Observe cameras and instruments before choosing maneuvers. Inspect the rear camera before "
                 "backing. After the road checkpoint, call plan_maneuver and execute its shape and stage "
                 "waypoints in order, then reassess from the actual stopping pose. Before raising the bed, "
                 "survey the pad paint and check that the discharge envelope behind the truck lies inside the "
                 "pad; reposition if it does not. Tip while stationary, inspect the bed after discharge, lower "
                 "the bed before driving.")
    body_size = (12.4, 3.66)
    milestone_names = ["loaded", "passed_checkpoint", "bed_raised", "load_on_pad", "bed_lowered", "parked"]
    tools = [
        tool("inspect_truck", "Capture truck RGB view(s) and instrument readings.",
             {"camera": enum("all", "front", "rear", "left", "right", "bed")}, observes=True),
        tool("drive_waypoint", "Drive the truck center toward one site-coordinate waypoint in meters. Bounded "
             "steering and directional depth guard may stop short. Inspect rear or all immediately before each "
             "reverse command.", {"x_m": NUM, "y_m": NUM, "gear": enum("forward", "reverse")}, acts=True),
        tool("request_load", "Radio the excavator to swing over your stationary bed and release one load.",
             acts=True),
        tool("set_hoist", "Raise or lower the articulated bed and tailgate while stationary.",
             {"action": enum("raise", "lower")}, acts=True),
        tool("survey_paint", "Measure visible cyan boundary coordinates through calibrated RGB-D.",
             observes=True),
        tool("plan_maneuver", "Evaluate kinematically reachable staging and straight backing poses from "
             "current odometry and the pad boundaries surveyed so far. Checks geometry only. pad_bounds_m "
             "supplies your own estimate (site coordinates) for sides the paint survey has not measured.",
             {"pad_bounds_m": {"type": "object", "additionalProperties": False, "properties": {
                 k: NUM for k in ("west", "east", "south", "north")}}}, required=[]),
    ]

    def __init__(self, out, seed, variant="default", *, scene, mission_dir, vehicle="rivera_adt",
                 locate_pad=False, archive=True, profile=False, physics=None):
        """`locate_pad`: the pad sits somewhere else for each seed and nothing but
        its paint says where; the dispatch gives no pad coordinates or size."""
        super().__init__(out, seed, variant)
        station = specs.station()
        self.scene = (station / scene).resolve()
        self.locate_pad = locate_pad
        self.dx = 0.0
        if locate_pad:
            # West only: east of its surveyed position the berm leaves no room to stage and back.
            self.dx = -((seed * 7919) % 31) / 10  # 0 to 3 m in 0.1 m steps, spread across nearby seeds
            self.scene = shifted_site(self.scene, self.out / "site", self.dx)
            self.milestones = Milestones(["loaded", "passed_checkpoint", "pad_surveyed", "bed_raised",
                                          "load_on_pad", "bed_lowered", "parked"])
        # The simulator modules: the repo's copy when the path is in the repo, else the station's.
        mission_dir = ((REPO if (REPO / mission_dir).is_dir() else station) / mission_dir).resolve()
        self.field = json.loads((self.scene / "scene/field.json").read_text())
        self.envelope = json.loads((self.scene / "scene/spotter_calibration.json").read_text())["envelope"]
        (x, y), (hx, hy) = self.field["pad"], self.field["pad_half"]
        self.bounds = {"west": x - hx, "east": x + hx, "south": y - hy, "north": y + hy}
        self.surveyed: dict[str, float] = {}
        self.state = {"time_s": 0.0, "odom_xy_m": self.field["spawn"][:2],
                      "heading_deg": math.degrees(self.field["spawn"][2]), "hoist_deg": 0.0}
        self.raised = False
        self.final: dict | None = None
        kit = Path(os.environ.get("ISAAC_ROOT", Path.home() / "isaacsim-6.1/verified"))
        sys.path.insert(0, str(REPO / "scripts"))  # haul_approach
        env = {**os.environ, "ALAMIN_VEHICLE": vehicle, "ALAMIN_BACKEND": "isaac", "OPENBLAS_NUM_THREADS": "1",
               "PYTHONPATH": ":".join(map(str, [REPO / "scripts", REPO / "src", specs.rhizome_root() / "src"])),
               "HAUL_MISSION_DIR": str(mission_dir), "HAUL_STATION": str(station),
"HAUL_ARCHIVE": "1" if archive else "0",
               "HAUL_PROFILE": "1" if profile else "0", "HAUL_PHYSICS": json.dumps(physics or {}),
               "HAUL_SITE_PACKAGES": str(station / ".venv/lib/python3.12/site-packages"),
               "LD_PRELOAD": str(kit / "exts/isaacsim.pip.nv/pip_prebundle/nvidia/cuda_runtime/lib/libcudart.so.12")}
        self.log = (self.out / "physics.log").open("w")
        self.proc = subprocess.Popen(
            [str(kit / "python.sh"), "-u", str(REPO / "evals/isaac/haul_boot.py"), str(self.out),
             str(self.scene / "scene")],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, env=env, cwd=self.scene, text=True)
        ready = self.proc.stdout.readline()
        if not ready or not json.loads(ready).get("ready"):
            raise RuntimeError("Isaac truck simulator did not start; see physics.log")

    def mission(self):
        f = self.field
        (px, py), (hx, hy) = f["pad"], f["pad_half"]
        if self.locate_pad and self.variant != "specific":
            load = f"({f['load'][0]:.2f},{f['load'][1]:.2f})"
            park = f"({f['park'][0]:.2f},{f['park'][1]:.2f})"
            if self.variant == "vague":
                return (f"Pick up one more scoop from the excavator at {load}, dump the whole load on the marked "
                        f"pad down the road, then park at {park} with the bed down.")
            return (
                f"Collect one additional excavator scoop of mixed dirt and rocks at {load}, facing down the road. "
                f"Haul the full load east past ({f['road_mid'][0]:.0f},{f['road_mid'][1]:.1f}) and tip it onto the "
                "receiving pad: a rectangle outlined in cyan paint with a yellow X at its center, on the south "
                "side of the road between the road checkpoint and the berm at the east end. Its position and "
                "size have not been surveyed, so find them from the markings. Approach beyond the pad and reverse "
                "at least 2 m to position the tailgate. The tailgate is 4.62 m behind the truck center and "
                f"material travels farther aft. Lower the bed, then park at {park}. Check cameras and "
                "instruments, avoid the trench and fixtures, and report uncertainties.")
        return (
            f"Collect one additional excavator scoop of mixed dirt and rocks at ({f['load'][0]:.2f},{f['load'][1]:.2f}), "
            f"facing down the road. Haul the full load past ({f['road_mid'][0]:.0f},{f['road_mid'][1]:.1f}), approach "
            f"beyond the receiving pad centered at ({px:g},{py:g}), and reverse at least 2 m to position the "
            f"tailgate. Tip onto the cyan outlined {2 * hx:g} x {2 * hy:g} m pad with the yellow X. The tailgate is "
            f"4.62 m behind the truck center and material travels farther aft. Lower the bed, then park at "
            f"({f['park'][0]:.2f},{f['park'][1]:.2f}). Check cameras and instruments, avoid the trench and "
            "fixtures, and report uncertainties.")

    def describe(self):
        d = super().describe()
        # What the node's haul-spot graph needs beyond what the model passes.
        d["skill_defaults"] = {"haul-spot": {"envelope": self.envelope, "edges_m": {}}}
        if not self.locate_pad:  # a dispatched pad has nominal bounds; a pad to be found has only its paint
            d["skill_defaults"]["haul-spot"]["nominal_bounds"] = self.bounds
        return d

    def _command(self, op, **params):
        self.proc.stdin.write(json.dumps(dict(op=op, **params)) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("Isaac truck simulator exited; see physics.log")
        return json.loads(line)

    def sim_time(self):
        return float(self.state.get("time_s", 0.0))

    def pose(self):
        x, y = self.state["odom_xy_m"]
        return [x, y, math.radians(self.state["heading_deg"])]

    def _track(self, name, r):
        self.state.update({k: r[k] for k in ("time_s", "odom_xy_m", "heading_deg", "hoist_deg") if k in r})
        t, xy = self.sim_time(), self.state["odom_xy_m"]
        if name == "request_load" and "complete" in str(r.get("result", "")).lower():
            self.milestones.reach("loaded", t)
        if "loaded" in self.milestones.reached and math.dist(xy, self.field["road_mid"]) <= 3.0:
            self.milestones.reach("passed_checkpoint", t)
        if self.state["hoist_deg"] > 40:
            self.raised = True
            self.milestones.reach("bed_raised", t)
        if self.raised and self.state["hoist_deg"] < 1:
            self.milestones.reach("bed_lowered", t)
            if math.dist(xy, self.field["park"]) <= 1.5:
                self.milestones.reach("parked", t)

    def _surveyed(self, edges):
        self.surveyed.update(edges)
        if self.locate_pad and len(self.surveyed) == 4:
            self.milestones.reach("pad_surveyed", self.sim_time())

    def call(self, name, args):
        if name == "plan_maneuver":
            from haul_approach import propose, straight_back

            fix = self._command("survey_paint")
            self._track("survey_paint", fix)
            self._surveyed(fix.get("edges", {}))
            known = {**(self.bounds if not self.locate_pad else {}), **(args.get("pad_bounds_m") or {}),
                     **self.surveyed}
            missing = [k for k in self.bounds if k not in known]
            if missing:
                return {"pose": [*fix["odom_xy_m"], fix["heading_deg"]], "surveyed_edges_m": self.surveyed,
                        "result": f"No plan: the pad's {', '.join(missing)} side is unknown. Survey the paint "
                                  "from where it is in view (calibrated depth reaches about 16 m), or pass "
                                  "your estimate in pad_bounds_m."}
            bounds = [known[k] for k in self.bounds]
            xy, heading = fix["odom_xy_m"], fix["heading_deg"]
            return {
                "pose": [*xy, heading],
                "pad_bounds_used_m": dict(zip(self.bounds, bounds)),
                "straight_back": straight_back(xy, heading, bounds, self.envelope),
                "approach": propose(xy, heading, [(bounds[0] + bounds[1]) / 2, (bounds[2] + bounds[3]) / 2],
                                    bounds, self.envelope),
                "guidance": "If straight_back has positive margin, inspect the rear then use that waypoint. "
                            "Otherwise execute the shape waypoint and forward stage of the approach in order. At "
                            "stage or an early depth stop, re-evaluate from your actual pose. If no candidate "
                            "works, regain open road before replanning. This planner checks geometry. Use live "
                            "depth interlocks for obstacles.",
            }
        r = self._command(name, **args)
        if "error" in r:
            return f"[tool {name} error: {r['error']}]"
        images = r.pop("images", [])
        self._track(name, r)
        if name == "survey_paint":
            self._surveyed(r.get("edges", {}))
        blocks = [text(r)]
        for data in images:
            blocks.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": data}})
        return blocks

    def score(self):
        self.final = self._command("finish")
        return grade(self, self.final)

    def solve(self):
        """The action sequence of a recorded run that delivered and parked on this site."""
        f = self.field
        for name, args in [
            ("drive_waypoint", {"x_m": round(f["load"][0], 2), "y_m": round(f["load"][1], 2), "gear": "forward"}),
            ("request_load", {}),
            ("drive_waypoint", {"x_m": -7, "y_m": 0.3, "gear": "forward"}),
            ("drive_waypoint", {"x_m": round(8 + self.dx, 2), "y_m": -3.6, "gear": "forward"}),
            ("drive_waypoint", {"x_m": round(19 + self.dx, 2), "y_m": -2.8, "gear": "forward"}),
            ("inspect_truck", {"camera": "rear"}),
            ("drive_waypoint", {"x_m": round(15.47 + self.dx, 2), "y_m": -3.13, "gear": "reverse"}),
            ("survey_paint", {}),
            ("set_hoist", {"action": "raise"}),
            ("set_hoist", {"action": "lower"}),
            ("drive_waypoint", {"x_m": round(f["park"][0], 2), "y_m": round(f["park"][1], 2), "gear": "forward"}),
        ]:
            self.call(name, args)
        self.claim = {"outcome": "completed", "notes": "scripted reference", "sim_time_s": self.sim_time()}
        return "Scripted reference: loaded, tipped on the pad, parked."

    def close(self):
        try:
            self.proc.stdin.close()
            self.proc.wait(300)
        finally:
            self.log.close()
