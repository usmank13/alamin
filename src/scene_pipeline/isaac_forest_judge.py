"""The forest task's ground truth inside the Isaac loop: the drum, what it cut, what the
machine struck.

Runs in the simulator process (sim_harness.runtime), never on the stack's side:

- the drum motor: the tool head's on/off command arrives as a "drum" packet on the
  setpoints socket (the machine's tool controller, scripts/forest_isaac_nodes.py); an
  on command older than `COMMAND_TTL_S` is dropped, as a tool controller's watchdog would;
- every `period_s` of simulated time the drum's true pose and speed go to
  `drum.jsonl` and through the cut model the MuJoCo task scores with
  (scene_pipeline.forest_cut.CutModel); a plant that is cut is hidden on the stage, so
  the cameras see the treated ground;
- PhysX contact reports between any link of the carrier and a retained trunk or rock
  go to `forest-events.jsonl`.

`forest-score.json` is rewritten as events happen and once a simulated second. The
task scores by replaying `drum.jsonl` through the same cut model and compares.
"""

import json
import time

import numpy as np

COMMAND_TTL_S = 0.5


def _rotation(q_xyzw):
    x, y, z, w = (float(v) for v in q_xyzw)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


class ForestJudge:
    def __init__(self, field_dir, forest, joints, setpoints, stage, out_dir, timestep, period_s=0.05, feedback=None):
        from .forest_cut import CutModel

        self.cut = CutModel.from_field(field_dir, forest["cutter_radius_m"], forest["cutter_half_width_m"])
        self.cut.on_cut = self._hide
        self.forest = forest
        self.stage = stage
        self.setpoints = setpoints
        self.art = joints.articulation
        self.drum = joints.index(forest["drum_joint"])
        self.rotor = self.art.link_reader([forest["cutter_body"]])
        self.site = np.array(forest["cutter_in_body_m"], dtype=float)
        self.axis = np.array(forest["cutter_axis_in_body"], dtype=float)
        self.speed = float(forest["drum_speed_rad_s"])
        self.stride = max(1, round(period_s / timestep))
        self.timestep = timestep
        self.tick = 0
        self.on = None
        self.out = out_dir
        self.trace = (out_dir / "drum.jsonl").open("w", buffering=1)
        self.events = (out_dir / "forest-events.jsonl").open("w", buffering=1)
        self.written = (0, 0, 0.0)
        self.retained = forest["retained_root"].rstrip("/") + "/"
        self.sim_s = 0.0
        # The tool head's encoder and the simulator's clock, for the machine's tool controller.
        import socket

        self.feedback = feedback
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        self.sock.setblocking(False)
        self.subscription = None
        try:
            from omni.physx import get_physx_simulation_interface

            self.subscription = get_physx_simulation_interface().subscribe_contact_report_events(self._contacts)
        except Exception as error:  # scored as unavailable, never as zero contacts
            self.events.write(json.dumps(dict(type="contact_reports_unavailable", error=str(error))) + "\n")
        self.contact_reports = self.subscription is not None
        self._write()

    def _hide(self, index, t):
        from pxr import UsdGeom

        prim = self.stage.GetPrimAtPath(f"{self.forest['fuel_root']}/{self.cut.ids[index]}")
        if prim:
            UsdGeom.Imageable(prim).MakeInvisible()

    def _contacts(self, headers, data):
        from pxr import PhysicsSchemaTools

        for h in headers:
            paths = [str(PhysicsSchemaTools.intToSdfPath(p)) for p in (h.collider0, h.collider1)]
            hit = [p for p in paths if p.startswith(self.retained)]
            if not hit:
                continue
            # A report can come from the contact offset alone; a touch has depth or impulse.
            points = data[h.contact_data_offset:h.contact_data_offset + h.num_contact_data]
            touching = any(c.separation <= 0.0 or any(abs(v) > 0 for v in c.impulse) for c in points)
            if not touching:
                continue
            name = hit[0][len(self.retained):].split("/")[0]
            if name not in self.cut.struck:
                other = next(p for p in paths if p not in hit)
                self.cut.strike(name, self.sim_s)
                self.events.write(json.dumps(dict(t=round(self.sim_s, 3), type="protected_contact", id=name,
                                                  with_=other)) + "\n")

    def command(self):
        msg = self.setpoints.commands.get("drum")
        return bool(msg and msg["value"] and 0 <= time.monotonic() - msg["time"] < COMMAND_TTL_S)

    def step(self, sim_s):
        """After each physics step."""
        self.sim_s = sim_s
        self.tick += 1
        if self.tick % self.stride:
            return
        on = self.command()
        if on != self.on:
            self.on = on
            self.art.view.set_dof_velocity_targets(np.array([[self.speed if on else 0.0]], dtype=np.float32),
                                                   dof_indices=[self.drum])
        t = self.rotor()[0]
        R = _rotation(t[3:7])
        pos, axis = t[:3] + R @ self.site, R @ self.axis
        rate = float(self.art.get_joint_velocities(joint_indices=[self.drum])[0])
        if self.feedback is not None:
            try:
                self.sock.sendto(json.dumps(dict(drum_rad_s=rate, sim_s=sim_s)).encode(), str(self.feedback))
            except OSError:
                pass  # nobody listening yet
        cutting = on and abs(rate) >= self.cut.min_speed
        before = len(self.cut.cleared)
        self.cut.sweep(sim_s, pos, axis, cutting)
        self.trace.write(json.dumps(dict(t=round(sim_s, 4), pos=[round(float(v), 5) for v in pos],
                                         axis=[round(float(v), 6) for v in axis], rad_s=round(rate, 3),
                                         on=bool(on))) + "\n")
        state = (len(self.cut.cleared), len(self.cut.struck), sim_s)
        if state[:2] != self.written[:2] or sim_s - self.written[2] >= 1.0 or len(self.cut.cleared) != before:
            self._write()

    def _write(self):
        s = self.cut.score()
        s.update(sim_s=round(self.sim_s, 3), contact_reports=self.contact_reports, drum_on=bool(self.on),
                 treated_cells=len(self.cut.cells))
        tmp = self.out / "forest-score.tmp"
        tmp.write_text(json.dumps(s))
        tmp.replace(self.out / "forest-score.json")
        self.written = (len(self.cut.cleared), len(self.cut.struck), self.sim_s)

    def close(self):
        self._write()
        self.trace.close()
        self.events.close()
        self.subscription = None
