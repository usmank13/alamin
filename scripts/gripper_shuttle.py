"""Replay the shared-laydown shuttle while carrying short bars in the left gripper."""
import argparse
import json
from pathlib import Path

from laydown_shuttle import (CENTER_Y, DESTINATIONS, PICK_Z, STOCK_X, TARGET_HEIGHT,
                            Shuttle, configure, make_mobile_scene, mj, np)

CARRY = np.array([-.45, CENTER_Y, .30])


def configure_gripper_scene(world, chassis):
    configure(world, chassis)
    for geom in list(chassis.findall("geom")):
        if geom.get("name","").startswith(("cradle_", "lip_","crossmember")):
            chassis.remove(geom)


class GripperShuttle(Shuttle):
    _make_scene = staticmethod(lambda seed: make_mobile_scene(seed, configure_gripper_scene))
    carrying = False

    def _check_drive_pose(self):
        if not self.carrying:
            return super()._check_drive_pose()
        if np.linalg.norm(self._encoder_fk()[0]-CARRY) > .01:
            raise ValueError("Arm did not reach its carry pose")
        if self._d.ctrl[self._grip] != 255:
            raise ValueError("Gripper is not commanded closed")

    def trial(self):
        loaded_legs = []
        for x, distance in zip(STOCK_X, DESTINATIONS):
            self.navigate(0.)
            self.move([x,CENTER_Y,.30])
            self.move([x,CENTER_Y,PICK_Z])
            reading = self.close()
            if not .45 < reading["jaw_driver_rad"] < .76:
                raise ValueError("Initial close missed the stock")
            self.move([x,CENTER_Y,.30])
            self.move(CARRY)
            self.carrying = True
            departure = self._d.time
            self.navigate(distance)
            loaded_legs.append((departure,self._d.time))
            self.carrying = False
            self.move([-.55,CENTER_Y,.30])
            self.move([-.55,CENTER_Y,TARGET_HEIGHT+.001])
            self.open()
            self.move([-.55,CENTER_Y,.30])
        score = self.finish()
        replay = mj.MjData(self._m)
        pads = {"left_left_pad","left_right_pad"}
        for i,(start,end) in enumerate(loaded_legs):
            bar = self._m.geom(f"stock_{i}_steel").id
            supported, relative, others = [], [], set()
            for t,(q,v,u) in zip(self._times,self._history):
                if start <= t <= end:
                    replay.qpos[:],replay.qvel[:],replay.ctrl[:] = q,v,u
                    mj.mj_forward(self._m,replay)
                    bodies = {self._m.body(self._m.geom_bodyid[g]).name
                              for c in replay.contact if bar in (c.geom1,c.geom2)
                              for g in (c.geom1,c.geom2) if g != bar}
                    others.update(bodies-pads)
                    supported.append(pads <= bodies)
                    relative.append(replay.site_xmat[self._arm.site].reshape(3,3).T @
                                    (replay.geom_xpos[bar]-replay.site_xpos[self._arm.site]))
            score["stations"][i].update(
                bilateral_carry_fraction=float(np.mean(supported)),
                other_bar_contacts_during_drive=sorted(others),
                max_center_slip_mm=float(1000*np.linalg.norm(np.array(relative)-relative[0],axis=1).max()))
        forward = self._m.jnt_qposadr[self._m.joint("forward_slide").id]
        travel = [q[forward] for q,v,u in self._history]
        score["total_base_path_m"] = float(abs(np.diff(travel)).sum())
        score["success"] = bool(score["stations_passed"]==3 and not any(score["warnings"])
                                and all(s["bilateral_carry_fraction"]==1 and not s["other_bar_contacts_during_drive"]
                                        for s in score["stations"]))
        return score


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    args.out.mkdir(exist_ok=False,parents=True)
    sim=GripperShuttle(7319)
    sim._trace_file=args.out/"physics.npz"
    try:
        score=sim.trial()
        (args.out/"score.json").write_text(json.dumps(score,indent=2))
    finally:
        sim.shutdown()
    from render_mobile_strip import main as render
    render(sim._trace_file,args.out/"gripper-carry.mp4",3.,sim._make_scene,"Gen 3  /  Gripper carry from shared laydown")
