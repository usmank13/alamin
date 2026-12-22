"""Scripted material-handling trial. Work-order coordinates are supplied to the controller."""
import argparse
import json
from pathlib import Path
from xml.etree import ElementTree as ET

from mobile_sensed_rebar_physics import MobileRebarWorld, make_mobile_scene, vec, RADIUS, TARGET_HEIGHT, mj, np

STOCK_X = [-.57, -.46, -.35]
DESTINATIONS = [1.50, 1.75, 2.]
CRADLE_X = -.22
CENTER_Y = .20
PICK_Z = .12
CARRY_Z = .19


def box(parent, name, xyz, size, color):
    return ET.SubElement(parent, "geom", name=name, type="box", pos=vec(xyz), size=vec(size), rgba=color)


def configure(world, chassis):
    for geom in list(world.findall("geom")):
        name = geom.get("name", "")
        if name.startswith(("rack_", "strip_rail_", "chair_", "gauge_", "prelaid_")):
            world.remove(geom)
    wood = ".55 .36 .18 1"
    metal = ".13 .37 .43 1"
    for j, y in enumerate([.02, .38]):
        h = (PICK_Z - RADIUS) / 2
        box(world, f"timber_{j}", [-.46, y, h], [.18, .027, h], wood)
        y = [-.04,.46][j]
        box(chassis, f"cradle_{j}", [CRADLE_X, y, CARRY_Z-RADIUS-.008], [.032,.015,.008], metal)
        for s in [-1,1]:
            box(chassis, f"lip_{j}_{s}", [CRADLE_X+s*.029,y,CARRY_Z-.005], [.004,.015,.012], metal)
    box(chassis, "crossmember", [CRADLE_X,.20,.157], [.016,.35,.012],metal)
    box(chassis, "cradle_hanger", [CRADLE_X,-.145,.303], [.016,.012,.15],metal)
    for i,x in enumerate(STOCK_X):
        b=world.find(f"body[@name='stock_{i}']")
        b.set("pos",vec([x,CENTER_Y,PICK_Z]))
        b.set("quat","1 0 0 0")
    for j,y in enumerate([-.015,.415]):
        z = TARGET_HEIGHT-2*RADIUS
        ET.SubElement(world,"geom",name=f"strip_rail_{j}",type="cylinder",fromto=vec([.76,y,z,1.67,y,z]),size=str(RADIUS),rgba=".43 .26 .19 1")
        for k,x in enumerate([.8,1.2,1.62]):
            h=(z-RADIUS)/2
            box(world,f"chair_{j}_{k}",[x,y,h],[.015,.027,h],metal)
        for i,distance in enumerate(DESTINATIONS):
            x=distance-.55
            ET.SubElement(world,"geom",name=f"gauge_{i}_{j}",type="cylinder",fromto=vec([x-.012,y,z,x+.012,y,z]),size=str(RADIUS+.0004),contype="0",conaffinity="0",rgba=".98 .8 .05 1")


class Shuttle(MobileRebarWorld):
    _make_scene=staticmethod(lambda seed: make_mobile_scene(seed, configure))

    def navigate(self,goal):
        while abs(goal-self._odometry())>.002:
            self.drive(np.clip(goal-self._odometry(),-1.55,1.55))

    def transfer(self,x,z,other_x,other_z):
        for height in [.30,z]:
            self.move([x,CENTER_Y,height])
        self.close()
        for target,height in [(x,.30),(other_x,.30),(other_x,other_z+.001)]:
            self.move([target,CENTER_Y,height])
        self.open()
        self.move([other_x,CENTER_Y,.30])

    def trial(self):
        carries=[]
        for i,(x,distance) in enumerate(zip(STOCK_X,DESTINATIONS)):
            self.navigate(0.)
            self.transfer(x,PICK_Z,CRADLE_X,CARRY_Z)
            t0=self._d.time
            self.navigate(distance)
            carries.append([t0,self._d.time])
            self.transfer(CRADLE_X,CARRY_Z,-.55,TARGET_HEIGHT)
        score=self.finish()
        # Reconstruct whether both cradle seats bore the free bar during travel.
        replay=mj.MjData(self._m)
        for i,(a,b) in enumerate(carries):
            seats={self._m.geom(f"cradle_{j}").id for j in (0,1)}
            bar=self._m.geom(f"stock_{i}_steel").id
            supported=[]
            for t,(q,v,u) in zip(self._times,self._history):
                if a<=t<=b:
                    replay.qpos[:]=q;replay.qvel[:]=v;replay.ctrl[:]=u
                    mj.mj_forward(self._m,replay)
                    contacts={g for c in replay.contact if bar in (c.geom1,c.geom2) for g in (c.geom1,c.geom2)}
                    supported.append(seats<=contacts)
            score["stations"][i]["cradle_contact_fraction_while_driving"]=float(np.mean(supported))
        score["success"]=bool(score["stations_passed"]==3 and all(s["cradle_contact_fraction_while_driving"]>.95 for s in score["stations"]) and not any(score["warnings"]))
        fwd=self._m.jnt_qposadr[self._m.joint("forward_slide").id]
        travel=np.array([q[fwd] for q,v,u in self._history])
        score["total_base_path_m"]=float(abs(np.diff(travel)).sum())
        return score


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--video",action="store_true")
    args=parser.parse_args()
    args.out.mkdir(exist_ok=False,parents=True)
    sim=Shuttle(7319)
    if args.video:
        sim._trace_file = args.out/"shuttle_physics.npz"
    try:
        score=sim.trial()
        (args.out/"score.json").write_text(json.dumps(score,indent=2))
        print([(s["xy_error_mm"],s["cradle_contact_fraction_while_driving"]) for s in score["stations"]])
    finally:
        sim.shutdown()
    if args.video:
        from render_mobile_strip import main as render
        render(sim._trace_file,args.out/"shuttle.mp4",4.,sim._make_scene,
               "Gen 3  /  Shared rebar laydown and placement")
