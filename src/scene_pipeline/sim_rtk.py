"""The rtk node's MAP->ODOM frame, built by its own code from simulated fixes
(scripts/isaac_weeding_nodes.py rtk).

On the robot, src/gps/rtk.main.py sets /frames/map from every usable fix (RTK_FIXED, or
FLOAT with map_filter.allow_float) with a valid baseline heading: `RtkNode.compute_frame`
aligns the rover antenna's MAP position (from the fix) and the antenna baseline's MAP
heading (the moving-base relative position) with the antenna's ODOM position and the
baseline's ODOM heading (placed through the transform graph), by pyzome.make_frame. It
keeps the last frame when a fix is not usable and clears it when /nav/route's origin
changes. Odometry's /pose/gps, nav_model's and ai_agent's MAP poses and navigation's
/pose/map all go through that frame.

The node cannot be imported here (it needs pyubx2 and a serial port), so `compute_frame`
is taken from the checkout's rtk.main.py source as written (`node_compute_frame`) and
called on a stand-in for the node (`NodeView`) holding what it reads: the antenna point
and baseline vector in ROBOT, a transform graph that places them in ODOM with the latest
/odom pose, and /nav/route's origin. MAP is the simulated world less the chassis's start
position (world axes).
"""

from __future__ import annotations

import ast
import math
from pathlib import Path


def node_compute_frame(root):
    """`RtkNode.compute_frame` from `<root>/src/gps/rtk.main.py`, as a plain function of
    (node, rtk), with that module's pyzome, geo and math. Raises if the node no longer has it."""
    import pyzome.core as pyzome
    from pyzome.core import geo

    path = Path(root) / "src/gps/rtk.main.py"
    tree = ast.parse(path.read_text())
    cls = next((n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "RtkNode"), None)
    fn = next((n for n in (cls.body if cls else []) if isinstance(n, ast.FunctionDef) and n.name == "compute_frame"),
              None)
    if fn is None:
        raise RuntimeError(f"{path}: RtkNode.compute_frame not found; the simulated RTK must follow the node")
    space = {"pyzome": pyzome, "geo": geo, "math": math}
    exec(compile(ast.Module([fn], []), str(path), "exec"), space)
    return space["compute_frame"]


class NodeView:
    """What compute_frame reads off the node: `rover_antenna` (Point, ROBOT),
    `baseline` (Vector base -> rover, ROBOT), `route.origin` (GPS) and
    `transforms(x, Frame.ODOM)`, here through the robot's pose in ODOM (`odom`: x, y, z,
    qw, qx, qy, qz, as /odom carries it), as the node's transform graph would place them."""

    def __init__(self, pyzome, rover, base, origin):
        self.pyzome = pyzome
        self.rover_antenna = pyzome.Point(x=rover[0], y=rover[1], z=rover[2], frame=pyzome.Frame.ROBOT)
        self.baseline = pyzome.Vector()
        self.baseline.frame = pyzome.Frame.ROBOT
        self.baseline.x, self.baseline.y, self.baseline.z = (rover[i] - base[i] for i in range(3))
        self.route = type("Route", (), {})()
        self.route.origin = pyzome.Point(x=origin[0], y=origin[1], z=0.0, frame=pyzome.Frame.GPS)
        self.odom = None

    def transforms(self, value, frame):
        """`value` (ROBOT) in ODOM; compute_frame asks for nothing else."""
        o = self.odom
        r = rotate((o.get("qw", 1.0), o.get("qx", 0.0), o.get("qy", 0.0), o.get("qz", 0.0)),
                   (value.x, value.y, value.z))
        if isinstance(value, self.pyzome.Vector):
            out = self.pyzome.Vector()
            out.frame = self.pyzome.Frame.ODOM
            out.x, out.y, out.z = r
            return out
        return self.pyzome.Point(x=o["x"] + r[0], y=o["y"] + r[1], z=o.get("z", 0.0) + r[2],
                                 frame=self.pyzome.Frame.ODOM)


def rotate(q, v):
    """v rotated by the (w, x, y, z) quaternion q."""
    w, x, y, z = q
    vx, vy, vz = v
    # t = 2 q_vec x v; v' = v + w t + q_vec x t
    tx, ty, tz = 2 * (y * vz - z * vy), 2 * (z * vx - x * vz), 2 * (x * vy - y * vx)
    return (vx + w * tx + (y * tz - z * ty), vy + w * ty + (z * tx - x * tz), vz + w * tz + (x * ty - y * tx))


def baseline_in_map(rover, base, yaw_map):
    """The moving-base relative position (base -> rover) in MAP (east, north, up) for the
    chassis's MAP yaw, as the receiver reports it (relPosE/N/D)."""
    bx, by, bz = (rover[i] - base[i] for i in range(3))
    c, s = math.cos(yaw_map), math.sin(yaw_map)
    return c * bx - s * by, s * bx + c * by, bz
