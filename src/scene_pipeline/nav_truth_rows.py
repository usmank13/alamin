"""nav_model with "perfect" crop-row detections: a task's `row_detections: ground-truth`.

PRIVILEGED SIMULATOR STATE for row perception, by request for map-field-t2: it tests
the agent's row-end hand-offs without nav_model's row-perception error. The real
package still runs on every frame batch (the obstacle head, the elevation grid and the
stop decision are its own); only the row fields and the vanishing point of each
NavPrediction are replaced by the field's true crop rows projected into that camera.
nav_model itself is unchanged: `main()` starts it with this wrapper as its
`package_loader` (nav_model.NavModel's existing seam).

Conventions, each from the code that defines it:
- Slots (`row_pts [3, 2, 2]`, `row_vis_prob`, `row_visible`, `row_mask`): the
  arrangement's slot mask is ml-aigen-tools `nav_labels.nav_slot_mask` (slots are
  offsets `slot - 1`; even arrangements drive between rows so the centre is empty:
  1 -> [0,1,0], 2 -> [1,0,1], 3 -> [1,1,1]; the package multiplies visibility by it,
  `variants/nav/edge.py`). Offset 0 is the row nearest the robot, -1/+1 the nearest on
  each side (arrangement 2: the two rows it straddles). The model's slots are IMAGE
  left/centre/right (Rhizome docs/nodes/nav_model/README.md, "slots 0 left / 1 center /
  2 right in the *image*"); nav_model maps them to the robot's with
  `GroundProjector.robot_slot`, which mirrors a camera whose x axis points along robot
  +y (the rear). So a robot-left row goes in slot 0 of the front camera and slot 2 of
  the rear.
- Points: normalised to the model input (640 x 480), origin top-left (config.yml
  `nav.vp_convention`); per row NEAR first, the end lower in the image, then FAR
  (`nav.row_point_order`, `nav_labels.parse_nav_label_lines`). Here: the part of the
  true crop row the camera images, clipped to the frame (the near end is where the row
  enters the frame, or the crop's first plant if it starts inside it; the far end is
  the crop's end if in frame, else where the row leaves it). A row with nothing in
  frame (behind the camera, below the bottom edge, past its end) is not visible: rows
  end where the crop ends, as real ones do.
- Visibility: probability 1 for an imaged row of a slot the arrangement keeps, else 0;
  `row_visible` = probability >= 0.5 (config.yml `postprocess.row_vis_threshold`).
- Vanishing point: the image of the rows' direction (the end of it in front of the
  camera), normalised. `vp_sigma` (normalised, nav_model reads `[0] * width` against
  `max_vp_sigma_px`, 20) is 2 px when a straddled row is imaged and the point is in
  frame, else one frame width, which nav_model ignores.

Frame: the rows come as segments in the MAP frame (the task computes them as it
computes the opened boundary: world less the seeded start, as a surveyed field map
would hold them). Each tick they are brought into ODOM with the current /frames/map,
read from nav_model's own transform graph (`odom_in_map`), and projected with the
camera poses nav_model passes to `infer` (R_cam_odom, T_cam_odom at each frame's
capture time) onto the ground plane under the robot (robot_ground_z_m, which nav_model
sets on the package). The rows are therefore as right as the stack's localisation
(odometry corrected by the rtk node's map frame): no second pose channel. Without a
/frames/map yet, the model's own rows pass through.
"""

from __future__ import annotations

import json
import math
import os

import numpy as np

ROW_VIS_THRESHOLD = 0.5
VP_SIGMA_GOOD_PX = 2.0
NEAR_PLANE_M = 0.05  # ground points closer than this along the optical axis are not imaged


def slot_mask(arrangement: int, max_rows: int = 3) -> np.ndarray:
    """nav_labels.nav_slot_mask: which slots an arrangement can populate."""
    mask = np.ones(max_rows)
    if arrangement <= 0:
        return mask
    centre = max_rows // 2
    for slot in range(max_rows):
        offset = slot - centre
        allowed = abs(offset) <= arrangement // 2 and not (arrangement % 2 == 0 and offset == 0)
        mask[slot] = 1.0 if allowed else 0.0
    return mask


def straddled(rows_odom, robot_xy, robot_yaw, arrangement: int) -> dict:
    """{robot offset (-1 right, 0 centre, +1 left): row index} of the rows an arrangement
    covers, by the signed distance (left +) of each row's line from the robot."""
    if arrangement not in (1, 2, 3):
        raise ValueError(f"arrangement {arrangement}: only 1 to 3 rows have a defined slot assignment")
    lateral = []
    for k, (a, b) in enumerate(rows_odom):
        d = np.subtract(b, a, dtype=float)
        d /= max(np.hypot(*d), 1e-9)
        if d[0] * math.cos(robot_yaw) + d[1] * math.sin(robot_yaw) < 0:
            d = -d  # along the robot's heading
        rel = np.subtract(robot_xy, a, dtype=float)
        lateral.append((-(d[0] * rel[1] - d[1] * rel[0]), k))  # row's offset from the robot, left +
    left = sorted((lat, k) for lat, k in lateral if lat > 0)
    right = sorted(((-lat, k) for lat, k in lateral if lat <= 0))
    if arrangement == 2:
        return {**({1: left[0][1]} if left else {}), **({-1: right[0][1]} if right else {})}
    nearest = min(lateral, key=lambda t: abs(t[0]))
    out = {0: nearest[1]}
    if arrangement == 3:
        others_left = [t for t in left if t[1] != nearest[1]]
        others_right = [t for t in right if t[1] != nearest[1]]
        if others_left:
            out[1] = others_left[0][1]
        if others_right:
            out[-1] = others_right[0][1]
    return out


def _clip_unit(p, q):
    """Liang-Barsky: the part of segment p->q inside [0,1]^2, or None."""
    t0, t1 = 0.0, 1.0
    d = q - p
    for pi, di in ((p[0], d[0]), (p[1], d[1])):
        for edge, sign in ((0.0, -1.0), (1.0, 1.0)):
            num, den = sign * (edge - pi), sign * di
            if abs(den) < 1e-12:
                if num < 0:
                    return None
                continue
            t = num / den
            if den < 0:
                t0 = max(t0, t)
            else:
                t1 = min(t1, t)
    if t1 - t0 <= 1e-9:
        return None
    return p + t0 * d, p + t1 * d


def image_row(a_odom, b_odom, ground_z, R_cam_odom, T_cam_odom, K, size):
    """The imaged part of the ground segment a->b: (near, far) normalised, or None."""
    R, T = np.asarray(R_cam_odom, float).reshape(3, 3), np.asarray(T_cam_odom, float).reshape(3)
    pts = np.array([[a_odom[0], a_odom[1], ground_z], [b_odom[0], b_odom[1], ground_z]], float)
    cam = (pts - T) @ R  # odom -> camera (p_odom = R p_cam + T)
    za, zb = cam[0, 2], cam[1, 2]
    if za < NEAR_PLANE_M and zb < NEAR_PLANE_M:
        return None
    if za < NEAR_PLANE_M or zb < NEAR_PLANE_M:  # cut at the near plane
        t = (NEAR_PLANE_M - za) / (zb - za)
        cut = cam[0] + t * (cam[1] - cam[0])
        cam = np.array([cut, cam[1]]) if za < NEAR_PLANE_M else np.array([cam[0], cut])
    fx, fy, cx, cy = K
    w, h = size
    uv = np.column_stack(((fx * cam[:, 0] / cam[:, 2] + cx) / w, (fy * cam[:, 1] / cam[:, 2] + cy) / h))
    clipped = _clip_unit(uv[0], uv[1])
    if clipped is None:
        return None
    p, q = clipped
    return (p, q) if p[1] >= q[1] else (q, p)  # near = lower in the image


def vanishing_point(direction_odom, R_cam_odom, K, size):
    """Normalised image of a ground direction (its end in front of the camera), or None."""
    d = np.asarray(R_cam_odom, float).reshape(3, 3).T @ np.array([direction_odom[0], direction_odom[1], 0.0])
    if abs(d[2]) < 1e-9:
        return None
    if d[2] < 0:
        d = -d
    fx, fy, cx, cy = K
    w, h = size
    return np.array([(fx * d[0] / d[2] + cx) / w, (fy * d[1] / d[2] + cy) / h])


def truth_prediction(pred, rows_odom, arrangement, R_cam_odom, T_cam_odom, R_odom_robot, T_odom_robot,
                     K, size, ground_z_robot, max_rows=3):
    """`pred` with its row fields and vanishing point replaced by the true rows (in place)."""
    R_or, T_or = np.asarray(R_odom_robot, float).reshape(3, 3), np.asarray(T_odom_robot, float).reshape(3)
    robot_odom = -R_or.T @ T_or  # p_robot = R_or p_odom + T_or
    robot_yaw = math.atan2(R_or.T[1, 0], R_or.T[0, 0])
    ground_z = float((R_or.T @ (np.array([0.0, 0.0, ground_z_robot]) - T_or))[2])
    # Image slot of each robot offset: the camera's x axis along robot +y mirrors it.
    R_robot_cam = R_or @ np.asarray(R_cam_odom, float).reshape(3, 3)
    mirrored = R_robot_cam[1, 0] > 0
    mask = slot_mask(arrangement, max_rows)
    pts = np.zeros((max_rows, 2, 2))
    prob = np.zeros(max_rows)
    centre = max_rows // 2
    direction = None
    for offset, k in straddled(rows_odom, robot_odom[:2], robot_yaw, arrangement).items():
        slot = centre - offset if not mirrored else centre + offset  # +offset = robot left
        if mask[slot] == 0:
            continue
        a, b = rows_odom[k]
        seen = image_row(a, b, ground_z, R_cam_odom, T_cam_odom, K, size)
        if seen is None:
            continue
        pts[slot] = np.array(seen)
        prob[slot] = 1.0
        direction = np.subtract(b, a, dtype=float)
    pred.row_pts = pts
    pred.row_vis_prob = prob * mask
    pred.row_visible = pred.row_vis_prob >= ROW_VIS_THRESHOLD
    pred.row_mask = mask.copy()
    vp = vanishing_point(direction, R_cam_odom, K, size) if direction is not None else None
    inside = vp is not None and bool(np.all((vp >= 0.0) & (vp <= 1.0)))
    pred.vp_uv = vp if vp is not None else np.array([0.5, 0.5])
    sigma = VP_SIGMA_GOOD_PX / size[0] if inside else 1.0
    pred.vp_sigma = np.array([sigma, sigma * size[0] / size[1]])
    return pred


class TruthRows:
    """A NavModelPackage whose row predictions are the true crop rows; everything else is
    the package's own (attributes and methods not defined here pass through)."""

    def __init__(self, package, rows_map, odom_in_map=None):
        """`odom_in_map`: () -> (x, y, yaw) of the odom origin in MAP now (p_map = Rz(yaw)
        p_odom + (x, y)), None while unknown; None for MAP == ODOM."""
        self._package = package
        self._rows = [[tuple(map(float, a)), tuple(map(float, b))] for a, b in rows_map]
        self._odom_in_map = odom_in_map
        self._K = None
        self._ground_z = None
        self._warned = False

    def __getattr__(self, name):
        return getattr(self._package, name)

    def set_intrinsics(self, cx, cy, fx, fy):
        self._K = (float(fx), float(fy), float(cx), float(cy))
        return self._package.set_intrinsics(cx, cy, fx, fy)

    def set(self, key, value):
        if key == "robot_ground_z_m":
            self._ground_z = float(value)
        return self._package.set(key, value)

    def infer(self, images, depths, arrangement, transforms, path_xy=None, speed_mps=0.0):
        preds, decision, ms = self._package.infer(images, depths, arrangement, transforms, path_xy, speed_mps)
        if self._K is None or self._ground_z is None:
            if not self._warned:
                print("[nav_truth_rows] no intrinsics or ground height yet: model rows this tick", flush=True)
                self._warned = True
            return preds, decision, ms
        rows = self._rows
        if self._odom_in_map is not None:
            frame = self._odom_in_map()
            if frame is None:
                return preds, decision, ms
            rows = [[odom_from_map(frame, a), odom_from_map(frame, b)] for a, b in rows]
        R_co, T_co, R_or, T_or = (np.asarray(t, dtype=float) for t in transforms)
        R_co, T_co = R_co.reshape(-1, 3, 3), T_co.reshape(-1, 3)
        size = (int(self._package.width), int(self._package.height))
        for i, pred in enumerate(preds):
            truth_prediction(pred, rows, int(arrangement), R_co[i], T_co[i], R_or, T_or, self._K, size,
                             self._ground_z, max_rows=len(pred.row_vis_prob))
        return preds, decision, ms


def odom_from_map(frame, xy_map):
    """A MAP point in ODOM, given the odom origin's MAP pose (x, y, yaw)."""
    x, y, yaw = frame
    dx, dy = xy_map[0] - x, xy_map[1] - y
    c, s = math.cos(yaw), math.sin(yaw)
    return (c * dx + s * dy, -s * dx + c * dy)


class NoRows:
    """`row_detections: off`: a NavModelPackage whose predictions carry no rows (every slot
    invisible, the vanishing point's sigma a frame width, which nav_model ignores);
    obstacle outputs and the stop decision are the package's own. The rows come from the
    same fused forward as the obstacle head, so nothing is saved but the rows."""

    def __init__(self, package):
        self._package = package

    def __getattr__(self, name):
        return getattr(self._package, name)

    def infer(self, images, depths, arrangement, transforms, path_xy=None, speed_mps=0.0):
        preds, decision, ms = self._package.infer(images, depths, arrangement, transforms, path_xy, speed_mps)
        for pred in preds:
            pred.row_pts = np.zeros_like(np.asarray(pred.row_pts, dtype=float))
            pred.row_vis_prob = np.zeros_like(np.asarray(pred.row_vis_prob, dtype=float))
            pred.row_visible = np.zeros(len(pred.row_vis_prob), dtype=bool)
            pred.vp_uv = np.array([0.5, 0.5])
            pred.vp_sigma = np.array([1.0, 1.0])
        return preds, decision, ms


def rows_from_env():
    rows = json.loads(os.environ.get("ALAMIN_ROW_TRUTH") or "[]")
    if not rows:
        raise SystemExit("nav_truth_rows: ALAMIN_ROW_TRUTH holds no rows")
    return rows


def main():
    from nav_model.nav_model import NavModel

    import pyzome.core as pyzome

    node = None
    if os.environ.get("ALAMIN_ROW_DETECTIONS") == "off":
        print("[nav_truth_rows] nav_model with no row detections (row_detections: off)", flush=True)
        node = NavModel(package_loader=lambda model_dir: NoRows(node._load_package(model_dir)))
        node.Run()
        return
    rows = rows_from_env()
    print(f"[nav_truth_rows] nav_model with ground-truth row detections: {len(rows)} crop rows", flush=True)

    def odom_in_map():
        """The odom origin in MAP through nav_model's transform graph (/frames/map), or None."""
        try:
            p = node.transforms(pyzome.Pose(frame=pyzome.Frame.ODOM), pyzome.Frame.MAP)
        except Exception:  # noqa: BLE001 -- no /frames/map yet
            return None
        return float(p.x), float(p.y), float(p.getYaw())

    def loader(model_dir):
        return TruthRows(node._load_package(model_dir), rows, odom_in_map)

    node = NavModel(package_loader=loader)
    node.Run()


if __name__ == "__main__":
    main()
