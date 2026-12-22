"""Independent scoring of swept blade contacts in an exported soybean field."""

import numpy as np
from scipy.spatial.transform import Rotation


class CutEvaluator:
    """Use plant roots only for simulated cutting and scoring, downstream of control."""

    def __init__(self, bundle, arms, art, stage):
        self.plants = [
            (i, p)
            for i, p in enumerate(bundle["instances"])
            if p["category"] in ("crop", "weed")
        ]
        self.roots = np.asarray([p["position_m"] for _, p in self.plants])
        self.arms = arms
        links = [a["pitch_joint"] for a in arms]
        if hasattr(art, "link_reader"):
            self.read_links = art.link_reader(links)
        else:
            view = art._articulation_view
            ids = [view.get_link_index(name) for name in links]
            self.read_links = lambda: np.asarray(view._physics_view.get_link_transforms())[0, ids]
        self.stage = stage
        self.events = {}
        self.previous = None

    def step(self, t):
        from pxr import Tf, UsdGeom

        transforms = self.read_links()
        edges = []
        for arm, pose in zip(self.arms, transforms):
            edge = (
                Rotation.from_quat(pose[3:]).apply(arm["blade_edge_pitch_frame_m"])
                + pose[:3]
            )
            edges.append(edge)
        for j, (arm, edge) in enumerate(zip(self.arms, edges)):
            start = edge if self.previous is None else self.previous[j]
            n = max(1, int(np.ceil(np.linalg.norm(edge - start, axis=1).max() / 0.003)))
            for f in range(1, n + 1):
                pts = start + (edge - start) * f / n
                for a, b in zip(pts, pts[1:]):
                    v = b[:2] - a[:2]
                    rel = self.roots[:, :2] - a[:2]
                    u = np.clip((rel @ v) / max(v @ v, 1e-12), 0, 1)
                    dist = np.linalg.norm(rel - u[:, None] * v, axis=1)
                    h = a[2] + u * (b[2] - a[2]) - self.roots[:, 2]
                    for k in np.flatnonzero(
                        (dist <= 0.004) & (h >= -0.003) & (h <= 0.045)
                    ):
                        idx, p = self.plants[k]
                        if p["id"] in self.events:
                            continue
                        self.events[p["id"]] = dict(
                            id=p["id"],
                            category=p["category"],
                            arm=arm["id"],
                            time_s=t,
                            height_m=float(h[k]),
                        )
                        prim = self.stage.GetPrimAtPath(
                            f"/World/Field/i{idx}_{Tf.MakeValidIdentifier(p['id'])}"
                        )
                        UsdGeom.Imageable(prim).MakeInvisible()
        self.previous = edges
