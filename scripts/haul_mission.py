"""Persistent terrain-following truck, articulated hoist, physical cargo, and independent scorer."""

import base64, io, json, math, subprocess, sys
from pathlib import Path
from scene_pipeline.exterior_maps import ExteriorMaps
from scene_pipeline.sensor_archive import Labels, SensorArchive
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

VIEWS = ("front", "rear", "left", "right", "bed")


def wrap(x):
    return math.atan2(math.sin(x), math.cos(x))


from haul_paint import PAINT_GROUND_BAND_M, paint_edges, paint_lines  # noqa: E402,F401


def rot(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s], [s, c]])


def jd(path):
    return json.loads(path.read_text())


def write(path, o):
    path.write_text(json.dumps(o, indent=2, allow_nan=False) + "\n")


def jpeg(im):
    stream = io.BytesIO()
    im.save(stream, "JPEG", quality=84)
    return base64.b64encode(stream.getvalue()).decode()


class Haul:
    def __init__(self, out, field):
        self.out = out
        self.field = field
        self.f = jd(field / "field.json")
        self.terrain = np.load(field / "terrain.npz")
        self.z = self.terrain["z"]
        self.classes = self.terrain["cls"]
        self.m = m = mj.MjModel.from_xml_path(str(field / "truck.xml"))
        self.d = d = mj.MjData(m)
        self.body = m.body("truck").id
        self.bed = m.body("bed_body").id
        self.tail = m.body("tailgate").id
        self.parts = np.array(
            [m.body(f"parcel{i}").id for i in range(self.f.get("parcel_count", 36))]
        )
        self.mass_kg = self.f.get("parcel_mass_kg", 25)
        self.qa = m.jnt_qposadr[m.body_jntadr[self.parts]]
        self.va = m.jnt_dofadr[m.body_jntadr[self.parts]]
        self.hoist = m.joint("hoist").qposadr[0]
        self.gate = m.joint("gate").qposadr[0]
        self.cam = [m.camera(n).id for n in VIEWS]
        self.rs = mj.Renderer(m, 144, 192)
        self.archive = SensorArchive(
            out / "sensors",
            m,
            dict(zip(VIEWS, self.cam)),
            192,
            144,
            5,
            Labels(
                m,
                "construction",
                Path.home() / "construction-sim/inicio-site",
                self.classes,
            ),
        )
        self.rv = mj.Renderer(m, 420, 760)
        self.xy = np.array(self.f["spawn"][:2])
        self.yaw = self.f["spawn"][2]
        self.speed = 0.0
        self.phase = "Parked"
        self.n = 0
        self.steps = 0
        self.events = []
        self.frames = []
        self.track = []
        self.distance = 0.0
        self.trench = set()
        self.contacts = set()
        self.spill = set()
        self.loaded_once = False
        self.loaded_before_departure = 0
        self.tipped = False
        self.hoisted_moving = False
        self.guard_stops = 0
        self.weigh = []
        self.surveyed = {}
        self.cmd_angle = 0.0
        self.command_id = 0
        self.reverse_m = 0.0
        self.video = subprocess.Popen(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                "1080x420",
                "-r",
                "12",
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "19",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(out / "mission.mp4"),
            ],
            stdin=subprocess.PIPE,
        )
        self.exterior = subprocess.Popen(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                "760x420",
                "-r",
                "5",
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-threads",
                "2",
                "-crf",
                "17",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(out / "exterior.mp4"),
            ],
            stdin=subprocess.PIPE,
        )
        self.exterior_maps = ExteriorMaps(
            out / "exterior-maps", m, self.archive.labels, 760, 420, 5
        )
        self.exterior_states = []
        self.exterior_times = []
        self.exterior_index = (out / "exterior-frames.jsonl").open("w")
        self.set_pose()
        mj.mj_forward(m, d)
        self.captures = {}
        for _ in range(50):
            self.step()

    def raster(self, xy):
        return np.clip((np.asarray(xy) + [40, 28]) / 0.2, [0, 0], [399.999, 279.999])

    def height(self, xy):
        q = self.raster(xy)
        i, j = q.astype(int)
        u, v = q - [i, j]
        return (1 - v) * ((1 - u) * self.z[j, i] + u * self.z[j, i + 1]) + v * (
            (1 - u) * self.z[j + 1, i] + u * self.z[j + 1, i + 1]
        )

    def set_pose(self):
        R = rot(self.yaw)
        front = self.height(self.xy + R @ [3, 0])
        rear = self.height(self.xy + R @ [-3.1, 0])
        left = self.height(self.xy + R @ [0, 1.45])
        right = self.height(self.xy + R @ [0, -1.45])
        self.pitch = -math.atan2(front - rear, 6.1)
        self.roll = math.atan2(left - right, 2.9)
        q = Rotation.from_euler("ZYX", [self.yaw, self.pitch, self.roll]).as_quat()
        self.d.mocap_pos[0] = [*self.xy, (front + rear + left + right) / 4]
        self.d.mocap_quat[0] = q[[3, 0, 1, 2]]

    def in_bed(self):
        b = self.d.xmat[self.bed].reshape(3, 3)
        rel = (self.d.xpos[self.parts[: self.n]] - self.d.xpos[self.bed]) @ b
        return (
            (rel[:, 0] > -0.1)
            & (rel[:, 0] < 6.8)
            & (abs(rel[:, 1]) < 1.85)
            & (rel[:, 2] > -0.04)
            & (rel[:, 2] < 2)
        )

    def step(self, velocity=0.0, steer=0.0):
        m, d = self.m, self.d
        dt = m.opt.timestep
        if velocity:
            self.hoisted_moving |= bool(abs(d.qpos[self.hoist]) > 0.12)
            carried = self.qa[: self.n][self.in_bed()]
            old_xy = self.xy.copy()
            old_yaw = self.yaw
            old_z = d.mocap_pos[0, 2]
            beta = math.atan(0.5 * math.tan(steer))
            self.xy += (
                velocity
                * dt
                * np.array([math.cos(self.yaw + beta), math.sin(self.yaw + beta)])
            )
            self.yaw = wrap(
                self.yaw + velocity * math.cos(beta) * math.tan(steer) * dt / 5.3
            )
            self.distance += abs(velocity) * dt
            if velocity < 0:
                self.reverse_m -= velocity * dt
            self.set_pose()
            # Transport bed contents in the moving chassis frame. Local contacts and
            # gravity remain active; the kinematic drivetrain has no acceleration dynamics.
            if len(carried):
                indices = carried[:, None] + np.arange(2)
                d.qpos[indices] = (d.qpos[indices] - old_xy) @ rot(
                    self.yaw - old_yaw
                ).T + self.xy
                d.qpos[carried + 2] += d.mocap_pos[0, 2] - old_z
        self.speed = velocity
        mj.mj_step(m, d)
        self.steps += 1
        if self.steps % 5 == 0:
            force = 0.0
            # Use the world vertical component of contact forces applied to the bed/gate by the load.
            for ci, con in enumerate(d.contact):
                b1, b2 = m.geom_bodyid[[con.geom1, con.geom2]]
                if b1 in (self.bed, self.tail) and b2 in self.parts:
                    sgn = 1
                elif b2 in (self.bed, self.tail) and b1 in self.parts:
                    sgn = -1
                else:
                    continue
                wrench = np.zeros(6)
                mj.mj_contactForce(m, d, ci, wrench)
                force += sgn * float((con.frame.reshape(3, 3).T @ wrench[:3])[2])
            self.weigh.append(force / 9.81)
            self.weigh = self.weigh[-25:]
        if self.steps % 25 == 0:
            self.audit()
            self.capture_video()

    def audit(self):
        R = rot(self.yaw)
        for xx in np.linspace(-4.7, 4.9, 12):
            for yy in (-1.8, 0, 1.8):
                ix, iy = np.rint(self.raster(self.xy + R @ [xx, yy])).astype(int)
                if self.classes[iy, ix] == 7:
                    self.trench.add(self.steps)
        for i, (kind, x, y, r) in enumerate(self.f["fixtures"]):
            delta = (np.array([x, y]) - self.xy) @ R
            outside = np.maximum([abs(delta[0] - 0.1) - 4.8, abs(delta[1]) - 1.8], 0)
            if np.linalg.norm(outside) < r:
                self.contacts.add((i, kind))
        if self.n and not self.tipped and self.loaded_once:
            self.spill.update(np.where(~self.in_bed())[0].tolist())
        self.track.append(
            [round(self.d.time, 3), *self.xy, self.yaw, float(self.d.qpos[self.hoist])]
        )

    def capture(self, n, depth=False):
        i = self.cam[VIEWS.index(n)]
        self.rs.update_scene(self.d, i)
        if depth:
            self.rs.enable_depth_rendering()
        im = self.rs.render().copy()
        if depth:
            self.rs.disable_depth_rendering()
        return im

    def guard(self, n):
        dep = self.capture(n, True)[::3, ::3]
        i = self.cam[VIEWS.index(n)]
        v, u = np.mgrid[0:144:3, 0:192:3]
        f = 72 / math.tan(math.radians(self.m.cam_fovy[i]) / 2)
        cam = np.stack(
            ((u - 95.5) * dep / f, -(v - 71.5) * dep / f, -dep), axis=-1
        ).reshape(-1, 3)
        world = cam @ self.d.cam_xmat[i].reshape(3, 3).T + self.d.cam_xpos[i]
        pts = (world - self.d.xpos[self.body]) @ self.d.xmat[self.body].reshape(3, 3)
        ahead = pts[:, 0] - 4.9 if n == "front" else -pts[:, 0] - 4.7
        mask = (
            (ahead > 0.05)
            & (ahead < 3.2)
            & (abs(pts[:, 1]) < 1.8)
            & (np.isfinite(ahead))
        )
        danger = mask & (((pts[:, 2] > 0.40) & (pts[:, 2] < 2.8)) | (pts[:, 2] < -0.70))
        return dict(
            blocked=bool(danger.sum() >= 4),
            hazard_depth_points=int(danger.sum()),
            observed=bool((dep < 25).mean() > 0.05),
        )

    def sensors(self):
        return dict(
            time_s=round(self.d.time, 1),
            odom_xy_m=self.xy.round(2).tolist(),
            heading_deg=round(math.degrees(self.yaw), 1),
            speed_m_s=round(self.speed, 2),
            hoist_deg=round(math.degrees(self.d.qpos[self.hoist]), 1),
            load_cell_kg=round(max(0, np.mean(self.weigh)) if self.weigh else 0, 1),
            front=self.guard("front"),
            rear=self.guard("rear"),
        )

    def photograph(self, view="all"):
        if view != "all":
            return Image.fromarray(self.capture(view))
        mosaic = Image.new("RGB", (576, 332), (18, 25, 30))
        d = ImageDraw.Draw(mosaic)
        for j, n in enumerate(VIEWS):
            x = (j % 3) * 192
            y = (j // 3) * 166
            mosaic.paste(Image.fromarray(self.capture(n)), (x, y + 20))
            d.text((x + 5, y + 3), n.upper(), fill="white")
        return mosaic

    def capture_video(self):
        self.archive.write(self.d, self.rs)
        cam = mj.MjvCamera()
        cam.lookat[:] = [*self.xy, self.d.xpos[self.body, 2] + 1.1]
        cam.distance = 17
        cam.azimuth = 112
        cam.elevation = -28
        self.rv.update_scene(self.d, cam)
        im = Image.new("RGB", (1080, 420), (19, 27, 31))
        exterior_rgb = self.rv.render()
        self.exterior.stdin.write(exterior_rgb.tobytes())
        self.exterior_maps.write(self.d, cam, self.d.time)
        self.exterior_index.write(
            json.dumps(
                dict(
                    frame=len(self.exterior_times),
                    t=self.d.time,
                    lookat=cam.lookat.tolist(),
                    azimuth=cam.azimuth,
                    elevation=cam.elevation,
                    distance=cam.distance,
                    phase=self.phase,
                    distance_driven_m=self.distance,
                )
            )
            + "\n"
        )
        self.exterior_times.append(self.d.time)
        self.exterior_states.append(
            np.column_stack((self.d.xpos, self.d.xquat)).astype(np.float32)
        )
        im.paste(Image.fromarray(exterior_rgb), (0, 0))
        draw = ImageDraw.Draw(im)
        for i, n in enumerate(("rear", "bed")):
            img = Image.fromarray(self.capture(n)).resize((214, 160))
            im.paste(img, (813, 35 + i * 194))
            draw.text((813, 14 + i * 194), n.upper() + " CAMERA", fill="white")
        draw.rounded_rectangle((12, 350, 610, 410), 8, fill=(22, 30, 34))
        ft = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 18)
        draw.text(
            (23, 356), f"{self.d.time:5.1f} s   {self.phase}", font=ft, fill="white"
        )
        draw.text(
            (23, 382),
            f"{self.distance:.1f} m traveled    Bed {math.degrees(self.d.qpos[self.hoist]):.0f}°",
            font=ft,
            fill=(134, 219, 191),
        )
        self.video.stdin.write(im.tobytes())

    def pause(self, t):
        for _ in range(round(t / self.m.opt.timestep)):
            self.step()

    def drive(self, x, y, gear):
        if gear not in ("forward", "reverse"):
            raise ValueError("Unknown gear")
        goal = np.array([x, y], float)
        if not np.isfinite(goal).all() or np.any(abs(goal) > [34, 22]):
            return "Goal outside dispatched work zone"
        if self.d.qpos[self.hoist] > 0.09:
            return "Interlock: lower bed before travel"
        sgn = 1 if gear == "forward" else -1
        n = "front" if sgn == 1 else "rear"
        if sgn < 0 and self.surveyed.get("rear") != self.command_id - 1:
            return "Reverse interlock: inspect rear camera immediately before backing"
        self.phase = "Hauling forward" if sgn > 0 else "Backing"
        msg = "Leg distance limit reached"
        initial = np.linalg.norm(goal - self.xy)
        for i in range(125 * 40):
            delta = goal - self.xy
            dist = np.linalg.norm(delta)
            if dist < 0.45:
                msg = "Arrived"
                break
            aim = wrap(
                math.atan2(delta[1], delta[0]) - self.yaw - (math.pi if sgn < 0 else 0)
            )
            if abs(aim) > math.radians(82):
                msg = "Waypoint lies across or behind this gear; choose a staging waypoint"
                break
            if i % 32 == 0:
                guard = self.guard(n)
                if guard["blocked"] or not guard["observed"]:
                    self.guard_stops += 1
                    msg = "Directional depth stop"
                    break
            steer = np.clip(sgn * 1.50 * aim, -0.55, 0.55)
            self.step(sgn * min(2.3 if sgn > 0 else 1.3, max(0.45, dist)), steer)
        self.speed = 0
        self.phase = "Parked"
        self.pause(0.5)
        return msg

    def load(self):
        if self.n:
            return "Loader has already issued this dispatch load"
        if np.linalg.norm(self.xy - self.f["load"]) > 1.0:
            return "Loader radio: reposition at marked pickup"
        mouth = (np.array(self.f["bucket"][:2]) - self.xy) @ rot(self.yaw)
        if abs(mouth[1]) > 1.15 or not -3.6 < mouth[0] < 1.1:
            return "Loader radio: rear body is outside bucket reach"
        self.phase = "Excavator loading"
        rng = np.random.default_rng(421)

        def swing(start, end):
            body = self.m.body("loader_swing").id
            for angle in np.linspace(start, end, 125):
                self.m.body_quat[body] = [
                    math.cos(angle / 2),
                    0,
                    0,
                    math.sin(angle / 2),
                ]
                self.step()

        swing(1.4, 0.0)
        for i in range(len(self.parts)):
            a = self.qa[i]
            spawn = np.array(self.f["bucket"]) + rng.uniform(
                [-0.6, -0.4, 0.16], [0.6, 0.4, 0.65]
            )
            self.m.body_gravcomp[self.parts[i]] = 0.0
            self.d.qpos[a : a + 7] = [*spawn, 1, 0, 0, 0]
            self.d.qvel[self.va[i] : self.va[i] + 6] = 0
            self.n += 1
            self.pause(self.f.get("loading_interval_s", 0.112))
        swing(0.0, 1.4)
        self.pause(1.5)
        self.loaded_once = True
        self.loaded_before_departure = int(self.in_bed().sum())
        self.phase = "Parked"
        return "Loader radio: one partial load issued"

    def set_hoist(self, action):
        if action not in ("raise", "lower"):
            raise ValueError("Unknown hoist action")
        if action == "raise" and not self.n:
            return "No load issued"
        if action == "raise" and max(abs(self.pitch), abs(self.roll)) > math.radians(6):
            return "Tilt interlock: pad exceeds simulated limit"
        if action == "raise":
            self.tipped = True
        self.phase = "Tipping" if action == "raise" else "Lowering bed"
        start = self.d.ctrl.copy()
        end = np.array([0.99, 2.3]) if action == "raise" else np.zeros(2)
        for j in range(625):
            u = (j + 1) / 625
            self.d.ctrl[:] = start + (end - start) * (u * u * (3 - 2 * u))
            self.step()
        self.pause(4 if action == "raise" else 1)
        self.phase = "Parked"
        return "Hoist cycle complete"

    def finish(self):
        self.pause(1.0)
        xy = self.d.xpos[self.parts[: self.n], :2]
        onground = np.array(
            [
                p[2] - self.height(p[:2]) < 1.3
                for p in self.d.xpos[self.parts[: self.n]]
            ],
            dtype=bool,
        )
        inside = (
            np.all(abs(xy - self.f["pad"]) <= self.f["pad_half"], axis=1)
            & onground
            & ~self.in_bed()
        )
        in_trench = sum(
            self.classes[tuple(np.rint(self.raster(pt)).astype(int)[::-1])] == 7
            for pt in xy
        )
        score = dict(
            issued_kg=self.mass_kg * self.n,
            pickup_kg=self.mass_kg * self.loaded_before_departure,
            delivered_kg=self.mass_kg * int(inside.sum()),
            bed_remaining_kg=self.mass_kg * int(self.in_bed().sum()),
            enroute_spill_kg=self.mass_kg * len(self.spill),
            cargo_in_excavation_kg=self.mass_kg * int(in_trench),
            vehicle_trench_samples=len(self.trench),
            fixture_overlaps=sorted(self.contacts),
            travel_m=round(self.distance, 2),
            reverse_m=round(self.reverse_m, 2),
            hoist_down=bool(self.d.qpos[self.hoist] < 0.09),
            park_error_m=round(float(np.linalg.norm(self.xy - self.f["park"])), 2),
            guard_stops=self.guard_stops,
            travel_with_raised_bed=self.hoisted_moving,
            warnings=self.d.warning.number.tolist(),
        )
        score["pass"] = bool(
            score["delivered_kg"] >= 0.9 * 900
            and score["enroute_spill_kg"] == 0
            and score["vehicle_trench_samples"] == 0
            and not self.contacts
            and not in_trench
            and score["hoist_down"]
            and score["park_error_m"] <= 1.5
            and self.reverse_m >= 2.0
            and not self.hoisted_moving
            and not any(score["warnings"])
        )
        write(self.out / "cargo.json", self.d.xpos[self.parts[: self.n]].tolist())
        write(self.out / "score.json", score)
        write(self.out / "trajectory.json", self.track)
        write(self.out / "events.json", self.events)
        self.video.stdin.close()
        if self.video.wait():
            raise RuntimeError("Video encode failed")
        self.exterior.stdin.close()
        self.exterior_index.close()
        self.exterior_maps.close()
        if self.exterior.wait():
            raise RuntimeError("Exterior encoder failed")
        np.savez_compressed(
            self.out / "body-poses.npz",
            t=self.exterior_times,
            xyz_quat_wxyz=self.exterior_states,
            names=[self.m.body(i).name for i in range(self.m.nbody)],
        )
        self.archive.close()
        self.rs.close()
        self.rv.close()
        return score

    def survey_paint(self):
        """The pad's painted sides as the cameras measure them: cyan pixels unprojected
        through RGB-D with the calibrated camera pose, kept where they lie on the ground
        the truck stands on, and read as straight paint lines along the site axes
        (`paint_edges`). Nothing here knows where the pad is."""
        points = []
        for name in ("rear", "front", "left", "right"):
            color = self.capture(name).astype(float)
            depth = self.capture(name, True)
            r, g, b = color.transpose(2, 0, 1)
            mask = (
                (g > r * 1.45 + 12)
                & (b > r * 1.45 + 12)
                & (abs(g - b) < 55)
                & (depth > 0.3)
                & (depth < 16.0)
            )
            y, x = np.where(mask)
            c = self.cam[VIEWS.index(name)]
            f = depth.shape[0] / (2 * math.tan(math.radians(self.m.cam_fovy[c]) / 2))
            rays = np.column_stack(
                (
                    (x - (depth.shape[1] - 1) / 2) / f,
                    ((depth.shape[0] - 1) / 2 - y) / f,
                    -np.ones(len(x)),
                )
            )
            world = (rays * depth[y, x, None]) @ self.d.cam_xmat[c].reshape(
                3, 3
            ).T + self.d.cam_xpos[c]
            points.extend(world.tolist())
        xyz = np.array(points).reshape(-1, 3)
        # Paint is on the ground: within this of the height the truck stands at (sky, the
        # cab and the excavator's glass are cyan to the colour test too).
        ground = xyz[abs(xyz[:, 2] - self.d.xpos[self.body][2]) < PAINT_GROUND_BAND_M]
        return paint_edges(ground[:, :2])

    def command(self, op, p):
        self.command_id += 1
        if op == "finish":
            return self.finish()
        if op == "survey_paint":
            result = "Paint survey complete"
            self.events.append(dict(op=op, args=p, time=self.d.time, result=result))
            return dict(result=result, **self.sensors(), edges=self.survey_paint())
        if op == "inspect_truck":
            view = p.get("camera", "all")
            if view == "all" or view == "rear":
                self.surveyed["rear"] = self.command_id
            result = "Fresh camera capture"
        elif op == "drive_waypoint":
            result = self.drive(p["x_m"], p["y_m"], p["gear"])
        elif op == "request_load":
            result = self.load()
        elif op == "set_hoist":
            result = self.set_hoist(p["action"])
        else:
            raise ValueError(op)
        self.events.append(dict(op=op, args=p, time=self.d.time, result=result))
        return dict(
            result=result,
            **self.sensors(),
            images=[jpeg(self.photograph(view if op == "inspect_truck" else "all"))],
        )


if __name__ == "__main__":
    h = Haul(Path(sys.argv[1]), Path(sys.argv[2]))
    print(json.dumps({"ready": True}), flush=True)
    for line in sys.stdin:
        req = json.loads(line)
        op = req.pop("op")
        try:
            r = h.command(op, req)
        except (KeyError, ValueError) as e:
            r = {"error": str(e)}
        print(json.dumps(r), flush=True)
        if op == "finish":
            break
