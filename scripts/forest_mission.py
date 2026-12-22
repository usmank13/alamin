"""Persistent Alamin forestry machine exposed through bounded Rhizome mission tools."""

import base64
from io import BytesIO
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from contextlib import redirect_stdout
from scene_pipeline.sensor_archive import Labels, SensorArchive
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw
from forest_nav_grid import ForestNavGrid
from forest_treatment import Treatment
from scene_pipeline.agriculture import compose_robot
from scene_pipeline.agriculture_drive import wheel_targets
from scene_pipeline.rhizome import RhizomeController

VIEWS = ("nav_front", "nav_left", "nav_right", "nav_rear", "tool_head")
PLOT = ((-4.0, -2.1), (4.0, 2.1))


def load(p):
    return json.loads(p.read_text())


def save(p, v):
    p.write_text(json.dumps(v, indent=2, allow_nan=False) + "\n")


def jpeg(im):
    buf = BytesIO()
    im.save(buf, "JPEG", quality=84)
    return base64.b64encode(buf.getvalue()).decode()


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


class Forest:
    def __init__(self, out, field, robot):
        self.out = out
        p = self.p = load(robot / "robot_profile.json")
        gen = load(field / "generation.json")
        env = mj.MjSpec.from_zip(str(field / "environment.mjz"))
        bounds = np.array(load(field / "mission.json")["operating_bounds_m"])
        sp, m, d = compose_robot(
            env, mj.MjSpec.from_zip(str(robot / "robot.mjz")), p, gen["spawn"], bounds
        )
        sp.to_zip(str(out / "scene.mjz"))
        self.m, self.d = m, d
        self.body = m.body("element/chassis").id
        self.drum = m.actuator("element/drum").id
        self.head = m.site("element/cutter_center").id
        self.motors = [m.actuator("element/" + w["id"]).id for w in p["wheels"]]
        self.rotor_dof = int(m.jnt_dofadr[m.joint("element/drum").id])
        self.cams = [m.camera("element/" + n).id for n in VIEWS]
        self.ids = {n: i for i, n in enumerate(VIEWS)}
        self.K = []
        self.h, self.w = 192, 256
        for c in self.cams[:4]:
            f = self.h / (2 * math.tan(math.radians(m.cam_fovy[c]) / 2))
            self.K.append(
                [[f, 0, (self.w - 1) / 2], [0, f, (self.h - 1) / 2], [0, 0, 1]]
            )
        self.grid = ForestNavGrid(
            p,
            lateral_standoff_m=float(
                os.environ.get("FOREST_LATERAL_STANDOFF_M", "0.40")
            ),
        )
        save(out / "grid_provenance.json", self.grid.provenance)
        self.treatment = Treatment(m, d, field, prefix="element/")
        base = Path.home() / "construction-sim"
        cfg = dict(
            root=str(base / "rhizome"),
            host_build=str(base / "verified-offroad/host"),
            python=str(base / "model-env/bin/python"),
            waypoints=[dict(xy=[0.0, 0.0])],
            perception="none",
            parameters=dict(
                auto_speed_max_ms=0.48,
                arrival_distance=0.09,
                lookahead_distance=0.65,
                max_turn_rate=0.45,
            ),
        )
        self.native = RhizomeController(cfg, out, timeout=7200)
        save(
            out / "mission_config.json",
            dict(
                plot=PLOT,
                robot=str(robot),
                field=str(field),
                model_camera_names=VIEWS,
                nav_params=cfg["parameters"],
                sensor="Four calibrated RGB-D navigation views; fifth inspection camera; ideal odometry",
                agent_time="Physics pauses between tool calls",
                cut_policy="Odometry-defined swaths with observed obstacle veto; true vegetation state is private to evaluator",
            ),
        )
        self.rs = mj.Renderer(m, self.h, self.w, max_geom=30000)
        self.archive = SensorArchive(
            out / "sensors",
            m,
            dict(zip(VIEWS, self.cams)),
            self.w,
            self.h,
            4,
            Labels(m, "forest", base / "inicio-site"),
        )
        self.hero = mj.Renderer(m, 384, 640, max_geom=30000)
        self.opt = mj.MjvOption()
        self.opt.geomgroup[3:] = 0
        self.trace = (out / "motion.jsonl").open("w")
        self.grid_log = (out / "obstacles.jsonl").open("w")
        self.ff = subprocess.Popen(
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
                "896x446",
                "-r",
                "12",
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-threads",
                "2",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(out / "forest.mp4"),
            ],
            stdin=subprocess.PIPE,
        )
        self.tick = 0
        self.cut = False
        self.phase = "Parked"
        self.segments = []
        # This operator map is estimated from the spinning drum encoder and
        # odometry. The host's vegetation inventory never enters the map.
        self.swath_x, self.swath_y = np.meshgrid(
            np.arange(-3.9, 4.0, 0.2), np.arange(-2.0, 2.1, 0.2)
        )
        self.worked = np.zeros(self.swath_x.shape, dtype=bool)
        self.samples = []
        self.stamps = []
        self.travel = 0.0
        self.prev_xy = None
        self.step_count = round(0.01 / m.opt.timestep)
        if not math.isclose(self.step_count * m.opt.timestep, 0.01):
            raise RuntimeError("LocalControl requires exact 100 Hz clock")
        mj.mj_forward(m, d)
        for _ in range(3):
            self.capture()
        self.render_frame("before")

    def pose(self):
        d = self.d
        R = d.xmat[self.body].reshape(3, 3)
        return d.xpos[self.body, :2].copy(), math.atan2(R[1, 0], R[0, 0])

    def capture(self):
        d, m = self.d, self.m
        colors = []
        depths = []
        for c in self.cams:
            self.rs.update_scene(d, camera=c, scene_option=self.opt)
            colors.append(self.rs.render().copy())
            self.rs.enable_depth_rendering()
            try:
                depths.append(self.rs.render().copy())
            finally:
                self.rs.disable_depth_rendering()
        self.archive.write(d, self.rs, self.opt, colors, depths)
        self.colors = colors
        self.health = {
            n: dict(
                valid=bool(np.any(np.isfinite(dep) & (dep > 0.05) & (dep < 15))),
                t=round(float(d.time), 2),
            )
            for n, dep in zip(VIEWS, depths)
        }
        ids = self.cams[:4]
        self.flags = self.grid.update(
            np.asarray(colors[:4]),
            np.asarray(depths[:4]),
            self.K,
            d.cam_xmat[ids].reshape(4, 3, 3) @ np.diag([1.0, -1.0, -1.0]),
            d.cam_xpos[ids],
            d.xmat[self.body].reshape(3, 3),
            d.xpos[self.body],
            getattr(self, "v_meas", 0.0),
        )
        self.flags["pivot_blocked"] = (
            self.flags["pivot_left_blocked"] or self.flags["pivot_right_blocked"]
        )
        self.grid_log.write(
            json.dumps({"t": round(float(d.time), 3), **self.flags}, allow_nan=False)
            + "\n"
        )

    def state(self):
        xy, ang = self.pose()
        keys = (
            "blocked",
            "reverse_blocked",
            "pivot_left_blocked",
            "pivot_right_blocked",
            "pivot_blocked",
            "warm",
            "forward_observed",
            "reverse_observed",
            "left_observed",
            "right_observed",
            "supported_cells",
        )
        grid = {k: self.flags[k] for k in keys}
        grid["nearest_tall_cell_horizontal_range_m"] = self.flags[
            "nearest_tall_cell_by_sector_m"
        ]
        grid["tall_cell_height_threshold_m"] = self.grid.threshold
        bands = np.array_split(self.worked, 3)
        progress = dict(
            area_fraction=round(float(self.worked.mean()), 3),
            south_middle_north=[round(float(a.mean()), 3) for a in bands],
            source="drum encoder and odometry; approximates swept ground only",
        )
        return dict(
            estimated_swath=progress,
            time_s=round(float(self.d.time), 2),
            chassis_xy_m=xy.round(3).tolist(),
            heading_deg=round(math.degrees(ang), 1),
            drum_xyz_m=self.d.site_xpos[self.head].round(3).tolist(),
            drum_rad_s=round(float(self.d.qvel[self.rotor_dof]), 1),
            grid=grid,
            camera_health=self.health,
        )

    def render_frame(self, photo=None):
        d = self.d
        cam = mj.MjvCamera()
        xy, _ = self.pose()
        cam.lookat[:] = [0.55 * xy[0], 0.55 * xy[1], 0.35]
        cam.azimuth = 114
        cam.elevation = -53
        cam.distance = 13.0
        self.hero.update_scene(d, camera=cam, scene_option=self.opt)
        im = Image.new("RGB", (896, 446), (19, 32, 28))
        im.paste(Image.fromarray(self.hero.render()), (0, 30))
        im.paste(Image.fromarray(self.colors[0]), (640, 30))
        im.paste(Image.fromarray(self.colors[-1]), (640, 222))
        draw = ImageDraw.Draw(im)
        draw.text(
            (12, 9), "Forest understory treatment   |   Rhizome + MuJoCo", fill="white"
        )
        draw.text(
            (650, 39), "FORWARD", fill="white", stroke_width=1, stroke_fill="black"
        )
        draw.text(
            (650, 231), "DRUM CAMERA", fill="white", stroke_width=1, stroke_fill="black"
        )
        draw.text(
            (12, 425),
            f"{float(d.time):6.1f} sim s    {self.phase}    |    Drum {d.qvel[self.rotor_dof]:.0f} rad/s",
            fill="white",
        )
        if photo:
            im.save(self.out / (photo + ".jpg"), quality=93)
        self.ff.stdin.write(im.tobytes())

    def mosaic(self):
        im = Image.new("RGB", (3 * self.w, 2 * (self.h + 19)), (19, 32, 28))
        dr = ImageDraw.Draw(im)
        for i, n in enumerate(VIEWS):
            x = i % 3 * self.w
            y = i // 3 * (self.h + 19)
            im.paste(Image.fromarray(self.colors[i]), (x, y + 19))
            dr.text((x + 5, y + 3), n, fill="white")
        return im

    def step(self, mode, cut=False, turn=0.0):
        d, m = self.d, self.m
        vel = np.zeros(6)
        mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_BODY, self.body, vel, 1)
        self.v_meas = float(vel[3])
        native = self.native.step(
            float(d.time), d.xpos[self.body], d.xquat[self.body], vel[3], yaw_rps=vel[2]
        )["twist"]
        v, w = native if mode == "path" else (0.0, turn if mode == "pivot" else 0.0)
        self.command_v = v
        flag = self.flags
        stop = None
        if not flag["warm"]:
            stop = "grid warming"
        if v > 0.015 and (flag["blocked"] or not flag["forward_observed"]):
            stop = "forward grid stop"
        if v < -0.015 and (flag["reverse_blocked"] or not flag["reverse_observed"]):
            stop = "rear grid stop"
        if (
            abs(w) > 0.06
            and abs(v) < 0.05
            and (
                not flag["left_observed"]
                or not flag["right_observed"]
                or flag["pivot_left_blocked" if w > 0 else "pivot_right_blocked"]
            )
        ):
            stop = "pivot grid stop"
        if stop:
            v = w = 0.0
            cut = False
        d.ctrl[self.motors] = wheel_targets(self.p, v, w)[0]
        if cut:
            head = d.site_xpos[self.head, :2]
            axis = d.site_xmat[self.head].reshape(3, 3)[:2, 1]
            cutter = self.p["cutter"]
            # Projection of the entire finite cylinder onto the two map axes.
            # The radius matters especially when the axle is parallel to a boundary.
            extent = cutter["working_width_m"] / 2 * np.abs(axis) + cutter[
                "radius_m"
            ] * np.sqrt(np.maximum(0.0, 1 - axis**2))
            cut = bool(
                np.all(head - extent >= PLOT[0]) and np.all(head + extent <= PLOT[1])
            )
        d.ctrl[self.drum] = 36.0 if cut else 0.0
        self.cut = cut
        mj.mj_step(m, d, nstep=self.step_count)
        self.tick += 1
        if self.tick % 5 == 0:
            mj.mj_forward(m, d)
            self.treatment.update(d, active=cut)
            if cut and abs(d.qvel[self.rotor_dof]) > 8:
                pos = d.site_xpos[self.head, :2]
                direction = d.site_xmat[self.head].reshape(3, 3)[:2, 1]
                dx = self.swath_x - pos[0]
                dy = self.swath_y - pos[1]
                self.worked |= (abs(dx * direction[0] + dy * direction[1]) < 0.74) & (
                    abs(-dx * direction[1] + dy * direction[0]) < 0.18
                )
            xy = self.pose()[0]
            if self.prev_xy is not None:
                self.travel += float(np.linalg.norm(xy - self.prev_xy))
            self.prev_xy = xy
            if np.any(d.warning.number):
                raise RuntimeError("MuJoCo warning " + str(d.warning.number))
        if self.tick % 25 == 0:
            self.capture()
        if self.tick % 10 == 0:
            xy, ang = self.pose()
            self.samples.append(d.qpos.copy())
            self.stamps.append(float(d.time))
            self.trace.write(
                json.dumps(
                    dict(
                        t=round(float(d.time), 2),
                        xy=xy.tolist(),
                        yaw=ang,
                        drum_xy=d.site_xpos[self.head, :2].tolist(),
                        rpm_rad_s=float(d.qvel[self.rotor_dof]),
                        requested=[v, w],
                        phase=self.phase,
                        cut=cut,
                    )
                )
                + "\n"
            )
        if self.tick % 50 == 0:
            self.render_frame()
        return stop

    def halt(self):
        self.native.request(
            dict(op="set_goals", time=float(self.d.time), goals={"waypoints": []})
        )
        for _ in range(50):
            self.step("stop")

    def face(self, angle):
        self.phase = "Aligning tracks"
        for _ in range(1650):
            error = wrap(angle - self.pose()[1])
            if abs(error) < 0.045:
                return None
            stop = self.step(
                "pivot",
                turn=math.copysign(np.clip(1.7 * abs(error), 0.32, 0.62), error),
            )
            if stop:
                return stop
        return "turn timed out"

    def drive(self, target, reverse=False, cut=False):
        start, _ = self.pose()
        direction = "REVERSE" if reverse else "FORWARD"
        points = [
            dict(
                point=dict(x=float(x), y=float(y), frame="odom"),
                dir=direction,
                type="NORMAL",
            )
            for x, y in (start, target)
        ]

        def send_segment(xy):
            points[0]["point"].update(x=float(xy[0]), y=float(xy[1]))
            self.native.request(
                dict(
                    op="set_goals",
                    time=float(self.d.time),
                    goals=dict(waypoints=points),
                )
            )

        send_segment(start)
        last_retry = float(self.d.time)
        retries = 0
        self.phase = "Masticating" if cut else "Repositioning"
        for _ in range(round((8 + np.linalg.norm(target - start) / 0.18) * 100)):
            xy, _ = self.pose()
            if np.linalg.norm(xy - target) < 0.18:
                self.halt()
                return "arrived"
            # LocalControl finishes at the end plane. If slip carries it across
            # that plane well off the endpoint, re-acquire from measured odometry.
            if (
                self.d.time - last_retry > 2
                and abs(getattr(self, "command_v", 1.0)) < 0.001
                and np.linalg.norm(xy - target) > 0.18
            ):
                if retries >= 3:
                    self.halt()
                    return "missed waypoint after three measured re-acquisitions"
                retries += 1
                self.halt()
                angle = math.atan2(target[1] - xy[1], target[0] - xy[0])
                reason = self.face(wrap(angle + math.pi) if reverse else angle)
                if reason:
                    self.halt()
                    return reason
                send_segment(self.pose()[0])
                last_retry = float(self.d.time)
            stop = self.step("path", cut)
            if stop:
                self.halt()
                return stop
        self.halt()
        return "path timed out"

    def reposition(self, target):
        xy, a = self.pose()
        delta = target - xy
        if np.linalg.norm(delta) < 0.16:
            return "arrived"
        angle = math.atan2(delta[1], delta[0])
        reverse = abs(wrap(angle - a)) > math.pi / 2
        fail = self.face(wrap(angle + math.pi) if reverse else angle)
        if fail:
            self.halt()
            return fail
        return self.drive(target, reverse=reverse)

    def perform(self, req):
        op = req["op"]
        if op in ("inspect_forest", "view_camera", "camera_survey"):
            self.capture()
            r = self.state()
            if op == "inspect_forest":
                r["images"] = [jpeg(self.mosaic())]
            if op == "view_camera":
                r["images"] = [
                    jpeg(Image.fromarray(self.colors[self.ids[req["camera"]]]))
                ]
            return r
        if self.d.time > 600:
            return dict(reason="simulation time budget reached", **self.state())
        if op == "transit":
            dest = np.array([req["x_m"], req["y_m"]], dtype=float)
            if not np.all(np.isfinite(dest)) or abs(dest[0]) > 9 or abs(dest[1]) > 5:
                return {
                    "error": "Staging coordinates must be within x ±9, y ±5 metres."
                }
            reason = self.reposition(dest)
        elif op == "treat_strip":
            y, a, b = map(float, [req["y_m"], req["start_x"], req["end_x"]])
            if (
                not all(map(math.isfinite, (y, a, b)))
                or max(abs(a), abs(b)) > 4.01
                or abs(y) > 1.360001
                or abs(b - a) < 0.30
            ):
                return {
                    "error": "Keep drum endpoints in x ±4, centre in y ±1.36, and choose at least 0.30 m of travel."
                }
            sign = 1 if b > a else -1
            body = self.d.xpos[self.body]
            R = self.d.xmat[self.body].reshape(3, 3)
            dx = float((R.T @ (self.d.site_xpos[self.head] - body))[0])
            start = np.array([a - sign * dx, y])
            end = np.array([b - sign * dx, y])
            reason = self.reposition(start)
            if reason == "arrived":
                reason = self.face(0 if sign == 1 else math.pi)
                self.halt()
                if reason is None:
                    reason = self.drive(end, cut=True)
            self.segments.append(
                dict(
                    start_x=a,
                    end_x=b,
                    y_m=y,
                    status=reason,
                    actual_drum_xy=self.d.site_xpos[self.head, :2].round(3).tolist(),
                )
            )
        else:
            raise ValueError("Unknown forest operation")
        self.phase = "Parked"
        self.capture()
        return dict(reason=reason, requested_strips=self.segments, **self.state())

    def finish(self):
        self.phase = "Parked"
        self.halt()
        self.capture()
        self.render_frame("after")
        self.mosaic().save(self.out / "cameras.jpg", quality=94)
        score = self.treatment.score()
        score.update(
            travel_m=self.travel,
            estimated_swath_fraction=float(self.worked.mean()),
            sim_seconds=float(self.d.time),
            warnings=self.d.warning.number.tolist(),
        )
        save(self.out / "score.json", score)
        save(
            self.out / "treatment_cells.json",
            dict(
                resolution_m=self.treatment.resolution,
                ij=[list(map(int, c)) for c in sorted(self.treatment.cells)],
            ),
        )
        save(self.out / "treatment_events.json", self.treatment.events)
        save(self.out / "strips.json", self.segments)
        np.savez_compressed(
            self.out / "trajectory.npz", t=self.stamps, qpos=self.samples
        )
        self.ff.stdin.close()
        if self.ff.wait():
            raise RuntimeError("Video encoder failed")
        self.archive.close()
        self.rs.close()
        self.hero.close()
        self.grid.close()
        self.native.close()
        self.trace.close()
        self.grid_log.close()


def main():
    wire = sys.stdout
    with redirect_stdout(sys.stderr):
        sim = Forest(*(Path(x) for x in sys.argv[1:4]))
        print(json.dumps({"ready": True}), file=wire, flush=True)
        try:
            for line in sys.stdin:
                req = json.loads(line)
                if req["op"] == "finish":
                    break
                result = sim.perform(req)
                print(json.dumps(result, allow_nan=False), file=wire, flush=True)
        finally:
            sim.finish()
        print(json.dumps({"finished": True}), file=wire, flush=True)


if __name__ == "__main__":
    main()
