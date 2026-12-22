"""Rhizome sensor and arm tools for a single persistent MuJoCo rebar workspace."""
import argparse
import asyncio
import base64
from contextlib import redirect_stdout
import importlib
import json
import math
import os
from pathlib import Path
import sys


# World coordinates in metres. Yaw is rotation about +Z from the bar's +Y axis.
LIMITS = {"x_m": (-0.76, -0.12), "y_m": (-0.07, 0.48),
          "z_m": (0.085, 0.40), "yaw_rad": (-math.pi / 6, math.pi / 6)}


def checked_pose(params):
    if set(params) != LIMITS.keys():
        raise ValueError("Provide x_m, y_m, z_m and yaw_rad for each move.")
    for key, (low, high) in LIMITS.items():
        value = params[key]
        if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
            raise ValueError(f"{key} must be a finite number from {low} to {high}.")
    return [params[key] for key in ("x_m", "y_m", "z_m")], params["yaw_rad"]


def definition(name, description, properties=None):
    properties = properties or {}
    return {"name": name, "description": description, "input_schema": {
        "type": "object", "properties": properties, "required": list(properties),
        "additionalProperties": False}}


class RebarSession:
    """One worker per mission. Only the host can finalize and inspect its score."""

    worker_script = Path(__file__).resolve()

    def __init__(self, sim_python, backend, output, seed, video=False, miss_first_close=False, mobile=False):
        from ai_agent.tools import ToolRegistry
        self.python = Path(sim_python).expanduser().absolute()
        self.backend = Path(backend).resolve()
        self.output = Path(output).resolve()
        self.seed = seed
        self.video = video
        self.miss_first_close = miss_first_close
        self.mobile = mobile
        self.worker = None
        self.lock = asyncio.Lock()
        self.finalized = False
        self.final_score = None
        self.stderr = None
        descriptions = [
            definition("inspect", "Capture a fresh RGB-D observation. Returns an annotated JPEG, metric "
                       "bar and support estimates from the camera, and measured robot state. Inspect at "
                       "the start, after lifting to verify the bar rose with the gripper, and after "
                       "release and retraction. A missing detection can mean occlusion."),
            definition("move", "Move the left pinch center along a straight path to your chosen world XYZ "
                       "in metres with a downward tool. yaw_rad aligns the jaws to a bar whose long "
                       "axis is rotated by this angle about +Z from +Y. Approach above the observed "
                       "bar, descend, then lift vertically before moving laterally. Use a new inspect "
                       "after lifting. If the bar stayed on the rack, open and retry from a new observation.",
                       {key: {"type": "number", "minimum": lo, "maximum": hi}
                        for key, (lo, hi) in LIMITS.items()}),
            definition("close", "Close the left gripper at its current pose and return encoder readings. "
                       "Verify a pickup with a vertical lift and a fresh camera observation."),
            definition("open", "Open the left gripper at its current pose and return encoder readings. "
                       "After placing, retract upward and inspect to see the released bar."),
        ]
        implementations = {"inspect": self._inspect, "move": self._move, "close": self._close, "open": self._open}
        if mobile:
            descriptions[1]["description"] = descriptions[1]["description"].replace("world XYZ", "chassis-local XYZ")
            descriptions.append(definition("drive", "Drive the chassis a signed distance in metres along the strip. "
                "Positive is forward. Park with the gripper open and its pinch center at least 0.225 m above ground "
                "before driving. Returns wheel odometry and arm encoders. Inspect from the new parking position.",
                {"distance_m": {"type": "number", "minimum": -1.6, "maximum": 1.6}}))
            implementations["drive"] = self._drive
        self.registry = ToolRegistry(descriptions, implementations)

    async def __aenter__(self):
        self.output.mkdir(parents=True, exist_ok=True)
        self.stderr = (self.output / "rebar-physics.log").open("ab")
        args = [str(self.python), "-u", str(self.worker_script), "--worker",
                str(self.backend), "--seed", str(self.seed)]
        if self.video:
            args.extend(["--video", str(self.output / "rebar.mp4")])
        if self.mobile:
            args.append("--mobile")
        if self.miss_first_close:
            args.append("--miss-first-close")
        # The worker only needs the simulator runtime and model location.
        env = {k: os.environ[k] for k in ("HOME", "PATH", "LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES",
               "EGL_DEVICE_ID", "MUJOCO_EGL_DEVICE_ID", "ELEMENT_MODEL_DIR") if k in os.environ}
        env["MUJOCO_GL"] = os.environ.get("MUJOCO_GL", "egl")
        try:
            self.worker = await asyncio.create_subprocess_exec(
                *args, cwd=self.backend.parent, env=env, limit=4 * 1024 * 1024,
                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=self.stderr)
            if await asyncio.wait_for(self._receive(), 90) != {"ready": True}:
                raise RuntimeError("Unexpected physics worker startup response")
        except BaseException:
            await self.__aexit__(None, None, None)
            raise
        return self

    async def __aexit__(self, *_):
        if self.worker is not None:
            self.worker.stdin.close()  # EOF lets the worker finalize its video and renderer.
            try:
                await asyncio.wait_for(self.worker.wait(), 10)
            except asyncio.TimeoutError:
                self.worker.kill()
                await self.worker.wait()
        if self.stderr is not None:
            self.stderr.close()

    async def _receive(self):
        line = await self.worker.stdout.readline()
        if not line:
            raise RuntimeError("Physics worker stopped. See rebar-physics.log in the mission directory.")
        response = json.loads(line)
        if not response["ok"]:
            raise ValueError(response["error"])
        return response["value"]

    async def _request(self, action, **kwargs):
        async with self.lock:
            if self.finalized and action != "score":
                raise RuntimeError("This mission has been finalized.")
            wire = json.dumps({"action": action, **kwargs}, allow_nan=False)
            self.worker.stdin.write((wire + "\n").encode())
            try:
                await self.worker.stdin.drain()
                return await asyncio.wait_for(self._receive(), 120)
            except (asyncio.TimeoutError, asyncio.CancelledError):
                # A partially executed action cannot safely be retried or paired with another reply.
                if self.worker.returncode is None:
                    self.worker.kill()
                raise

    async def _inspect(self, ctx):
        result = await self._request("inspect")
        image = result.pop("jpeg")
        return [{"type": "text", "text": json.dumps(result, allow_nan=False)},
                {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": image}}]

    async def _move(self, ctx, x_m, y_m, z_m, yaw_rad):
        params = dict(x_m=x_m, y_m=y_m, z_m=z_m, yaw_rad=yaw_rad)
        checked_pose(params)
        return json.dumps(await self._request("move", **params), allow_nan=False)

    async def _close(self, ctx):
        return json.dumps(await self._request("close"), allow_nan=False)

    async def _drive(self, ctx, distance_m):
        if type(distance_m) not in (float, int) or not math.isfinite(distance_m) or abs(distance_m) > 1.6:
            raise ValueError("distance_m must be a finite signed distance from -1.6 to 1.6.")
        return json.dumps(await self._request("drive", distance_m=distance_m), allow_nan=False)

    async def _open(self, ctx):
        return json.dumps(await self._request("open"), allow_nan=False)

    async def score(self):
        self.finalized = True
        if self.final_score is None:
            self.final_score = await self._request("score")
        return self.final_score


def serve(backend, seed, video, miss_first_close, mobile=False):
    """JSON-lines protocol on standard output. Simulator diagnostics go to standard error."""
    channel = sys.stdout

    def write(message):
        print(json.dumps(message, allow_nan=False), file=channel, flush=True)

    with redirect_stdout(sys.stderr):
        sys.path.insert(0, str(backend.parent))
        physics = importlib.import_module(backend.stem)
        if mobile:
            from mobile_rebar_vision import observe_mobile_rebar as observe_rebar, observation_jpeg
            world = physics.MobileRebarWorld(seed, video_path=video)
        else:
            from sensed_rebar_vision import observe_rebar, observation_jpeg
            world = physics.RebarWorld(seed, video_path=video, miss_first_close=miss_first_close)
        write({"ok": True, "value": {"ready": True}})
        try:
            for line in sys.stdin:
                try:
                    request = json.loads(line)
                    action = request.pop("action")
                    if action == "inspect":
                        frame = world.observe()
                        estimate = observe_rebar(frame)
                        image = observation_jpeg(frame, estimate)
                        value = {"camera": estimate, "encoders": world.state(),
                                 "jpeg": base64.b64encode(image).decode("ascii")}
                    elif action == "drive" and mobile:
                        world.drive(request["distance_m"])
                        value = {"encoders": world.state()}
                    elif action == "score":
                        value = world.finish()
                    elif action in ("move", "open", "close"):
                        if action == "move":
                            xyz, yaw = checked_pose(request)
                            world.move(xyz, yaw=yaw)
                        elif action == "open":
                            world.open()
                        else:
                            world.close()
                        value = {"encoders": world.state()}
                    else:
                        raise ValueError("Unknown physics action")
                    write({"ok": True, "value": value})
                except (ValueError, RuntimeError) as exc:
                    write({"ok": False, "error": str(exc)})
        finally:
            if hasattr(world, "shutdown"):
                world.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", required=True, type=Path)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--video", type=Path)
    parser.add_argument("--miss-first-close", action="store_true")
    parser.add_argument("--mobile", action="store_true")
    args = parser.parse_args()
    serve(args.worker.resolve(), args.seed, args.video, args.miss_first_close, args.mobile)
