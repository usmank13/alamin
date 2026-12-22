"""JSON command-line adapter for isolated Element Gen3 / dual xArm6 MuJoCo tasks."""
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ENV_MODEL = "ELEMENT_MODEL_DIR"
CHALK_FIELDS = {"length_m", "door_start_m", "door_end_m"}


def validate(command):
    if not isinstance(command, dict):
        raise ValueError("Expected a JSON object")
    action = command.get("action")
    if action == "place_rebar":
        if set(command) != {"action"}:
            raise ValueError("place_rebar takes no parameters")
    elif action == "mark_partition":
        if set(command) != {"action", *CHALK_FIELDS}:
            raise ValueError("mark_partition requires length_m, door_start_m and door_end_m")
        for name in CHALK_FIELDS:
            value = command[name]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
        length, start, end = (command[k] for k in ("length_m","door_start_m","door_end_m"))
        if not (1 <= length <= 8 and start >= .25 and end-start >= .15-1e-12 and length-end >= .25):
            raise ValueError("Expected a 1–8 m wall, at least 0.25 m at either end, and a doorway at least 0.15 m wide")
    else:
        raise ValueError("Unknown action; expected mark_partition or place_rebar")
    return action


def execute(command):
    action = validate(command)
    assets = Path(os.environ.get(ENV_MODEL, HERE)).expanduser().resolve()
    if not (assets/"xarm6.xml").is_file():
        raise FileNotFoundError(f"Set {ENV_MODEL} to the xArm6 model bundle containing xarm6.xml")
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MUJOCO_GL="egl")
    # The model programs use assertions for contact acceptance checks.
    env.pop("PYTHONOPTIMIZE", None)
    output = env.get("ELEMENT_TASK_OUTPUT_DIR")
    video = env.get("ELEMENT_TASK_VIDEO", "0") == "1"
    if video and not output:
        raise ValueError("Set ELEMENT_TASK_OUTPUT_DIR when requesting a video")
    with tempfile.TemporaryDirectory(prefix="element-xarm6-") as folder:
        work = Path(folder)
        for name in ("base","arm","xarm6.xml"):
            (work/name).symlink_to(assets/name)
        scripts = ["cover_blocks.py"]
        if action == "mark_partition":
            scripts += ["mobile_chalk.py", "mobile_drive.py", "planar_drive.py","xarm6_chalk.py"]
            if video:
                scripts.append("render_mobile_chalk.py")
        else:
            scripts += ["rebar_place.py","xarm6_rebar_place.py"]
        for name in scripts:
            # Checked-in task adapters take precedence over bundle helpers.
            source = HERE/name if (HERE/name).is_file() else assets/name
            shutil.copyfile(source, work/name)
        if action == "mark_partition":
            argv = [sys.executable, "xarm6_chalk.py", "--straight",
                    "--length-m", str(command["length_m"]),
                    "--door-start-m", str(command["door_start_m"]),
                    "--door-end-m", str(command["door_end_m"])]
            stem = "xarm6_chalk"
        else:
            argv = [sys.executable, "xarm6_rebar_place.py", *(["--video"] if video else [])]
            stem = "xarm6_rebar_place"
        calls = [argv]
        if action == "mark_partition" and video:
            calls.append([sys.executable,"render_mobile_chalk.py","--xarm6"])
        for args in calls:
            result = subprocess.run(args,cwd=work,env=env,input=json.dumps(command),text=True,
                                    capture_output=True,timeout=140)
            if result.returncode:
                diagnostic = result.stderr.strip() or result.stdout.strip()
                raise RuntimeError(f"MuJoCo task failed: {diagnostic[-1500:]}")
        report = json.loads((work/(stem+".json")).read_text())
        answer = dict(ok=True,action=action,backend="mujoco",measurements=report)
        if output:
            dest = Path(output).expanduser().resolve()
            dest.mkdir(parents=True,exist_ok=True)
            dest = Path(tempfile.mkdtemp(prefix=action+"-",dir=dest))
            artifacts = {}
            for suffix, label in ((".json","report"),("_contacts.npz","contacts"),(".mp4","video")):
                path = work/(stem+suffix)
                if path.is_file():
                    artifacts[label] = str(shutil.copy2(path,dest/path.name))
            answer["artifacts"] = artifacts
        return answer


def main():
    try:
        command = json.load(sys.stdin)
        answer = execute(command)
    except Exception as exc:
        print(json.dumps(dict(ok=False, backend="mujoco",error=str(exc))))
        return 1
    print(json.dumps(answer,allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
