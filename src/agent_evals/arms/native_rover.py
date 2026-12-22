"""Node and stock arms for rover tasks: the whole native Rhizome stack (drive mux, local
control, nav_model, odometry, crop inference, trackers, arm planners) around the
real ai_agent with its own rover tools, on Isaac Sim in wall-clock time.

It drives alamin's Gen 3 Isaac launcher (`scripts/run_isaac_weeding.sh`): the
operator role selects AUTONOMY, enables the agent, sends the mission through
`agent-send` and waits for the agent to finish its turn and stand still. `stock` is the same stack with the node's
`harness: stock` switch (Claude Code's prompt, no digest, memory or skill graphs).
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

from .. import spec as specs
from .stock import BRIEF

REPO = Path(__file__).resolve().parents[3]


# Arms (by harness value) that run without nav_model's obstacle stop: none for now, so
# every arm, plain `stock` included, has it. Add "stock" here to give the stock arm only
# its cameras to see obstacles with.
OBSTACLE_REFLEX_OFF: set = set()


def obstacle_reflex(harness) -> bool:
    """Whether the arm runs with nav_model's obstacle stop: drive_control holding a
    blocked direction (/vision/obstacle) and the `obstacle` events the node makes of
    it. The task asks for it (`obstacle_detection`), this decides per arm. Keyed by
    the arm's harness value (`full`, `stock`, or an evals/arms.yaml switch set)."""
    return not (isinstance(harness, str) and harness in OBSTACLE_REFLEX_OFF)


def environment(model: str, spec, describe: dict, harness, isaac_python: Path, reflex: bool = True) -> dict:
    """What the launcher and the node read from the environment for this episode."""
    station = specs.station()
    native = describe["native"]
    limit = spec.limits.get("wall_s", 600)
    host = specs.host_build()
    host_paths = [host / "py", station / "agent-sdk312", station / "native-deps/py",
                  station / "agent-native-deps", station / "agent-genai312"]
    return {
        **os.environ,
        "RHIZOME_ROOT": str(specs.rhizome_root()),
        "RHIZOME_HOST_BUILD": str(host),
        "RHIZOME_PYTHON": "/usr/bin/python3.12",
        "ISAAC_PYTHON": str(isaac_python),
        "CROP_MODEL": str((station / (os.environ.get("AGENT_EVALS_CROP_MODEL") or native["crop_model"])).resolve()),
        "NAV_MODEL": str(Path(native["nav_model"]).expanduser().resolve()),
        "PYTHONPATH": ":".join(map(str, host_paths)),
        "GST_PLUGIN_PATH": str(station / "native-deps/gst"),
        "ALAMIN_AGENT_SMOKE": "1",
        "ALAMIN_AGENT_AUTH": "local_cli",
        "ALAMIN_AGENT_MODEL": model,
        # A preset name, or the switches as JSON (scripts/isaac_weeding_nodes.py).
        "ALAMIN_AGENT_HARNESS": harness if isinstance(harness, str) else json.dumps(harness),
        "ALAMIN_AGENT_BRIEF": (" ".join(filter(None, [BRIEF, describe.get("prompt")]))
                               if specs.harness(harness)["prompt"] == "stock" else ""),
        "ALAMIN_AGENT_KEYS": json.dumps(specs.keys()),
        # Node settings that follow from the arm's switches, as the bus arms set them
        # (agent_evals.arms.node): the decision model for graphs, the site memory's name.
        "ALAMIN_AGENT_NODE_CONFIG": json.dumps(node_config(spec, harness)),
        "ALAMIN_AGENT_MISSION": describe["mission"],
        # The task's scripted operator messages, said mid-mission by the stack's operator
        # (scripts/isaac_weeding_nodes.py OperatorScript; judge-side, never navigation's).
        "ALAMIN_OPERATOR_SCRIPT": json.dumps(native.get("operator_script") or []),
        "ALAMIN_AGENT_DEADLINE_S": str(limit),
        "ALAMIN_AGENT_TRAVEL_M": "any",
        "ALAMIN_AGENT_ARMS": "1" if native.get("arms") else "0",
        "ALAMIN_NAV_MODEL_DRIVE": "1" if native.get("nav_model_drive") else "0",
        "ALAMIN_SIM_SECONDS": str(limit + 120),
        "ALAMIN_ISAAC_PHYSICS": native.get("physics", "physx"),
        "ALAMIN_PLANT_OBSERVATIONS": native.get("plant_observations", "rgbd"),
        # Where this seed starts the rover, as a shift of the scene's own spawn (sim_harness.runtime).
        "ALAMIN_FIELD_BOUNDARY": json.dumps(native.get("field_boundary_m") or []),
        "ALAMIN_SPAWN_OFFSET": ",".join(str(float(v)) for v in native.get("spawn_offset_m") or (0, 0, 0)),
        # nav_model's obstacle stop: the task asks for it, the arm decides (obstacle_reflex);
        # switched on through /settings/navigation obstacle_detection.enabled, as on the robot.
        "ALAMIN_OBSTACLE_DETECTION": "1" if native.get("obstacle_detection") and reflex else "0",
        # Odometry noise for what the stack and the agent see (never for scoring).
        "ALAMIN_ODOM_DRIFT_PER_M": str(float((native.get("odometry_noise") or {}).get("drift_per_m", 0))),
        "ALAMIN_ODOM_HEADING_DRIFT_DEG_PER_MIN": str(float(
            (native.get("odometry_noise") or {}).get("heading_drift_deg_per_min", 0))),
        # The task's simulator profile (physics tuning, time step), the same for every arm:
        # scripts/run_isaac_weeding.sh merges it into the scene manifest.
        "ALAMIN_ISAAC_PROFILE": json.dumps(native.get("isaac") or {}),
        # nav_model's camera frame age limit in this setup (the robot's is 0.25 s).
        "ALAMIN_NAV_FRAME_STALE_S": str(native.get("nav_frame_stale_sec") or ""),
        # nav_model's row detections: "ground-truth" runs it with the true crop rows
        # (scene_pipeline.nav_truth_rows, rows in ALAMIN_ROW_TRUTH); else the model's.
        "ALAMIN_ROW_DETECTIONS": native.get("row_detections") or "model",
        "ALAMIN_ROW_TRUTH": json.dumps(native.get("row_truth_map") or []),
        # crop_ie: model | ground-truth (isaac_oracle) | off (crop_standin, no crop renders).
        "ALAMIN_CROP_DETECTIONS": native.get("crop_detections") or "model",
        # A scripted STOP on the agent page partway along a row, then a resume (a task's
        # `operator_stop`; isaac_weeding_nodes.OperatorStop). Unset: none.
        "ALAMIN_OPERATOR_STOP": json.dumps(native.get("operator_stop") or {}),
        # Simulator-stall tolerance (a task's `sim_hitch_tolerance_s`; unset: none): the
        # floor for drive_mux's invariant timeouts and the arms' input freshness.
        "ALAMIN_SIM_HITCH_TOLERANCE_S": str(native.get("sim_hitch_tolerance_s") or ""),
        # How far outside the boundary nav_model still accepts a requested turn (unset:
        # nav_model's own turn_boundary_distance_m, 4.0 m since Rhizome 0460550f).
        "ALAMIN_NAV_TURN_BOUNDARY_M": str(native.get("nav_turn_boundary_distance_m") or ""),
        # nav_model's odometry age limit in this setup (unset: nav_model's own, 0.5 s).
        "ALAMIN_NAV_ODOM_STALE_S": str(native.get("nav_odom_stale_sec") or ""),
        "ALAMIN_NODE_CUDA_DEVICES": json.dumps((native.get("isaac") or {}).get("node_cuda_devices") or {}),
        # Rhizome's drive_control between /drive and the simulated wheels, as on the robot
        # (a task's `drive_control` param): it holds a blocked direction itself.
        "ALAMIN_DRIVE_CONTROL": "1" if native.get("drive_control") else "0",
        # The calibration overlay's upper assembly tilt (a task's `assembly_tilt_deg`); empty: CAD.
        "ALAMIN_ASSEMBLY_TILT_DEG": json.dumps(native["assembly_tilt_deg"]) if native.get("assembly_tilt_deg") else "",
        # How many obstacle stops the simulated operator re-engages autonomy after (0: none).
        "ALAMIN_OPERATOR_REENGAGE": str(int(native.get("operator_reengage") or 0)),
        # A map recording (a task's `auto_record`): the recorder's settings and the boundary
        # the operator opens, in odom; map_creation and the simulated RTK pair then run
        # (scripts/isaac_weeding_nodes.py Recording, rtk).
        "ALAMIN_AUTO_RECORD": json.dumps(native["auto_record"]) if native.get("auto_record") else "",
    }


def node_config(spec, harness) -> dict:
    """What the arm's switches set in the node's config beyond `harness:` itself."""
    switches = specs.harness(harness)
    config = {}
    if "jev" in specs.keys() and switches["graphs"] != "off":  # graphs' `ask` and `until`
        config["decision"] = {"backend": "jev"}
    if switches["memory"] == "site":  # one store per task, as on the bus
        config["site"] = spec.id
    return config


def stock(run_dir: Path, model: str, spec, describe: dict) -> dict:
    return run(run_dir, model, spec, describe, harness="stock")


def oracle(run_dir: Path, model: str, spec, describe: dict) -> dict:
    """The task's scripted reference in the same stack: no agent, no model. The task
    answers `oracle` with the route as odom points; the stack's operator pushes it to
    /nav/goals with the agent's nav source, and its transcript carries the report."""
    from .. import protocol

    answer = protocol.request(run_dir, "oracle")
    if "error" in answer:
        unsupported = "has no oracle" in answer["error"]
        return {"reply": None, "error": f"oracle: {answer['error']}",
                "stop_reason": "unsupported" if unsupported else "arm error"}
    return run(run_dir, model, spec, describe, harness="full", reflex=True,
               extra={"ALAMIN_AGENT_SMOKE": "0", "ALAMIN_ORACLE_ROUTE": answer["reply"]})


def run(run_dir: Path, model: str, spec, describe: dict, harness="full", extra=None, reflex=None) -> dict:
    station = specs.station()
    native = describe["native"]
    limit = spec.limits.get("wall_s", 600)
    kit = Path(os.environ.get("ISAAC_ROOT", Path.home() / "isaacsim-6.1/verified"))
    # Kit's bundled torch needs its own CUDA runtime loaded first; the native nodes must not get it.
    isaac_python = run_dir / "isaac-python.sh"
    isaac_python.write_text(
        "#!/usr/bin/env bash\n"
        f"export LD_PRELOAD={kit}/exts/isaacsim.pip.nv/pip_prebundle/nvidia/cuda_runtime/lib/libcudart.so.12\n"
        f'exec {kit}/python.sh "$@"\n')
    isaac_python.chmod(0o755)
    reflex = obstacle_reflex(harness) if reflex is None else reflex
    env = {**environment(model, spec, describe, harness, isaac_python, reflex), **(extra or {})}
    earlier = specs.earlier_visit(run_dir)
    if specs.harness(harness)["memory"] == "site" and earlier is not None:
        # Trial n of a site arm is the nth visit: it starts from what trial n-1 left.
        sites = earlier / "runtime/data/agent/memory/sites"
        if sites.is_dir():
            env["ALAMIN_AGENT_SITE_SEED"] = str(sites.resolve())
    (run_dir / "native-switches.json").write_text(json.dumps({
        "harness": harness, "obstacle_reflex": reflex, "row_detections": env["ALAMIN_ROW_DETECTIONS"],
        "sim_hitch_tolerance_s": native.get("sim_hitch_tolerance_s"),
        "crop_detections": env["ALAMIN_CROP_DETECTIONS"],
        "obstacle_detection": env["ALAMIN_OBSTACLE_DETECTION"] == "1"}, indent=2) + "\n")
    # The stack binds Unix sockets under its directory, whose paths are limited to
    # about 100 characters: it lives at a short path and the run links to it.
    import hashlib

    short = station / "runs/.s"
    short.mkdir(parents=True, exist_ok=True)
    stack = short / hashlib.sha1(f"{run_dir}{os.getpid()}".encode()).hexdigest()[:10]
    (run_dir / "stack").symlink_to(stack)
    cmd = ["bash", str(REPO / "scripts/run_isaac_weeding.sh"), str(stack),
           str((station / native["scene"]).resolve()), str((station / native["field"]).resolve())]
    # GStreamer shmsink segments a killed simulator left in /dev/shm (dead owner, open by
    # no one), at the episode's start and end: they pile up and exhaust memory.
    from scene_pipeline.shm_sweep import sweep

    swept = len(sweep())
    try:
        with (run_dir / "launcher.log").open("w") as log:
            code = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=limit + 600,
                                  cwd=run_dir).returncode
    except subprocess.TimeoutExpired:
        return {"reply": None, "error": None, "stop_reason": "wall clock limit"}
    finally:
        swept += len(sweep())
        (run_dir / "shm-sweep.json").write_text(json.dumps({"removed": swept}) + "\n")
    if (stack / "runtime").is_dir() and not (run_dir / "runtime").exists():
        (run_dir / "runtime").symlink_to(stack / "runtime")  # where the record looks for the journal
    result = stack / "agent-result.json"
    entries = json.loads(result.read_text())["entries"] if result.exists() else []
    # Replies to the mission: those after the first operator entry (it is the mission).
    start = next((i for i, e in enumerate(entries) if e["role"] == "operator"), len(entries))
    replies = [e["text"] for e in entries[start:] if e["role"] == "agent"]
    reply = replies[-1] if replies else None
    # A native node exited mid-mission (supervise wrote which, with its log's last lines).
    exited = stack / "node-exit.json"
    if exited.exists():
        node = json.loads(exited.read_text())
        return {"reply": reply, "error": f"native node {node['name']}@{node['device']} exited {node['exit']}: "
                + " | ".join(node.get("log_tail") or []), "stop_reason": "arm error"}
    if any(e["text"].startswith("[internal error") for e in entries):
        return {"reply": reply, "error": next(e["text"] for e in entries if e["text"].startswith("[internal error")),
                "stop_reason": "arm error"}
    if code and not replies:
        tail = (run_dir / "launcher.log").read_text()[-500:]
        return {"reply": None, "error": f"native stack exited {code}: {tail}", "stop_reason": "arm error"}
    # Past the mission deadline is the agent's doing, scored as it stands. The launcher's own
    # exit status also turns non-zero for shutdown noise after a finished mission.
    operator = stack / "node-logs/operator@0.log"
    late = operator.exists() and "Agent mission timed out" in operator.read_text()
    return {"reply": reply, "error": None, "stop_reason": "wall clock limit" if late else None}
