import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from sim_harness.manifest import RuntimeManifest
from sim_harness.response import compare, compare_file
from sim_harness.runtime import open_runtime, run

ROTOR = Path(__file__).resolve().parents[1] / "examples/rotor"
MANIFEST = ROTOR / "mujoco.json"
TRACE = ROTOR / "reference.json"


def manifest(tmp_path, **changes):
    cfg = json.loads(MANIFEST.read_text())
    cfg["stage"] = str(ROTOR / "scene.xml")
    path = tmp_path / "run.json"
    path.write_text(json.dumps({**cfg, **changes}))
    return path


@pytest.mark.parametrize("bad", [
    {"schema_version": True}, {"engine": "other"}, {"stage": ""},
    {"physics_backend": "physx"}, {"capture_fps": 1.5}, {"rig": {"cameras": {}}},
    {"engine": "isaac", "timestep_s": 0}, {"timestep_s": float("nan")},
])
def test_bad_manifest_rejected_before_engine_startup(tmp_path, bad):
    with pytest.raises(ValueError):
        RuntimeManifest.load(manifest(tmp_path, **bad))


def test_engine_and_manifest_clock_must_agree(tmp_path):
    with pytest.raises(ValueError, match="differs from stage"):
        with open_runtime(manifest(tmp_path, timestep_s=0.01)):
            pytest.fail("bad clock was accepted")


def test_rotor_response_and_provenance():
    result = compare_file(RuntimeManifest.load(MANIFEST), TRACE)
    assert result["passed"] and result["kind"] == "analytic"
    assert result["steps"] == 400 and result["max_abs_error_rad"] == pytest.approx(0.0002)
    assert all(len(result[k]) == 64 for k in ("stage_sha256", "reference_sha256", "manifest_sha256"))


def test_wrong_response_fails_cli_and_preserves_reference(tmp_path):
    reference = json.loads(TRACE.read_text())
    reference["samples"][-1]["position_rad"] += 0.1
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(reference))
    proc = subprocess.run([sys.executable, "-m", "sim_harness.runtime", str(MANIFEST),
                           "--compare", str(path)], capture_output=True, text=True)
    assert proc.returncode == 1
    result = json.loads(proc.stdout)
    assert not result["passed"] and result["max_abs_error_rad"] == pytest.approx(0.1)
    assert json.loads(path.read_text()) == reference


@pytest.mark.parametrize("change", [
    {"time_s": 0.1005}, {"time_s": 0}, {"effort_nm": float("inf")}, {"position_rad": True}
])
def test_bad_samples_never_actuate(change):
    trace = json.loads(TRACE.read_text())
    trace["samples"][1].update(change)
    with pytest.raises(ValueError):
        compare(None, SimpleNamespace(timestep=0.001), trace)


def test_adapter_sees_frames_before_commands_and_closes_on_failure(tmp_path, monkeypatch):
    calls = []

    class Controller:
        def __init__(self, joints, rig, options):
            assert options == {"test": True}
            assert rig.cameras[0].name == "top"
            self.io = joints
            self.index = joints.index("shaft")
            joints.enable_effort(self.index)

        def on_frames(self, frames):
            calls.append(frames["top"].time_s)

        def before_step(self):
            calls.append("step")
            if self.io.velocity(self.index) > 0:
                raise RuntimeError("test shutdown")
            self.io.set_effort(self.index, 0.04)

        def close(self):
            calls.append("closed")

    monkeypatch.setattr("sim_harness.adapters.load_factory", lambda name: Controller)
    options = tmp_path / "config.json"
    options.write_text('{"test": true}')
    args = SimpleNamespace(manifest=MANIFEST, adapter="test:Controller", adapter_config=options,
                           bridge=None, seconds=0.01, socket_dir=tmp_path, realtime=False, fps=1000, archive=None)
    with pytest.raises(RuntimeError, match="test shutdown"):
        run(args)
    assert calls == [0, "step", 0.001, "step", "closed"]


def test_same_rig_and_clock_in_both_stages():
    mj = RuntimeManifest.load(MANIFEST)
    isaac = RuntimeManifest.load(ROTOR / "isaac.json")
    assert isaac.config["timestep_s"] == mj.config["timestep_s"]
    assert isaac.rig == mj.rig


def test_report_is_separate_and_never_overwritten(tmp_path):
    report = tmp_path / "output" / "report.json"
    command = [sys.executable, "-m", "sim_harness.runtime", str(MANIFEST),
               "--compare", str(TRACE), "--report", str(report)]
    proc = subprocess.run(command, capture_output=True, text=True, check=True)
    payload = report.read_text()
    assert json.loads(payload) == json.loads(proc.stdout)
    second = subprocess.run(command, capture_output=True, text=True)
    assert second.returncode != 0 and report.read_text() == payload


def test_rhizome_rejects_multiple_devices_controlling_one_joint():
    from scene_pipeline.rhizome_runtime import bindings_for
    motor = dict(device=0, interface=0, motor_id=1, binding={"joint": "shaft"})
    with pytest.raises(ValueError, match="multiple motor owners"):
        bindings_for({"motors": [motor, dict(motor, device=1)]}, "mujoco")
    with pytest.raises(ValueError, match="exclusive"):
        bindings_for({"motors": [motor], "setpoint_profile": "arm.json"}, "isaac")


def test_rhizome_bridge_step_capture_and_shutdown(tmp_path, monkeypatch):
    from scene_pipeline import rhizome_camera
    from scene_pipeline.rhizome_hardware import RhizomeMotorAdapter

    seen = []
    original = RhizomeMotorAdapter.before_step

    def step(self):
        seen.append("step")
        original(self)

    class Writer:
        def __init__(self, path, width, height, fps):
            assert (width, height, fps) == (128, 128, 1000)

        def push(self, packet):
            assert len(packet) == 128 * 128 * 6
            seen.append("frame")

        def close(self):
            seen.append("close")

    monkeypatch.setattr(RhizomeMotorAdapter, "before_step", step)
    monkeypatch.setattr(rhizome_camera, "ShmCamera", Writer)
    bridge = tmp_path / "bridge.json"
    bridge.write_text(json.dumps(dict(cameras={"top": "top.shm"}, motors=[
        dict(device=0, interface=0, motor_id=1, binding={"joint": "shaft"})])))
    args = SimpleNamespace(manifest=MANIFEST, bridge=bridge, seconds=0.002, socket_dir=tmp_path / "ipc",
                           realtime=False, fps=1000, archive=None)
    assert run(args)["captures"] == 3
    assert seen == ["frame", "step", "frame", "step", "frame", "close"]
    assert not (args.socket_dir / "motors-0.sock").exists()


def test_async_camera_failure_on_last_frame_surfaces_at_close(monkeypatch):
    from scene_pipeline import rhizome_camera
    from sim_harness.runtime import FramePusher

    def fail(*args):
        raise ValueError("bad frame")

    monkeypatch.setattr(rhizome_camera, "combo_frame", fail)
    pusher = FramePusher()
    pusher.put(SimpleNamespace(push=lambda packet: None), None, None, 1)
    with pytest.raises(ValueError, match="bad frame"):
        pusher.close()


def test_clock_retains_the_startup_offset_and_measures_later_drift():
    from sim_harness.runtime import CaptureClock

    clock = CaptureClock()
    frames = {key: SimpleNamespace(time_s=0.002) for key in ("left", "right")}
    clock.align(frames, 0)
    assert clock.origin == 0.002 and all(f.time_s == 0 for f in frames.values())
    for frame in frames.values():
        frame.time_s = 0.103
    clock.align(frames, 0.1)
    assert clock.max_drift == pytest.approx(0.001)
    assert frames["left"].time_s == pytest.approx(0.101)
    frames["right"].time_s = 0.2
    with pytest.raises(ValueError, match="synchronized"):
        clock.align(frames, 0.2)
