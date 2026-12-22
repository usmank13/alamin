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
