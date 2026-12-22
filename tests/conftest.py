import pytest


@pytest.fixture
def harness_presets(tmp_path):
    """A tiny host checkout for testing environment construction without a native build."""
    module = tmp_path / "host/src/ai_agent/harness.py"
    module.parent.mkdir(parents=True)
    module.write_text("""
def resolve(value):
    preset = value if isinstance(value, str) else value["preset"]
    return dict(prompt=preset, graphs="off", memory="off")

def name(config):
    return config["prompt"]

def tools(config):
    return set()
""")
    with pytest.MonkeyPatch.context() as env:
        env.setenv("RHIZOME_ROOT", str(tmp_path / "host"))
        yield
