"""Controller lifecycle shared by the manifest runtime and raw MuJoCo runner."""
from contextlib import contextmanager
from importlib import import_module

from typing import Protocol

from .camera_rig import CameraFrame, CameraRig
from .joints import JointIO


class Controller(Protocol):
    def before_step(self) -> None: ...
    def close(self) -> None: ...


class CameraController(Controller, Protocol):
    def on_frames(self, frames: dict[str, CameraFrame]) -> None: ...


class ControllerFactory(Protocol):
    def __call__(self, joints: JointIO, rig: CameraRig, config: dict) -> Controller: ...


def load_factory(spec):
    module, separator, name = spec.partition(":")
    if not separator or not module or not name.isidentifier():
        raise ValueError("Expected an adapter of the form package.module:factory")
    return getattr(import_module(module), name)


@contextmanager
def stepping(model, data, controller=None):
    import mujoco
    if controller is None:
        yield lambda: mujoco.mj_step(model, data)
        return

    def step():
        controller.before_step()
        mujoco.mj_step(model, data)

    close = controller.close
    try:
        yield step
    finally:
        close()
