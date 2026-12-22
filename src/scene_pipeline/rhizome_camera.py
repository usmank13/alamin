"""MuJoCo RGB-D frames in Rhizome's existing navigation SHM wire format."""
from pathlib import Path
import struct

import numpy as np

from .navigation import raw_depth


def combo_frame(rgb, depth_m, timestamp_ns):
    rgb = np.asarray(rgb)
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError('Expected uint8 RGB image')
    if np.shape(depth_m) != rgb.shape[:2] or rgb.shape[0] * rgb.shape[1] < 4:
        raise ValueError('Depth dimensions must match RGB and contain metadata space')
    rgba = np.full((*rgb.shape[:2], 4), 255, dtype=np.uint8)
    rgba[:, :, :3] = rgb
    depth = bytearray(raw_depth(depth_m).astype('<u2').tobytes())
    struct.pack_into('<Q', depth, 0, timestamp_ns)
    return rgba.tobytes() + depth


class ShmCamera:
    """Use the system GStreamer runtime when the simulator Python omits GI."""
    def __init__(self, path, width=640, height=480, *, fps=15):
        from .gst_camera import GstCamera
        self.proc = None
        try:
            self.camera = GstCamera(path, width, height, fps=fps)
        except ImportError:
            import os
            import subprocess
            python = os.environ.get('ALAMIN_GST_PYTHON', '/usr/bin/python3')
            exe = Path(__file__).with_name('gst_camera.py')
            self.proc = subprocess.Popen([python, '-I', str(exe), str(path), str(width), str(height), str(fps)],
                                         stdin=subprocess.PIPE,stdout=subprocess.PIPE)
            if self.proc.stdout.readline() != b'ready\n':
                self.close()
                raise RuntimeError('Could not start system GStreamer SHM publisher')

    def push(self, payload):
        if self.proc is None:
            return self.camera.push(payload)
        self.proc.stdin.write(payload)
        self.proc.stdin.flush()
        if self.proc.stdout.readline() != b'ok\n':
            raise RuntimeError('System GStreamer SHM publisher failed')

    def close(self):
        if self.proc is None:
            self.camera.close()
        else:
            self.proc.stdin.close()
            self.proc.stdout.close()
            self.proc.wait()
