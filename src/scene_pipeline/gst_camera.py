"""GStreamer publication, runnable in a system Python with PyGObject."""
from pathlib import Path
import sys

class GstCamera:
    def __init__(self, path, width=640, height=480, *, fps=15):
        import gi
        gi.require_version('Gst', '1.0')
        from gi.repository import Gst
        self.Gst = Gst
        Gst.init(None)
        if not Gst.ElementFactory.find('shmsink'):
            raise RuntimeError('GStreamer shmsink missing; install gstreamer1.0-plugins-bad')
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        # Rhizome's combo reader treats this as an opaque, oversized GRAY8 frame.
        # Match depth_camera.cpp's two-second combo ring. Independent navigation
        # and agent readers can each retain samples in videorate and appsink.
        shm_bytes = width * height * 6 * fps * 2
        self.pipeline = Gst.parse_launch(
            f'appsrc name=source is-live=true format=time do-timestamp=true '
            f'caps="video/x-raw,format=GRAY8,width={width},height={height*2},framerate={fps}/1" '
            f'! shmsink name=output shm-size={shm_bytes} '
            'wait-for-connection=false sync=false')
        self.pipeline.get_by_name('output').set_property('socket-path', str(path))
        self.source = self.pipeline.get_by_name('source')
        self.pipeline.set_state(Gst.State.PLAYING)

    def push(self, payload):
        buffer = self.Gst.Buffer.new_allocate(None, len(payload), None)
        buffer.fill(0, payload)
        if self.source.emit('push-buffer', buffer) != self.Gst.FlowReturn.OK:
            raise RuntimeError('SHM camera rejected frame')
        message = self.pipeline.get_bus().pop_filtered(self.Gst.MessageType.ERROR)
        if message:
            raise RuntimeError(str(message.parse_error()))

    def close(self):
        self.pipeline.set_state(self.Gst.State.NULL)


def main():
    path, w, h, fps = sys.argv[1:]
    camera = GstCamera(path, int(w), int(h), fps=int(fps))
    try:
        print('ready', flush=True)
        size = int(w) * int(h) * 6
        while frame := sys.stdin.buffer.read(size):
            if len(frame) != size:
                raise ValueError('Truncated RGB-D camera frame')
            camera.push(frame)
            print('ok', flush=True)
    finally:
        camera.close()


if __name__ == '__main__':
    main()
