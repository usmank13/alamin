"""Publish Isaac IMU samples to a local hardware bridge."""
import json
import socket
import time


class IsaacImu:
    def __init__(self, sensor, endpoint):
        self.sensor = sensor
        self.endpoint = str(endpoint)
        self.socket = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        self.socket.setblocking(False)
        self.previous = 0.

    def publish(self):
        if hasattr(self.sensor, "get_data"):
            data = self.sensor.get_data(read_gravity=True)
            frame = dict(data, lin_acc=data["linear_acceleration"], ang_vel=data["angular_velocity"])
        else:
            frame = self.sensor.get_current_frame(read_gravity=True)
        if frame['time'] <= self.previous:
            return
        self.previous = frame['time']
        sample = dict(timestamp_ns=time.time_ns(), accel=(frame['lin_acc'] / 9.81).tolist(),
                      gyro=frame['ang_vel'].tolist(), attitude=frame['orientation'].tolist())
        try:
            self.socket.sendto(json.dumps(sample).encode(), self.endpoint)
        except (FileNotFoundError, ConnectionRefusedError, BlockingIOError):
            # The sensor starts before the native consumer and drops old samples.
            pass

    def close(self):
        self.socket.close()
