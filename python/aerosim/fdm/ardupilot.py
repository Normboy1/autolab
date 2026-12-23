"""ArduPilot SITL <-> QuadplaneFDM over ArduPilot's JSON physics interface (lock-step).

ArduPilot (the same firmware that runs on the SpeedyBee F405 Wing) sends its servo/ESC outputs to UDP
9002 every physics frame; we step the flight-dynamics model by one frame and answer with the true
state. ArduPilot's SITL sensor drivers turn that into IMU/GPS/baro/compass/airspeed readings with the
noise, bias, lag and vibration set by its SIM_* parameters, and its own EKF3 estimates the state
from them, exactly as on the aircraft.

    bridge = ArduPilotBridge(fdm, home=(lat, lon, alt))
    bridge.serve()                      # blocks; or bridge.start() for a thread

Truth for rendering / analysis: bridge.latest (dict) and an optional UDP JSON broadcast (truth_port).
"""
import json
import math
import socket
import struct
import threading

import numpy as np

from .components import G0


class ArduPilotBridge:
    def __init__(self, fdm, port=9002, truth_port=None, substeps=1, on_frame=None, log=None):
        self.fdm = fdm
        self.port = port
        self.substeps = substeps
        self.truth_port = truth_port
        self.on_frame = on_frame                 # callback(fdm, pwm) after every frame
        self.log = log                           # list to append (t, state) at 50 Hz, or None
        self.latest = None
        self.pwm = [1500] * 16
        self.frames = 0
        self.running = True
        self.last_count = None
        self.addr = None
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("0.0.0.0", port))
        self.sock.settimeout(0.5)
        self.tsock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM) if truth_port else None
        self._t_pub = -1.0
        self.wall0 = None

    def start(self):
        th = threading.Thread(target=self.serve, daemon=True)
        th.start()
        return th

    def _reply(self):
        f = self.fdm
        s = f
        q = s.q
        msg = {"timestamp": s.t,
               "imu": {"gyro": [float(x) for x in s.w], "accel_body": [float(x) for x in s.accel_body]},
               "position": [float(x) for x in (s.p - self.origin)],
               "quaternion": [float(x) for x in q],
               "velocity": [float(x) for x in s.vel],
               "airspeed": float(s.eas),
               "battery": {"voltage": float(s.battery.voltage), "current": float(s.battery.current)}}
        return (json.dumps(msg, separators=(",", ":")) + "\n").encode()

    def serve(self):
        f = self.fdm
        self.origin = np.array([f.p[0], f.p[1], -f.ground(f.p[0], f.p[1])])     # home: ground under the start point
        while self.running:
            try:
                data, addr = self.sock.recvfrom(1024)
            except socket.timeout:
                continue
            if len(data) < 8:
                continue
            magic, rate, count = struct.unpack_from("<HHI", data, 0)
            if magic == 18458:
                n = 16
            elif magic == 29569:
                n = 32
            else:
                continue
            pwm = list(struct.unpack_from(f"<{n}H", data, 8))
            if self.last_count is not None and count < self.last_count:
                print("ArduPilot restarted (frame count went back): continuing", flush=True)
            if self.last_count is not None and count == self.last_count:
                self.sock.sendto(self._reply(), addr)               # duplicate frame: same answer
                continue
            self.last_count = count
            self.addr = addr
            self.pwm = pwm
            dt = 1.0 / max(rate, 50)
            for _ in range(self.substeps):
                f.step(pwm, dt / self.substeps)
            self.frames += 1
            self.sock.sendto(self._reply(), addr)
            if self.on_frame is not None:
                self.on_frame(f, pwm)
            if f.t - self._t_pub >= 0.02:
                self._t_pub = f.t
                st = f.state()
                st = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in st.items()}
                st["pwm"] = pwm[:9]
                self.latest = st
                if self.log is not None:
                    self.log.append(st)
                if self.tsock is not None:
                    try:
                        self.tsock.sendto(json.dumps(st).encode(), ("127.0.0.1", self.truth_port))
                    except OSError:
                        pass

    def close(self):
        self.running = False
        self.sock.close()


def ned_to_ll(origin_ll, n, e):
    lat0, lon0 = origin_ll
    return (lat0 + math.degrees(n / 6378137.0),
            lon0 + math.degrees(e / (6378137.0 * math.cos(math.radians(lat0)))))


_ = G0
