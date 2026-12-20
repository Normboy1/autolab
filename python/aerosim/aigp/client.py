"""Team-side link for the AIGP protocol: the same code talks to the lab's server or the official sim.

It listens for MAVLink on UDP 14550 and video on UDP 5600, feeds the racing
stack (or your own) and sends HEARTBEAT and SET_ATTITUDE_TARGET back. Nothing
here reads simulator truth: only what goes over the wire.

    python -m aerosim.aigp.client --track data/tracks/aigp_pq_hall.json

Swap `Racer` for your own object with the same four methods (on_attitude,
on_imu, on_frame, command) and the rest stays the same.
"""
import argparse
import json
import os
import socket
import time

import numpy as np

from . import spec

os.environ.setdefault("MAVLINK20", "1")

VIDEO_HEADER = __import__("struct").Struct(spec.VIDEO_HEADER)


def euler_to_quat(roll, pitch, yaw):
    cr, sr = np.cos(roll / 2), np.sin(roll / 2)
    cp, sp = np.cos(pitch / 2), np.sin(pitch / 2)
    cy, sy = np.cos(yaw / 2), np.sin(yaw / 2)
    return np.array([cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
                     cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy])


class VideoReceiver:
    """Reassemble JPEG frames from the 24-byte-header chunks. Incomplete frames are dropped."""

    def __init__(self, port=spec.VIDEO_PORT, host="0.0.0.0"):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8 << 20)
        self.sock.bind((host, port))
        self.sock.setblocking(False)
        self.parts = {}
        self.dropped = 0
        self.last_id = -1

    @property
    def port(self):
        return self.sock.getsockname()[1]

    def poll(self):
        """Return the newest complete frame as (frame_id, sim_time_s, jpeg_bytes), or None."""
        newest = None
        while True:
            try:
                d = self.sock.recv(65535)
            except BlockingIOError:
                break
            if len(d) < VIDEO_HEADER.size:
                continue
            fid, cid, total, size, psize, tns = VIDEO_HEADER.unpack_from(d)
            if fid <= self.last_id:
                continue
            entry = self.parts.setdefault(fid, {"total": total, "size": size, "t": tns, "chunks": {}})
            entry["chunks"][cid] = d[VIDEO_HEADER.size:VIDEO_HEADER.size + psize]
            if len(entry["chunks"]) == entry["total"]:
                jpeg = b"".join(entry["chunks"][k] for k in range(entry["total"]))
                del self.parts[fid]
                if len(jpeg) == entry["size"]:
                    for old in [k for k in self.parts if k < fid]:
                        del self.parts[old]
                        self.dropped += 1
                    self.last_id = fid
                    newest = (fid, entry["t"] * 1e-9, jpeg)
        return newest

    def close(self):
        self.sock.close()


def decode_jpeg(jpeg):
    import cv2
    bgr = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    return bgr[:, :, ::-1]


class AigpClient:
    """Run a racer against an AIGP-protocol sim.

    mavlink:  pymavlink connection string; 'udpin:0.0.0.0:14550' waits for the sim to send.
    """

    def __init__(self, racer, mavlink=f"udpin:0.0.0.0:{spec.MAVLINK_PORT}", video_port=spec.VIDEO_PORT,
                 heartbeat_hz=5.0, command_every_imu=2):
        from pymavlink import mavutil
        self.m = mavutil.mavlink_connection(mavlink, source_system=255, source_component=190)
        self.video = VideoReceiver(video_port)
        self.racer = racer
        self.hb_dt = 1.0 / heartbeat_hz
        self.cmd_every = command_every_imu          # 200 Hz IMU / 2 = 100 Hz commands, in sim time
        self.att_hist = []                          # (sim t, quaternion) to match frames to attitude
        self.imu_count = 0
        self.stats = {"imu": 0, "attitude": 0, "frames": 0, "commands": 0}
        self.sim_t = 0.0

    def _q_at(self, t):
        for tk, q in reversed(self.att_hist):
            if tk <= t:
                return q
        return self.att_hist[0][1] if self.att_hist else None

    def _send_command(self):
        mode, payload, thrust = self.racer.command(self.sim_t)
        ms = int(self.sim_t * 1000)
        if mode == "ctbr":
            r = [float(x) for x in payload]
            self.m.mav.set_attitude_target_send(ms, 1, 1, 0b10000000, [1, 0, 0, 0], r[0], r[1], r[2], float(thrust))
        else:
            q = [float(x) for x in payload]
            self.m.mav.set_attitude_target_send(ms, 1, 1, 0b00000111, q, 0, 0, 0, float(thrust))
        self.stats["commands"] += 1

    def run(self, max_wall=600.0, stop=None):
        wall0 = time.monotonic()
        next_hb = 0.0
        while time.monotonic() - wall0 < max_wall and not (stop and stop()):
            now = time.monotonic()
            if now >= next_hb and self.m.target_system is not None:
                next_hb = now + self.hb_dt
                self.m.mav.heartbeat_send(18, 8, 0, 0, 4)       # onboard controller, no autopilot
            msg = self.m.recv_match(blocking=True, timeout=0.01)
            while msg is not None:
                self._on_mavlink(msg)
                msg = self.m.recv_match(blocking=False)
            frame = self.video.poll()
            if frame is not None and self.att_hist:
                fid, t, jpeg = frame
                self.racer.on_frame(t, rgb=decode_jpeg(jpeg), q_capture=self._q_at(t))
                self.stats["frames"] += 1
            if getattr(self.racer, "finished", False):
                break
        return self.stats

    def _on_mavlink(self, msg):
        t = msg.get_type()
        if t == "HEARTBEAT" and self.m.target_system in (None, 0):
            self.m.target_system = msg.get_srcSystem()
        elif t == "ATTITUDE":
            self.sim_t = msg.time_boot_ms * 1e-3
            q = euler_to_quat(msg.roll, msg.pitch, msg.yaw)
            self.att_hist.append((self.sim_t, q))
            if len(self.att_hist) > 400:
                del self.att_hist[:100]
            self.racer.on_attitude(self.sim_t, q)
            self.stats["attitude"] += 1
        elif t == "HIGHRES_IMU":
            self.sim_t = msg.time_usec * 1e-6
            self.racer.on_imu(self.sim_t, np.array([msg.xacc, msg.yacc, msg.zacc]),
                              np.array([msg.xgyro, msg.ygyro, msg.zgyro]))
            self.stats["imu"] += 1
            self.imu_count += 1
            if self.att_hist and self.imu_count % self.cmd_every == 0:
                self._send_command()
        elif t == "TIMESYNC" and msg.tc1 == 0:
            self.m.mav.timesync_send(int(time.monotonic() * 1e9), msg.ts1)

    def close(self):
        self.video.close()
        self.m.close()


def main(argv=None):
    from .racer import Racer
    from .vision import GateDetector
    ap = argparse.ArgumentParser(description="Fly the lab's camera-only racer against an AIGP-protocol simulator.")
    ap.add_argument("--track", required=True, help="gate table (lab track JSON)")
    ap.add_argument("--mavlink", default=f"udpin:0.0.0.0:{spec.MAVLINK_PORT}")
    ap.add_argument("--video-port", type=int, default=spec.VIDEO_PORT)
    ap.add_argument("--ctbr", action="store_true", help="send body rates + thrust instead of attitude + thrust")
    a = ap.parse_args(argv)
    track = json.load(open(a.track))
    client = AigpClient(Racer(track, detector=GateDetector(), use_ctbr=a.ctbr), a.mavlink, a.video_port)
    try:
        print(client.run())
    finally:
        client.close()


if __name__ == "__main__":
    main()
