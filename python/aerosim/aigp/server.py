"""An AIGP-style simulator front end: the lab speaks the protocol the official sim publishes.

What the AI Grand Prix technical spec (VADR-TS-002, issue 00.02) and teams'
write-ups describe, and what this server does:

  MAVLink 2 over UDP (default: the sim sends to 127.0.0.1:14550, as PX4 SITL
  does to a ground station, and answers whoever writes to it)
    sim -> client  HEARTBEAT (1 Hz), ATTITUDE, HIGHRES_IMU (200 Hz), TIMESYNC
    client -> sim  HEARTBEAT (at least 2 Hz), SET_ATTITUDE_TARGET,
                   SET_POSITION_TARGET_LOCAL_NED (each under 100 Hz)
  Video on UDP 5600: JPEG frames split into chunks, each with a 24-byte header
    frame_id u32, chunk_id u16, total_chunks u16, jpeg_size u32,
    payload_size u32, sim_time_ns u64  (little-endian here: a guess)
  No position, velocity or GPS is ever sent.

Guesses are marked in docs/aigp.md. The time base is sim time: every message
carries it, so a slower-than-real-time run (rendering is slow on a CPU) still
looks consistent to the client.
"""
import os
import socket
import struct
import time

import numpy as np

from .. import camera_model

from . import spec

os.environ.setdefault("MAVLINK20", "1")

VIDEO_HEADER = struct.Struct(spec.VIDEO_HEADER)          # 24 bytes
assert VIDEO_HEADER.size == 24
CHUNK_PAYLOAD = 1400                              # keeps each datagram under a typical MTU

# SET_ATTITUDE_TARGET type_mask bits (MAVLink common.xml)
IGNORE_ROLL_RATE, IGNORE_PITCH_RATE, IGNORE_YAW_RATE = 1, 2, 4
IGNORE_THRUST, IGNORE_ATTITUDE = 64, 128


def _mavlink():
    from pymavlink.dialects.v20 import common as mavlink2
    return mavlink2


def encode_jpeg(rgb, quality=85):
    import cv2
    ok, buf = cv2.imencode(".jpg", np.ascontiguousarray(rgb[:, :, ::-1]), [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return buf.tobytes()


def chunk_frame(frame_id, jpeg, sim_time_ns, chunk=CHUNK_PAYLOAD):
    """Split one JPEG into datagrams with the 24-byte header."""
    total = max(1, (len(jpeg) + chunk - 1) // chunk)
    out = []
    for k in range(total):
        part = jpeg[k * chunk:(k + 1) * chunk]
        out.append(VIDEO_HEADER.pack(frame_id, k, total, len(jpeg), len(part), sim_time_ns) + part)
    return out


class _Out:
    """pymavlink needs a file-like object to write frames to."""

    def __init__(self, sock):
        self.sock, self.addr = sock, None

    def write(self, data):
        if self.addr is not None:
            self.sock.sendto(data, self.addr)


class AigpSimServer:
    """Serve a lab Simulation over the AIGP protocol.

    sim:          aerosim.Simulation with a vehicle and a track loaded
    client:       (host, port) MAVLink goes to until a client writes from elsewhere
    video:        (host, port) for the JPEG chunks
    rate:         real-time factor (1.0 = wall clock; lower when rendering is slow)
    camera:       None for clean frames, or True / dict / CameraParams for the real-camera model
                  (aerosim.camera_model); its JPEG setting is ignored, the stream's own encode is used
    frame_delay:  None, or True / dict / FrameDelay: frames leave late, with jitter, and some never do
    jpeg_quality: quality of the stream's JPEG encode
    """

    def __init__(self, sim, vehicle=0, client=("127.0.0.1", spec.MAVLINK_PORT), video=("127.0.0.1", spec.VIDEO_PORT), bind_port=0,
                 rate=1.0, imu_hz=spec.IMU_HZ, attitude_hz=100.0, frame_hz=spec.FRAME_RATE, heartbeat_timeout=1.0,
                 render=True, camera=None, frame_delay=None, jpeg_quality=85, seed=None):
        mav = _mavlink()
        self.sim, self.i = sim, vehicle
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("0.0.0.0", bind_port))
        self.sock.setblocking(False)
        self.vsock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.video = video
        self.out = _Out(self.sock)
        self.out.addr = client
        self.mav = mav.MAVLink(self.out, srcSystem=1, srcComponent=1)
        self.rate, self.render = rate, render
        self.imu_dt, self.att_dt, self.frame_dt = 1.0 / imu_hz, 1.0 / attitude_hz, 1.0 / frame_hz
        self.hb_timeout = heartbeat_timeout
        self.last_client_hb = None          # sim time
        self.frame_id = 0
        self.commands = 0
        self.stats = {"heartbeats": 0, "attitude_targets": 0, "position_targets": 0, "timesync": 0, "frames": 0,
                      "rejected_fast": 0}
        self._last_cmd_wall = 0.0
        self._mode = None
        self.jpeg_quality = jpeg_quality
        cp = camera_model.params_from(camera)
        if cp is not None:
            cp.jpeg_quality = 0
            self.cam_model = camera_model.CameraModel(spec.K, (spec.WIDTH, spec.HEIGHT), spec.camera_to_body(), cp, seed=seed)
        else:
            self.cam_model = None
        if frame_delay is None or frame_delay is False:
            self.delay = None
        elif isinstance(frame_delay, camera_model.FrameDelay):
            self.delay = frame_delay
        else:
            self.delay = camera_model.FrameDelay(**(frame_delay if isinstance(frame_delay, dict) else {}), seed=seed)

    @property
    def port(self):
        return self.sock.getsockname()[1]

    # ----------------------------------------------------------------- inbound
    def _poll(self):
        while True:
            try:
                data, addr = self.sock.recvfrom(65535)
            except BlockingIOError:
                return
            self.out.addr = addr                        # answer whoever is flying
            try:
                msgs = self.mav.parse_buffer(data) or []
            except Exception:  # noqa: BLE001 - a bad datagram is dropped, as a real sim would
                continue
            for m in msgs:
                self._handle(m)

    def _set_mode(self, mode):
        if mode != self._mode:
            self.sim.set_mode(self.i, mode)
            self._mode = mode

    def _handle(self, m):
        t = m.get_type()
        if t == "HEARTBEAT":
            self.stats["heartbeats"] += 1
            self.last_client_hb = self.sim.time
        elif t == "TIMESYNC":
            self.stats["timesync"] += 1
            if m.tc1 == 0:
                self.mav.timesync_send(int(self.sim.time * 1e9), m.ts1)
        elif t == "SET_ATTITUDE_TARGET":
            self.stats["attitude_targets"] += 1
            thrust = None if m.type_mask & IGNORE_THRUST else float(np.clip(m.thrust, 0.0, 1.0))
            if m.type_mask & IGNORE_ATTITUDE:          # collective thrust + body rates (CTBR)
                self._set_mode("ctbr")
                self.sim.set_setpoint(self.i, body_rates=[float(m.body_roll_rate), float(m.body_pitch_rate),
                                                          float(m.body_yaw_rate)], thrust=thrust)
            else:
                self._set_mode("attitude_thrust")
                self.sim.set_setpoint(self.i, attitude=[float(x) for x in m.q], thrust=thrust)
        elif t == "SET_POSITION_TARGET_LOCAL_NED":
            self.stats["position_targets"] += 1
            ignore_pos = m.type_mask & 0b111 == 0b111
            if not ignore_pos:
                self._set_mode("position")
                self.sim.set_setpoint(self.i, position=[m.x, m.y, m.z], yaw=float(m.yaw))
            else:
                self._set_mode("velocity")
                self.sim.set_setpoint(self.i, velocity=[m.vx, m.vy, m.vz], yaw=float(m.yaw))

    # ----------------------------------------------------------------- outbound
    def _send_state(self, st, imu, att):
        t = self.sim.time
        ms = int(t * 1000)
        if att:
            q = st["quaternion"]
            roll, pitch, yaw = spec.quat_to_euler(q)
            w = st["imu_gyro"]
            self.mav.attitude_send(ms, roll, pitch, yaw, w[0], w[1], w[2])
        if imu:
            a, w = st["imu_accel"], st["imu_gyro"]
            self.mav.highres_imu_send(int(t * 1e6), a[0], a[1], a[2], w[0], w[1], w[2], 0, 0, 0, 0, 0, 0, 0,
                                      0b111111)

    def _capture(self):
        cam = self.sim.camera(self.i)
        rgb = np.asarray(cam["rgb"])
        if self.cam_model is not None:
            st = self.sim.state(self.i)
            v_body = spec.quat_to_R(st["quaternion"]).T @ np.asarray(st["velocity"])
            rgb = self.cam_model.apply(rgb, cam["depth"], st["imu_gyro"], v_body)
        jpeg = encode_jpeg(rgb, self.jpeg_quality)
        if self.delay is None:
            self._send_jpeg(self.sim.time, jpeg)
        else:
            self.delay.push(self.sim.time, jpeg)

    def _send_jpeg(self, t_capture, jpeg):
        for d in chunk_frame(self.frame_id, jpeg, int(t_capture * 1e9)):     # stamped with capture time
            self.vsock.sendto(d, self.video)
        self.frame_id += 1
        self.stats["frames"] += 1

    def _send_frame(self):
        self._capture()

    # ----------------------------------------------------------------- loop
    def run(self, max_time=480.0, stop=None):
        """Step until the race ends, max_time (the spec's 8-minute cap by default), or stop() is true."""
        sim, i = self.sim, self.i
        self._set_mode("attitude_thrust")
        sim.set_setpoint(i, attitude=[1, 0, 0, 0], thrust=0.0)
        t_imu = t_att = t_frame = t_hb = 0.0
        wall0, sim0 = time.monotonic(), sim.time
        while sim.time < max_time and not (stop and stop()):
            self._poll()
            t = sim.time
            st = sim.state(i)
            imu, att = t >= t_imu, t >= t_att
            if imu:
                t_imu += self.imu_dt
            if att:
                t_att += self.att_dt
            self._send_state(st, imu, att)
            if t >= t_hb:
                t_hb += 1.0
                self.mav.heartbeat_send(2, 0, 0, 0, 4)          # quadrotor, generic, active
                self.mav.timesync_send(0, int(t * 1e9))
            if self.render and t >= t_frame:
                t_frame += self.frame_dt
                self._send_frame()
            if self.delay is not None:
                for tc, jpeg in self.delay.pop(t):
                    self._send_jpeg(tc, jpeg)
            # lost client: cut thrust, like a failsafe
            if self.last_client_hb is not None and t - self.last_client_hb > self.hb_timeout:
                sim.set_setpoint(i, thrust=0.0)
            sim.step(1)
            rs = sim.race_stats(i)
            if rs["finished"] or rs["dnf"] or st["crashed"]:
                break
            if self.rate > 0:                                   # pace against the wall clock
                ahead = (sim.time - sim0) / self.rate - (time.monotonic() - wall0)
                if ahead > 0:
                    time.sleep(ahead)
        return sim.race_stats(i)

    def close(self):
        self.sock.close()
        self.vsock.close()


def main(argv=None):
    import argparse
    import json

    import aerosim
    ap = argparse.ArgumentParser(description="Serve an AeroSim Lab race over the AI Grand Prix protocol.")
    ap.add_argument("--scenario", default="scenarios/racing_aigp_pq.json")
    ap.add_argument("--track", help="track JSON to load instead of the scenario's own")
    ap.add_argument("--client", default=f"127.0.0.1:{spec.MAVLINK_PORT}", help="where MAVLink goes first")
    ap.add_argument("--video", default=f"127.0.0.1:{spec.VIDEO_PORT}", help="where camera chunks go")
    ap.add_argument("--rate", type=float, default=0.25,
                    help="real-time factor; rendering 640x360 on a CPU keeps up at about 0.25-0.3")
    ap.add_argument("--max-time", type=float, default=spec.MAX_RUN_S)
    a = ap.parse_args(argv)
    sim = aerosim.Simulation()
    sim.load_scenario(a.scenario)
    if a.track:
        sim.load_track_json(open(a.track).read())
    host, port = a.client.rsplit(":", 1)
    vhost, vport = a.video.rsplit(":", 1)
    srv = AigpSimServer(sim, client=(host, int(port)), video=(vhost, int(vport)), rate=a.rate)
    print(f"AIGP sim: MAVLink from UDP {srv.port} to {a.client}, video to {a.video}", flush=True)
    try:
        print(json.dumps(srv.run(max_time=a.max_time), default=float), flush=True)
    finally:
        srv.close()


if __name__ == "__main__":
    main()
