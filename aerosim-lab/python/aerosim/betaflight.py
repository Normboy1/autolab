"""Fly a lab multirotor with real Betaflight firmware (SITL) in the loop.

Betaflight's SITL target (make TARGET=SITL in a Betaflight source tree) is the
flight-controller firmware built for a PC. It talks to a simulator over UDP:

    simulator -> Betaflight  UDP 9003  fdm_packet: time, gyro, specific force, attitude, velocity, position
                                       (4.5 adds static pressure)
    simulator -> Betaflight  UDP 9004  rc_packet: time and 16 receiver channels (4.5 only)
    Betaflight -> simulator  UDP 9002  servo_packet: 4 motor outputs 0..1 (one per fdm_packet)
    UART1 on TCP 5761: MSP (status; on 4.4 also the receiver input) and the CLI

Use Betaflight 4.5 (tested with 4.5.2). On 4.4 (tested with 4.4.3) the receiver input has to go
through MSP, which the firmware works through one command per serial-task tick, so stick inputs
arrive late (hundreds of ms); 4.5 reads them from UDP straight away.

The lab sends one fdm_packet per physics step and waits for the motor reply before
stepping, so the firmware sees every IMU sample. Betaflight 4.4's SITL keeps its own
clock and sets its speed from sim time over wall time between packets, so the steps
are paced to a steady fraction of real time (rate=1.0 by default; lower it on a slow
machine). A reply that misses its step's slot is counted and the last motor values hold.

Packet layouts follow Betaflight's src/main/target/SITL/target.h (GPL-3.0);
nothing from Betaflight is copied here. The firmware itself is not shipped with
the lab: build it yourself (see docs/betaflight.md).
"""
import os
import socket
import struct
import subprocess
import time

import numpy as np

FDM_44 = struct.Struct("<17d")   # timestamp, gyro[3], accel[3], quat[4], vel[3], pos[3]
FDM_45 = struct.Struct("<18d")   # the same plus static pressure (Pa), Betaflight 4.5
RC_45 = struct.Struct("<d16H")   # timestamp, 16 channels (us), Betaflight 4.5 on UDP 9004
SERVO = struct.Struct("<4f")

# Betaflight motor order on a quad X is 1 RR, 2 FR, 3 RL, 4 FL; the SITL sends them as
# [FR, RL, FL, RR], which is also the lab's quad_x order, so no remapping is needed.

# MSP v1 commands used here
MSP_API_VERSION = 1
MSP_STATUS_EX = 150
MSP_SET_RAW_RC = 200

ARMING_FLAGS = ["NOGYRO", "FAILSAFE", "RXLOSS", "BADRX", "BOXFAILSAFE", "RUNAWAY", "CRASH", "THROTTLE", "ANGLE",
                "BOOTGRACE", "NOPREARM", "LOAD", "CALIB", "CLI", "CMS", "BST", "MSP", "PARALYZE", "GPS", "RESCUE",
                "RPMFILTER", "REBOOT_REQD", "DSHOT_BBANG", "NO_ACC_CAL", "MOTOR_PROTO", "ARMSWITCH"]

# A setup that makes the firmware usable from code: arm on AUX1, linear rates (stick x max rate),
# PWM motor output as the SITL expects, and no angle limit for arming.
DEFAULT_CLI = [
    "aux 0 0 0 1700 2100 0 0",
    "set motor_pwm_protocol = PWM",
    "set rates_type = ACTUAL",
    "set roll_rc_rate = 67", "set pitch_rc_rate = 67", "set yaw_rc_rate = 40",
    "set roll_srate = 67", "set pitch_srate = 67", "set yaw_srate = 40",
    "set roll_expo = 0", "set pitch_expo = 0", "set yaw_expo = 0",
    "set small_angle = 180",
]
MAX_RATE_DPS = (670.0, 670.0, 400.0)   # what the rates above give at full stick (roll, pitch, yaw)


def msp_frame(cmd, payload=b""):
    body = bytes([len(payload), cmd]) + payload
    ck = 0
    for b in body:
        ck ^= b
    return b"$M<" + body + bytes([ck])


class Msp:
    """Minimal MSP v1 client over TCP."""

    def __init__(self, host="127.0.0.1", port=5761, timeout=10.0):
        end = time.monotonic() + timeout
        while True:
            try:
                self.s = socket.create_connection((host, port), timeout=5)
                self.s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)   # no batching of RC frames
                break
            except OSError:
                if time.monotonic() > end:
                    raise
                time.sleep(0.2)
        self.buf = b""
        self.latest = {}

    def send(self, cmd, payload=b""):
        self.s.sendall(msp_frame(cmd, payload))

    def request(self, cmd, payload=b"", timeout=2.0):
        self.send(cmd, payload)
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            k = self.buf.find(b"$M")
            if k >= 0 and len(self.buf) >= k + 5:
                n, c = self.buf[k + 3], self.buf[k + 4]
                if len(self.buf) >= k + 6 + n:
                    data = self.buf[k + 5:k + 5 + n]
                    self.buf = self.buf[k + 6 + n:]
                    if c == cmd:
                        return data
                    continue
            try:
                self.s.settimeout(max(0.01, end - time.monotonic()))
                chunk = self.s.recv(4096)
            except socket.timeout:
                break
            if not chunk:
                break
            self.buf += chunk
        raise TimeoutError(f"no MSP reply to {cmd}")

    def set_rc(self, channels):
        self.send(MSP_SET_RAW_RC, struct.pack("<%dH" % len(channels), *[int(c) for c in channels]))

    def poll(self):
        """Read whatever has arrived without waiting; keep the latest reply to each command."""
        self.s.setblocking(False)
        try:
            while True:
                c = self.s.recv(4096)
                if not c:
                    break
                self.buf += c
        except (BlockingIOError, OSError):
            pass
        self.s.setblocking(True)
        while True:
            k = self.buf.find(b"$M")
            if k < 0 or len(self.buf) < k + 5:
                break
            n, c = self.buf[k + 3], self.buf[k + 4]
            if len(self.buf) < k + 6 + n:
                break
            self.latest[c] = self.buf[k + 5:k + 5 + n]
            self.buf = self.buf[k + 6 + n:]

    @staticmethod
    def parse_status(d):
        """MSP_STATUS_EX payload to (armed, [arming-disable flag names])."""
        armed = bool(struct.unpack_from("<I", d, 6)[0] & 1)       # flight-mode bit 0 is ARM
        n = d[15]                                                  # bytes of extra flight-mode flags
        flags = struct.unpack_from("<I", d, 17 + n)[0]
        return armed, [name for i, name in enumerate(ARMING_FLAGS) if flags & (1 << i)]

    def arming_disabled(self):
        """Blocking query; use before flying (a pause in the receiver input disarms Betaflight)."""
        return self.parse_status(self.request(MSP_STATUS_EX))[1]

    def close(self):
        self.s.close()


class BetaflightSitl:
    """Start and configure a Betaflight SITL binary in its own working folder (it keeps eeprom.bin there)."""

    def __init__(self, elf, workdir, cli=DEFAULT_CLI, log=None):
        self.elf = os.path.abspath(elf)
        self.workdir = workdir
        self.cli = list(cli)
        self.log = log
        self.proc = None

    def _start(self):
        os.makedirs(self.workdir, exist_ok=True)
        out = open(self.log, "ab") if self.log else subprocess.DEVNULL
        self.proc = subprocess.Popen([self.elf], cwd=self.workdir, stdout=out, stderr=subprocess.STDOUT)

    @staticmethod
    def connect(port=5761, timeout=10.0):
        """UART1 opens once the firmware has booted. Connect once and keep the socket: the SITL's
        TCP UART serves one client, and a probe connection that closes can drop the next one."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            try:
                return socket.create_connection(("127.0.0.1", port), timeout=5)
            except OSError:
                time.sleep(0.2)
        raise RuntimeError(f"Betaflight SITL did not open TCP {port}")

    @staticmethod
    def wait_ready(sock, timeout=15.0):
        """The TCP port opens before the firmware finishes booting; poll MSP_API_VERSION until it answers."""
        end = time.monotonic() + timeout
        sock.settimeout(0.5)
        while time.monotonic() < end:
            sock.sendall(msp_frame(MSP_API_VERSION))
            try:
                if b"$M>" in sock.recv(4096):
                    return
            except socket.timeout:
                pass
        raise RuntimeError("Betaflight SITL did not answer MSP")

    @staticmethod
    def _read_prompt(sock, timeout=3.0):
        """Read CLI output until the '# ' prompt (or the reboot message)."""
        out = b""
        end = time.monotonic() + timeout
        sock.settimeout(0.2)
        while time.monotonic() < end:
            try:
                c = sock.recv(4096)
            except socket.timeout:
                continue
            if not c:
                break
            out += c
            if out.endswith(b"# ") or b"Rebooting" in out:
                break
        return out.decode(errors="replace")

    def configure(self, attempts=3):
        """Apply the CLI settings and save; the firmware reboots (exits) on save, so start it again."""
        for k in range(attempts):
            try:
                return self._configure_once()
            except RuntimeError:
                self.stop()
                if k == attempts - 1:
                    raise

    def _configure_once(self):
        self._start()
        s = self.connect()
        try:
            self.wait_ready(s)
            s.sendall(b"#")
            banner = self._read_prompt(s)
            if "CLI" not in banner:
                raise RuntimeError("Betaflight did not enter its CLI")
            self.transcript = [banner]
            for line in self.cli + ["save"]:
                s.sendall(line.encode() + b"\r\n")
                reply = self._read_prompt(s, timeout=5.0)
                self.transcript.append(reply)
                if "Invalid" in reply or "ERROR" in reply:
                    raise ValueError(f"Betaflight CLI rejected {line!r}: {reply.strip()}")
                if line == "save" and "Rebooting" not in reply:
                    raise RuntimeError("Betaflight did not save its settings")
                if line != "save" and not reply.rstrip().endswith("#"):
                    raise RuntimeError(f"no CLI prompt after {line!r}")
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        finally:
            s.close()

    def start(self, configure=True):
        if configure:
            self.configure()
        self._start()
        return self

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.proc.kill()


class BetaflightLink:
    """Drive a lab multirotor with Betaflight's motor outputs, in lockstep.

    rc():  stick inputs in [-1, 1] (roll, pitch, yaw) and [0, 1] (throttle), plus arm.
    rates_to_sticks(): body rates (rad/s) to sticks for the linear rates DEFAULT_CLI sets.
    """

    def __init__(self, sim, vehicle=0, host="127.0.0.1", fdm_port=9003, servo_port=9002, msp_port=5761,
                 rc_port=9004, rate=1.0, firmware="4.5", rc_hz=None):
        self.sim, self.i = sim, vehicle
        if firmware not in ("4.4", "4.5"):
            raise ValueError("firmware is '4.5' or '4.4'")
        self.firmware = firmware
        self.rc_addr = (host, rc_port)
        # receiver input: every step over UDP on 4.5; on 4.4 through MSP, which can't take more than ~50 Hz
        self.rc_period = 1.0 / (rc_hz or (500.0 if firmware == "4.5" else 50.0))
        self.origin_alt = 0.0          # metres above sea level of the world origin, for the barometer
        self.rate = float(rate)           # sim seconds per wall second
        self.out = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.fdm_addr = (host, fdm_port)
        self.inp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.inp.bind(("127.0.0.1", servo_port))
        self.msp = Msp(host, msp_port)
        BetaflightSitl.wait_ready(self.msp.s)
        self.msp.s.settimeout(5)
        self.motors = np.zeros(4)
        self.replies = 0
        self.missed = 0
        self.resyncs = 0
        self.channels = [1500, 1500, 1000, 1500, 1000, 1000, 1000, 1000]   # AETR + 4 aux
        self._last_rc = -1.0
        self._offset = 0.0          # added to sim time in the packets' timestamps
        self._anchor = None         # (wall time, sim time) the pacing counts from
        self._rc_count = 0

    def rc(self, roll=0.0, pitch=0.0, yaw=0.0, throttle=0.0, arm=False):
        c = self.channels
        c[0] = 1500 + 500 * float(np.clip(roll, -1, 1))
        c[1] = 1500 + 500 * float(np.clip(pitch, -1, 1))
        c[2] = 1000 + 1000 * float(np.clip(throttle, 0, 1))
        c[3] = 1500 + 500 * float(np.clip(yaw, -1, 1))
        c[4] = 1900 if arm else 1000

    @property
    def status(self):
        """(armed, arming-disable flags) from the latest status reply, or None before the first."""
        d = self.msp.latest.get(MSP_STATUS_EX)
        return Msp.parse_status(d) if d else None

    @property
    def armed(self):
        st = self.status
        return bool(st and st[0])

    def arm(self, timeout=25.0):
        """Throttle low; wait (switch off) until Betaflight has finished booting and calibrating
        (the SITL's simulated barometer takes up to about 15 s after start), then arm switch on until it reports armed (about a second). If it wants the switch
        cycled (ARMSWITCH, BADRX) it is flipped off and on. Returns True when armed; on failure
        `status` holds Betaflight's reasons."""
        busy = {"CALIB", "BOOTGRACE", "RXLOSS", "NOGYRO"}
        end = self.sim.time + timeout
        self.rc(throttle=0.0, arm=False)
        self._run(0.3)
        self._run(end - self.sim.time, until=lambda: bool(self.status) and not busy & set(self.status[1]))
        while self.sim.time < end:
            self.rc(throttle=0.0, arm=True)
            self._run(min(2.5, end - self.sim.time), until=lambda: self.armed or bool(
                self.status and {"ARMSWITCH", "BADRX"} & set(self.status[1]) and not self.status[0]))
            if self.armed:
                return True
            self.rc(throttle=0.0, arm=False)
            self._run(0.5)
        return False

    def disarm(self):
        self.rc(throttle=0.0, arm=False)
        self._run(0.3)

    def _run(self, seconds, until=None):
        end = self.sim.time + seconds
        while self.sim.time < end:
            self.step()
            if until is not None and until():
                return True
        return False

    @staticmethod
    def rates_to_sticks(p, q, r):
        """Body rates in rad/s (FRD: roll right, nose up, yaw right positive) to stick deflections
        for DEFAULT_CLI's linear rates. Pitch stick forward (+) is nose down, so it is -q."""
        d = np.degrees([p, -q, r]) / np.array(MAX_RATE_DPS)
        return float(d[0]), float(d[1]), float(d[2])

    @staticmethod
    def hover_throttle(mass, max_thrust_per_rotor, rotors=4, g=9.80665):
        """Throttle stick that holds a hover: the motor command whose thrust carries the weight
        (thrust ~ command squared), which Betaflight's throttle passes through about one to one."""
        return float(np.sqrt(mass * g / (rotors * max_thrust_per_rotor)))

    @staticmethod
    def ctbr_to_sticks(thrust_ratio, p, q, r, hover_throttle=0.5):
        """Collective thrust (as a fraction of hover thrust) and body rates to the four sticks.
        Thrust goes roughly with motor speed squared and Betaflight's throttle maps to motor
        command about linearly, so throttle = hover_throttle * sqrt(thrust_ratio). Find
        hover_throttle from the vehicle with hover_throttle()."""
        roll, pitch, yaw = BetaflightLink.rates_to_sticks(p, q, r)
        thr = hover_throttle * float(np.sqrt(max(thrust_ratio, 0.0)))
        return roll, pitch, yaw, float(np.clip(thr, 0.0, 1.0))

    def _send_state(self, stamp, deadline):
        st = self.sim.state(self.i)
        g, a = st["imu_gyro"], st["imu_accel"]
        fields = [stamp, g[0], g[1], g[2], a[0], a[1], a[2], *st["quaternion"], *st["velocity"], *st["position"]]
        if self.firmware == "4.5":
            alt = self.origin_alt - st["position"][2]
            pkt = FDM_45.pack(*fields, 101325.0 * (1.0 - 2.25577e-5 * alt) ** 5.25588)
        else:
            pkt = FDM_44.pack(*fields)
        self.out.sendto(pkt, self.fdm_addr)
        got = False
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                break
            self.inp.settimeout(left)
            try:
                data = self.inp.recv(64)
            except socket.timeout:
                break
            if len(data) == SERVO.size:
                self.motors = np.clip(np.array(SERVO.unpack(data)), 0.0, 1.0)
                got = True
                break
        if got:
            self.replies += 1
        else:
            self.missed += 1
        return got

    def _resync(self):
        """Betaflight's SITL sets its clock speed from the sim time and wall time between packets,
        so it only behaves when packets come at a steady pace. After a pause (the first packet, or
        anything slow on our side) send two packets that jump sim time by 50 ms each: the firmware
        skips its speed estimate for jumps over 20 ms and just notes the time, so the next paced
        packet measures the speed afresh."""
        t = self.sim.time
        for _ in range(2):
            self._offset += 0.05
            self._send_state(t + self._offset, time.monotonic() + 0.05)
        self._anchor = (time.monotonic(), t)
        self.resyncs += 1

    def step(self, n=1):
        """Send the state, take Betaflight's motor reply, step the physics n times.

        Steps are paced to `rate` x real time (Betaflight's SITL keeps its own clock and expects a
        steady flow). The motor reply for each packet is awaited until that step's wall-clock slot
        ends; a late reply counts in `missed` and the previous motor values are held."""
        t = self.sim.time
        if self._anchor is None or time.monotonic() - (self._anchor[0] + (t - self._anchor[1]) / self.rate) > 0.25:
            self._resync()
        if t - self._last_rc >= self.rc_period - 1e-9 or t < self._last_rc:   # receiver input
            if self.firmware == "4.5":
                ch = [int(c) for c in self.channels] + [1500] * (16 - len(self.channels))
                self.out.sendto(RC_45.pack(t + self._offset, *ch[:16]), self.rc_addr)
            else:
                self.msp.set_rc(self.channels)
            self._rc_count += 1
            if self._rc_count % max(1, int(0.1 / self.rc_period)) == 0:    # status at 10 Hz, unawaited
                self.msp.send(MSP_STATUS_EX)
            self.msp.poll()
            self._last_rc = t
        dt = self.sim.dt * n
        deadline = self._anchor[0] + (t + dt - self._anchor[1]) / self.rate
        self._send_state(t + self._offset, deadline)
        self.sim.set_actuators(self.i, self.motors.tolist())
        self.sim.step(n)
        left = deadline - time.monotonic()
        if left > 0:
            time.sleep(left)
        return self.motors

    def close(self):
        self.msp.close()
        self.out.close()
        self.inp.close()
