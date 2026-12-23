"""Run ArduPlane SITL (real flight-controller firmware) against the Stork flight-dynamics model.

    sitl = StorkSITL("stork_vtol", weather="breezy", seed=1)
    sitl.start()            # physics process + arduplane; MAVLink on tcp:127.0.0.1:5760 and udp 14550
    ...
    sitl.truth()            # latest true state from the physics process (for rendering / scoring)
    sitl.stop()

The physics runs in its own process (no GIL contention with the autonomy / ground station) and
publishes the true state on a UDP port for rendering and scoring.
"""
import atexit
import json
import math
import multiprocessing as mp
import os
import shutil
import socket
import signal
import subprocess
import threading

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
AP_DIR = os.environ.get("ARDUPILOT_DIR", os.path.join(os.path.dirname(ROOT), "ext", "ardupilot"))
ORIGIN = (47.397742, 8.545594)          # lat, lon of the open world's local (0, 0) (same as surveillance.mav)
START = {"stork_vtol": ((-560.0, -860.0), 0.0), "stork": ((-1040.0, -900.0), 0.0)}

WEATHER = {   # w20 (m/s at 6 m), from-direction (deg), turbulence intensity, gusts per minute, gust max (m/s)
    "calm": (0.0, 270, 0.0, 0.0, 0.0),
    "light": (3.0, 250, 1.0, 0.0, 0.0),
    "breezy": (5.0, 240, 1.0, 0.5, 2.0),
    "windy": (8.0, 230, 1.0, 1.0, 4.0),
    "gusty": (6.0, 260, 1.5, 3.0, 6.0),
}


def ned_to_ll(n, e):
    return (ORIGIN[0] + math.degrees(n / 6378137.0),
            ORIGIN[1] + math.degrees(e / (6378137.0 * math.cos(math.radians(ORIGIN[0])))))


def surface_wind(weather="calm", wind_spec=None):
    """(speed m/s at 20 ft, direction it blows FROM in deg) for a weather preset or a randomized wind dict."""
    if wind_spec:
        return float(wind_spec["w20"]), float(wind_spec["direction_deg"])
    w20, wdir = WEATHER[weather][:2]
    return float(w20), float(wdir)


def launch_yaw(airframe, weather="calm", wind_spec=None):
    """Heading the aircraft starts on. The fixed wing is hand-launched INTO the wind, as an operator would:
    a downwind throw at 12 m/s into a 7 m/s tailwind leaves ~5 m/s of airspeed and stalls (Monte Carlo
    seeds 203/204/206). In calm air it faces down the runway."""
    (_, _), yaw = START[airframe]
    w, frm = surface_wind(weather, wind_spec)
    if airframe == "stork" and w > 1.0:
        return frm % 360.0
    return yaw


def _physics_proc(airframe, weather, seed, params, truth_port, ready, launch, wind_spec=None, port=9002):
    from ..surveillance.autonomy import world_sim
    from .ardupilot import ArduPilotBridge
    from .components import Wind
    from .quadplane import QuadplaneFDM
    ws = world_sim("calm", 1)
    def ground(n, e):
        return ws.terrain_height(float(n), float(e))
    if wind_spec:
        wind = Wind(wind_spec["w20"], wind_spec["direction_deg"], wind_spec["intensity"], wind_spec["gust_rate_per_min"],
                    wind_spec["gust_max"], seed=wind_spec.get("seed", seed))
    else:
        w20, wdir, inten, grate, gmax = WEATHER[weather]
        wind = Wind(w20, wdir, inten, grate, gmax, seed=seed)
    (n, e), _ = START[airframe]
    yaw = launch_yaw(airframe, weather, wind_spec)
    fdm = QuadplaneFDM(airframe, ground=ground, pos=(n, e), yaw_deg=yaw, wind=wind, params=params, seed=seed)
    import socket as _s
    cmd = _s.socket(_s.AF_INET, _s.SOCK_DGRAM)
    cmd.bind(("127.0.0.1", truth_port + 1))
    cmd.setblocking(False)

    def on_frame(f, pwm):
        # operator commands (the person at the launch point): {"cmd": "throw"} hand-launches the Stork
        try:
            c = json.loads(cmd.recv(4096))
        except (BlockingIOError, OSError, ValueError):
            return
        if c.get("cmd") == "throw" and not f.vtol:
            f.hand_launch(speed=float(c.get("speed", 12.0)), pitch_deg=float(c.get("pitch_deg", 8.0)))
    br = ArduPilotBridge(fdm, port=port, truth_port=truth_port, on_frame=on_frame)
    ready.set()
    br.serve()


def _sigterm(*_):
    # KeyboardInterrupt, not SystemExit: callers catch SystemExit as "this flight failed" and carry on
    raise KeyboardInterrupt("SIGTERM")


class StorkSITL:
    def __init__(self, airframe="stork_vtol", weather="calm", seed=1, params=None, workdir=None, speedup=1.0,
                 truth_port=None, gcs_udp=None, wipe=True, hand_launch=True, extra_parm=None, wind=None, instance=0):
        """instance I: ArduPilot's ports move by 10 I (MAVLink tcp 5760+10I, physics 9002+10I)."""
        self.instance = instance
        truth_port = truth_port or 9100 + 10 * instance
        gcs_udp = gcs_udp or 14550 + 10 * instance
        self.mavlink_url = f"tcp:127.0.0.1:{5760 + 10 * instance}"
        self.airframe, self.weather, self.seed = airframe, weather, seed
        self.params = params or {}
        self.speedup = speedup
        self.truth_port = truth_port
        self.gcs_udp = gcs_udp
        self.wipe = wipe
        self.hand_launch = hand_launch
        self.extra_parm = extra_parm
        self.wind = wind
        self.workdir = workdir or os.path.join(ROOT, "runs", "sitl", airframe)
        self.proc = None
        self.phys = None
        self._truth = None
        self._tsock = None

    def start(self, quiet=True):
        os.makedirs(self.workdir, exist_ok=True)
        # never leave a physics process / arduplane behind: clean up on exit and on SIGTERM (kill <pid>)
        atexit.register(self.stop)
        if threading.current_thread() is threading.main_thread() and signal.getsignal(signal.SIGTERM) == signal.SIG_DFL:
            signal.signal(signal.SIGTERM, _sigterm)
        ctx = mp.get_context("spawn")
        ready = ctx.Event()
        self.phys = ctx.Process(target=_physics_proc, args=(self.airframe, self.weather, self.seed, self.params,
                                                           self.truth_port, ready, self.hand_launch, self.wind,
                                                           9002 + 10 * self.instance), daemon=True)
        self.phys.start()
        if not ready.wait(60):
            raise RuntimeError("physics process did not start")
        self._tsock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._tsock.bind(("127.0.0.1", self.truth_port))
        self._tsock.setblocking(False)
        (n, e), _ = START[self.airframe]
        yaw = launch_yaw(self.airframe, self.weather, self.wind)
        lat, lon = ned_to_ll(n, e)
        from ..surveillance.autonomy import world_sim
        alt = world_sim("calm", 1).terrain_height(n, e)
        parms = [os.path.join(ROOT, "data", "ardupilot", "common.parm"),
                 os.path.join(ROOT, "data", "ardupilot", f"{self.airframe}.parm")]
        if self.extra_parm:
            parms.append(self.extra_parm)
        binary = os.path.join(AP_DIR, "build", "sitl", "bin", "arduplane")
        cmd = [binary, "--model", "JSON:127.0.0.1", "--speedup", str(self.speedup), f"-I{self.instance}",
               "--home", f"{lat:.7f},{lon:.7f},{alt:.2f},{yaw:.0f}", "--defaults", ",".join(parms),
               "--serial0", "tcp:0", "--serial1", f"udpclient:127.0.0.1:{self.gcs_udp}"]
        if self.wipe:
            cmd.append("-w")
            for f in ("eeprom.bin",):
                p = os.path.join(self.workdir, f)
                if os.path.exists(p):
                    os.remove(p)
        log = open(os.path.join(self.workdir, "arduplane.log"), "w")
        self.proc = subprocess.Popen(cmd, cwd=self.workdir, stdout=log, stderr=subprocess.STDOUT)
        return self

    def throw(self, speed=12.0, pitch_deg=8.0):
        """Hand-launch the fixed wing (the operator's throw)."""
        socket.socket(socket.AF_INET, socket.SOCK_DGRAM).sendto(
            json.dumps({"cmd": "throw", "speed": speed, "pitch_deg": pitch_deg}).encode(), ("127.0.0.1", self.truth_port + 1))

    def truth(self):
        """Latest true state from the physics process (dict), or None."""
        if self._tsock is None:
            return None
        while True:
            try:
                data = self._tsock.recv(65536)
            except (BlockingIOError, OSError):
                break
            self._truth = json.loads(data)
        return self._truth

    def stop(self):
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        if self.phys is not None:
            self.phys.terminate()
            self.phys.join(3)
            if self.phys.is_alive():
                self.phys.kill()
            self.phys = None
        if self._tsock is not None:
            self._tsock.close()
            self._tsock = None
        self.proc = None

    def logs(self):
        d = os.path.join(self.workdir, "logs")
        return sorted(os.path.join(d, f) for f in os.listdir(d)) if os.path.isdir(d) else []


_ = shutil
