"""Reference flight software for the 767: holds altitude, heading and airspeed.

This is the worked example. Write your own in my_fsw.py. The simulator creates FlightSoftware() once, then calls
step(sensors, targets, dt) 50 times a second and flies the Commands it returns.

  sensors   see B767.sensors(): degrees, feet, knots, feet per minute. airspeed_kt has three values and aoa_deg two,
            because any one of them can fail
  targets   {"alt_ft", "heading_deg", "speed_kt", "flaps"}
"""
import math

from .aircraft import MMO, VMO_KT, Commands


def clip(x, lo, hi):
    return max(lo, min(hi, x))


def wrap180(a):
    return (a + 180) % 360 - 180


class FlightSoftware:
    name = "reference autopilot"

    def __init__(self):
        self.speed = None                 # filtered airspeed
        self.accel = 0.0                  # kt/s
        self.i_pitch = self.i_thr = self.i_yaw = self.i_roll = self.vs_i = 0.0
        self.thr = None
        self.flight_path_aoa = None
        self.warnings = []

    def step(self, s, targets, dt):
        self.warnings = []
        # --- sensors: vote, never trust one
        v = sorted(s["airspeed_kt"])[1]                                          # the middle of three
        if max(abs(x - v) for x in s["airspeed_kt"]) > 10:
            self.warnings.append("AIRSPEED DISAGREE")
        aoa = None if abs(s["aoa_deg"][0] - s["aoa_deg"][1]) > 4 else sum(s["aoa_deg"]) / 2
        if aoa is None:
            self.warnings.append("AOA DISAGREE")                                 # two can't be voted: do without
        if self.speed is None:
            self.speed, self.thr = v, sum(s["n1"]) / 2
            self.flight_path_aoa = s["pitch_deg"]
        old = self.speed
        self.speed += (v - self.speed) * dt / 0.7
        self.accel += ((self.speed - old) / dt - self.accel) * dt / 1.0
        V = max(s["tas_kt"], 100.0)
        sched = clip((250.0 / max(self.speed, 110.0)) ** 2, 0.4, 3.0)            # surfaces bite harder at speed

        # --- speed: autothrottle, inside the airframe's limits
        vmax = min(VMO_KT, MMO / max(s["mach"], 0.2) * self.speed) - 5
        ev = clip(min(targets["speed_kt"], vmax) - self.speed, -20, 20)
        demand = 0.045 * ev - 0.25 * self.accel + self.i_thr
        thr = clip(self.thr + demand, 0.0, 1.0)
        if 0 < thr < 1 or (thr >= 1) != (ev > 0):
            self.i_thr += 0.0035 * ev * dt

        # --- altitude -> vertical speed -> flight path -> pitch
        ea = targets["alt_ft"] - s["alt_ft"]
        climb = 1500.0 if s["alt_ft"] > 25000 else 2200.0
        vs = clip(6.0 * ea, -2000.0, climb)
        short = targets["speed_kt"] - self.speed - 8                             # too slow at full thrust: speed before height
        if short > 0 and thr > 0.97:
            vs = min(vs, clip(climb - 150 * short, -1000, climb))
        self.vs_i = clip(self.vs_i + 0.00025 * (vs - s["vs_fpm"]) * dt, -3, 3)
        gamma = math.degrees(math.asin(clip(s["vs_fpm"] / 101.27 / V, -0.5, 0.5)))
        self.flight_path_aoa += (s["pitch_deg"] - gamma - self.flight_path_aoa) * dt / 3.0
        pitch_cmd = clip(math.degrees(vs / 101.27 / V) + self.flight_path_aoa + self.vs_i, -10, 18)
        if aoa is not None and aoa > 11:                                         # stall protection
            self.warnings.append("STALL PROTECTION")
            pitch_cmd = min(pitch_cmd, s["pitch_deg"] - 1.5 * (aoa - 11))
        roll = s["roll_deg"]
        turn_q = math.degrees(9.81 / (V * 0.5144)) * math.sin(math.radians(roll)) * math.tan(math.radians(clip(roll, -60, 60)))
        eq = 0.8 * clip(pitch_cmd - s["pitch_deg"], -4, 4) + turn_q - s["pitch_rate"]
        self.i_pitch = clip(self.i_pitch + 0.05 * sched * eq * dt, -0.6, 0.6)
        elevator = clip(0.045 * sched * eq + self.i_pitch, -1, 1)
        # the stabilizer slowly takes over any steady elevator, so the elevator keeps its full travel
        trim = clip(1.5 * self.i_pitch, -1, 1)

        # --- heading -> bank -> roll rate
        bank = clip(1.1 * wrap180(targets["heading_deg"] - s["heading_deg"]), -25, 25)
        ep = clip(0.7 * (bank - roll), -6, 6) - s["roll_rate"]
        self.i_roll = clip(self.i_roll + 0.03 * ep * dt, -0.8, 0.8)              # holds aileron against a steady pull (engine out)
        aileron = clip(0.08 * sched ** 0.5 * ep + self.i_roll, -1, 1)

        # --- yaw: damp the Dutch roll, and remove sideslip (what an engine failure leaves behind)
        coordinated = math.degrees(9.81 / (V * 0.5144)) * math.sin(math.radians(roll))
        self.i_yaw = clip(self.i_yaw - 0.9 * s["ny"] * dt, -0.9, 0.9)
        rudder = clip(0.05 * sched * (coordinated - s["yaw_rate"]) - 0.8 * s["ny"] + self.i_yaw, -1, 1)
        return Commands(aileron=aileron, elevator=elevator, rudder=rudder, trim=trim, throttle=(thr, thr), flaps=targets.get("flaps", 0))
