"""Domain randomisation for sim-to-real: draw a plausible *real* Stork instead of the nominal model.

Every range below is a build/environment tolerance you would actually see, not an arbitrary jitter:

  airframe     all-up mass -5..+10 % (print density, glue, wiring, payload), CG +-10 mm fore/aft
               (manual tolerance) +-2 mm lateral, inertia -10..+15 %
  aero         lift x0.93..1.05, drag x0.90..1.25 (print roughness, hinge gaps, antennas), pitch
               stability shift +-0.1 /rad, damping & lateral derivatives +-15 %, surface effectiveness
               x0.80..1.05 (hinge gaps, flex)
  props        thrust x0.88..0.98 of APC's computed data, power x1.00..1.10 (wind-tunnel comparisons),
               lift-rotor drag & translational lift x0.5..1.5
  motors       Kv +-3 %, winding resistance x0.9..1.3 (temperature), one lift motor 90-100 % efficient
  battery      cell resistance x0.9..1.6 (age, cold), capacity x0.90..1.00, start charge 85-100 %,
               avionics 10-20 W
  servos       speed x0.6..1.1, lag 10-40 ms, deadband 0.1-0.6 deg, trim error N(0, 1 deg) per surface
  atmosphere   ISA -15..+20 K
  wind         0-8 m/s at 6 m from any direction, turbulence x0.5..1.5 of MIL spec, gusts 0-2/min up to 5 m/s
  sensors      (ArduPilot SIM_ parameters) gyro/accel noise and bias, GPS noise 0.2-1.5 m and lag 80-250 ms,
               baro noise, airspeed noise, compass noise
"""
import numpy as np

from .components import Wind


def sample(seed, strength=1.0):
    """(fdm params, wind kwargs, ArduPilot SIM_ params) for one randomised aircraft. strength 0 = nominal."""
    r = np.random.default_rng(seed)
    k = float(strength)

    def U(lo, hi, nominal=1.0):
        return nominal + k * (r.uniform(lo, hi) - nominal)

    fdm = {
        "mass_scale": U(0.95, 1.10), "inertia_scale": U(0.90, 1.15),
        "cg_shift_m": [k * r.uniform(-0.010, 0.010), k * r.uniform(-0.002, 0.002), k * r.uniform(-0.005, 0.005)],
        "aero_scale": {"CL": U(0.93, 1.05), "CD": U(0.90, 1.25), "Cm": 1.0, "Cma_shift": k * r.uniform(-0.1, 0.1),
                       "lateral": U(0.85, 1.15), "damping": U(0.85, 1.15), "control": U(0.80, 1.05)},
        "prop_thrust_scale": U(0.88, 0.98, 0.93), "prop_power_scale": U(1.00, 1.10, 1.03),
        "rotor_drag": 0.02 * U(0.5, 1.5), "translational_lift": U(0.5, 1.5),
        "motor_scale": {"kv": U(0.97, 1.03), "rm": U(0.9, 1.3)},
        "lift_motor_efficiency": [1.0, 1.0, 1.0, 1.0],
        "battery": {"cell_r0": 0.013 * U(0.9, 1.6), "cell_ah": 4.5 * U(0.90, 1.00)},
        "battery_soc": U(0.85, 1.0, 1.0),
        "avionics_w": 14.0 + k * r.uniform(-4, 6),
        "servo": {"rate_dps": 360.0 * U(0.6, 1.1), "tau": 0.015 + k * r.uniform(-0.005, 0.025),
                  "deadband_deg": 0.25 + k * r.uniform(-0.15, 0.35)},
        "servo_trim_deg": [k * float(r.normal(0, 1.0)) for _ in range(4)],
        "dT": k * r.uniform(-15, 20),
    }
    fdm["lift_motor_efficiency"][int(r.integers(4))] = U(0.90, 1.0)
    wind = {"w20": k * r.uniform(0, 8), "direction_deg": r.uniform(0, 360), "intensity": U(0.5, 1.5),
            "gust_rate_per_min": k * r.uniform(0, 2), "gust_max": k * r.uniform(0, 5), "seed": int(seed)}
    sim = {"SIM_GYR1_RND": 0.15 * U(0.4, 2.0), "SIM_ACC1_RND": 0.25 * U(0.4, 2.0),
           "SIM_ACC1_BIAS_X": k * r.uniform(-0.15, 0.15), "SIM_ACC1_BIAS_Y": k * r.uniform(-0.15, 0.15),
           "SIM_ACC1_BIAS_Z": k * r.uniform(-0.15, 0.15),
           "SIM_GPS1_NOISE": 0.5 * U(0.4, 3.0), "SIM_GPS1_LAG_MS": int(120 * U(0.67, 2.1)),
           "SIM_BARO_RND": 0.3 * U(0.3, 2.0), "SIM_ARSPD_RND": 2.0 * U(0.5, 2.0), "SIM_MAG_RND": 5 * U(0.5, 3.0)}
    return fdm, wind, sim


def make_wind(w):
    return Wind(w["w20"], w["direction_deg"], w["intensity"], w["gust_rate_per_min"], w["gust_max"], seed=w["seed"])


def write_parm(sim, path):
    with open(path, "w") as f:
        for kk, v in sim.items():
            f.write(f"{kk} {v:.5g}\n" if isinstance(v, float) else f"{kk} {v}\n")
    return path
