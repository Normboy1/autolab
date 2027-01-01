"""Receive-array imperfections, calibration, pattern synthesis and pointing-error budget."""
from dataclasses import dataclass
import numpy as np
from .params import Radar


@dataclass
class ArrayTruth:
    """Measured response = T @ ideal response. T holds coupling, gain/phase error, dead channels."""
    T: np.ndarray
    alive: np.ndarray

    def response(self, radar, u):
        return self.T @ radar.spatial(u)


def make_array(radar: Radar, rng, amp_db=1.0, phase_deg=15.0, coupling_db=-16.0, failed=()):
    n = radar.n_chan
    g = 10 ** (rng.normal(0, amp_db, n) / 20) * np.exp(1j * np.deg2rad(rng.normal(0, phase_deg, n)))
    k = np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
    coupling = (10 ** (coupling_db / 20) * np.exp(1j * 2.0)) ** k   # decays geometrically
    T = np.diag(g) @ coupling
    alive = np.ones(n, bool)
    alive[list(failed)] = False
    T[~alive] = 0
    return ArrayTruth(T, alive)


def ideal_array(radar):
    return ArrayTruth(np.eye(radar.n_chan, dtype=complex), np.ones(radar.n_chan, bool))


def chamber_measurement(radar, truth, rng, n_angles=61, snr_db=40.0, max_deg=60.0):
    """Simulated far-field range data: one snapshot per known source angle."""
    u = np.linspace(-1, 1, n_angles) * np.sin(np.deg2rad(max_deg))
    x = truth.response(radar, u)
    s = 10 ** (-snr_db / 20) / np.sqrt(2)
    return u, x + s * (rng.normal(size=x.shape) + 1j * rng.normal(size=x.shape))


def calibrate(radar, u, x, method="full", ridge=1e-3):
    """Estimate T from chamber data.

    'diagonal' fits one complex gain per channel. 'full' also fits mutual coupling; the ridge is
    needed because a +/-60 deg scan does not excite every mode of a half-wavelength array.
    The ridge shrinks toward the diagonal fit rather than toward zero.
    """
    A = radar.spatial(u)
    T0 = np.diag((x * A.conj()).mean(1))
    if method == "diagonal":
        return T0
    G = A @ A.conj().T / len(u)
    return T0 + ((x - T0 @ A) @ A.conj().T / len(u)) @ np.linalg.inv(G + ridge * np.eye(len(G)))


def synthesize(radar, T_hat, u0, alive, null_width=0.19, loading=1e-3):
    """Minimum sidelobe-energy weights with unit gain and zero slope at u0 (calibrated response).

    The slope constraint matters: without it, a dead channel pulls the beam peak off u0.

    Dead channels are removed first, so the remaining ones are re-optimised around the hole.
    """
    grid = np.linspace(-1, 1, 801)
    A = (T_hat @ radar.spatial(grid[np.abs(grid - u0) > null_width]))[alive]
    Q = A @ A.conj().T / A.shape[1]
    a0 = radar.spatial(u0)[:, 0]
    k = 2 * np.pi * radar.d / radar.lam * (np.arange(radar.n_chan) - np.arange(radar.n_chan)[alive].mean())
    C = (T_hat @ np.column_stack([a0, 1j * k * a0]))[alive]      # response and its slope at u0
    X = np.linalg.solve(Q + loading * np.eye(len(Q)), C)
    out = np.zeros(radar.n_chan, complex)
    out[alive] = X @ np.linalg.solve(C.conj().T @ X, np.array([1.0, 0.0]))
    return out


def pattern_metrics(radar, truth, w, u0, null_width=0.19):
    grid = np.linspace(-1, 1, 8001)
    p = np.abs(w.conj() @ truth.response(radar, grid)) ** 2
    main = np.abs(grid - u0) <= null_width
    peak = grid[main][np.argmax(p[main])]
    return dict(isl_db=float(10 * np.log10(p[~main].mean() / p[main].max())),
                psl_db=float(10 * np.log10(p[~main].max() / p[main].max())),
                pointing_mrad=float(1e3 * (np.arcsin(peak) - np.arcsin(u0))))


def pointing_sigma(radar, phase_rad):
    """First-order RMS pointing error (in u) of a uniform array with random phase errors."""
    n = radar.n_chan
    return phase_rad / (2 * np.pi * radar.d / radar.lam * np.sqrt(n * (n**2 - 1) / 12))


def pointing_monte_carlo(radar, phase_rad, rng, trials=2000):
    u = np.linspace(-0.03, 0.03, 601)
    e = np.exp(1j * rng.normal(0, phase_rad, (trials, radar.n_chan)))
    return float(np.std(u[np.argmax(np.abs(e @ radar.spatial(u)), axis=1)]))
