"""Raw I/Q generation: LFM echoes from ground clutter, movers and thermal noise (unit variance)."""
from dataclasses import dataclass
import numpy as np
from .params import C0


@dataclass
class Target:
    r: float          # m
    u: float          # direction cosine along the array
    v_close: float    # total closing speed seen by the radar, platform motion included (m/s)
    snr_db: float = -7.0   # per channel per pulse at r_ref, matched filter, at beam centre


def chirp(radar, t):
    """Unit-energy LFM evaluated at times t (s)."""
    k = radar.bandwidth / radar.pulse_len
    on = (t >= 0) & (t < radar.pulse_len - 1e-12)
    return on * np.exp(1j * np.pi * k * (t - radar.pulse_len / 2) ** 2) / np.sqrt(radar.n_chirp)


def tx_gain(radar, u, u0):
    """Two-way amplitude factor: uniform transmit beam at u0 times element patterns."""
    u = np.atleast_1d(u)
    af = np.abs(radar.spatial(u0).conj().T @ radar.spatial(u))[0] / radar.n_chan
    return af * (1 - u**2)


def clutter_patches(radar, u0, n_patch=360):
    """Azimuth patches over the illuminated half plane; powers sum to one."""
    u = np.sin(np.pi * ((np.arange(n_patch) + 0.5) / n_patch - 0.5))
    p = tx_gain(radar, u, u0) ** 2
    return u, p / p.sum()


def clutter_covariance(radar, truth, u0):
    """Clairvoyant space-time covariance (clutter + unit noise) at r_ref, channel-major."""
    u, p = clutter_patches(radar, u0)
    S, B = truth.response(radar, u), radar.temporal(radar.v_platform * u)
    V = (S[:, None, :] * B[None, :, :]).reshape(-1, len(u))
    R = (V * (p * 10 ** (radar.cnr_db / 10))) @ V.conj().T
    return R + np.eye(len(R))


def simulate_cpi(radar, truth, u0, targets, rng, clutter=True):
    """Return the raw cube, shape (n_raw, n_chan, n_pulse), before pulse compression."""
    L, N, M = radar.n_raw, radar.n_chan, radar.n_pulse
    cn = lambda *s: (rng.normal(size=s) + 1j * rng.normal(size=s)) / np.sqrt(2)
    cube = cn(L, N, M)
    if clutter:
        u, p = clutter_patches(radar, u0)
        S, B = truth.response(radar, u), radar.temporal(radar.v_platform * u)
        V = (S[:, None, :] * B[None, :, :]).reshape(-1, len(u))
        cnr = 10 ** (radar.cnr_db / 10) * (radar.r_ref / radar.ranges) ** 3
        refl = cn(radar.n_gate, len(u)) * np.sqrt(p * cnr[:, None])
        nfft = 1024
        h = np.fft.fft(chirp(radar, np.arange(radar.n_chirp) / radar.fs), nfft)
        # convolve the reflectivity with the pulse before expanding to space-time: far fewer FFTs
        echo = np.fft.ifft(np.fft.fft(refl, nfft, axis=0) * h[:, None], axis=0)[:L]
        cube += (echo @ V.T).reshape(L, N, M)
    t = np.arange(L) / radar.fs
    for tg in targets:
        amp = 10 ** (tg.snr_db / 20) * (radar.r_ref / tg.r) ** 2 * tx_gain(radar, tg.u, u0)[0]
        s = chirp(radar, t - 2 * (tg.r - radar.r_min) / C0)
        ph = np.exp(2j * np.pi * rng.random())
        cube += amp * ph * (s[:, None, None] * truth.response(radar, tg.u)[None, :, :]
                            * radar.temporal(tg.v_close).T[None, :, :])
    return cube
