"""System parameters. Everything downstream derives from this one object."""
from dataclasses import dataclass
import numpy as np

C0 = 299_792_458.0


@dataclass(frozen=True)
class Radar:
    fc: float = 10e9            # carrier, Hz (X band)
    n_chan: int = 16            # receive channels along the flight axis
    n_pulse: int = 64           # pulses per coherent processing interval (CPI)
    bandwidth: float = 10e6     # LFM bandwidth, Hz
    fs: float = 12.5e6          # complex sample rate, Hz
    pulse_len: float = 10e-6    # s
    v_platform: float = 100.0   # m/s, along the array axis (side-looking)
    r_min: float = 3000.0       # first range gate, m
    n_gate: int = 500
    cnr_db: float = 40.0        # clutter/noise per channel per pulse at r_ref, compressed
    r_ref: float = 6000.0

    @property
    def lam(self): return C0 / self.fc
    @property
    def d(self): return self.lam / 2
    @property
    def prf(self): return 2 * self.v_platform / self.d   # DPCA condition: clutter slope 1
    @property
    def dr(self): return C0 / (2 * self.fs)
    @property
    def ranges(self): return self.r_min + self.dr * np.arange(self.n_gate)
    @property
    def n_chirp(self): return int(round(self.pulse_len * self.fs))
    @property
    def n_raw(self): return self.n_gate + self.n_chirp - 1
    @property
    def cpi(self): return self.n_pulse / self.prf

    def spatial(self, u):
        """Ideal channel response, shape (n_chan, len(u)); u = direction cosine along the array."""
        n = np.arange(self.n_chan)[:, None]
        return np.exp(2j * np.pi * self.d / self.lam * n * np.atleast_1d(u)[None, :])

    def temporal(self, v_close):
        """Pulse-to-pulse response for closing speed v_close (m/s), shape (n_pulse, len)."""
        m = np.arange(self.n_pulse)[:, None]
        fd = 2 * np.atleast_1d(v_close)[None, :] / self.lam
        return np.exp(2j * np.pi * fd * m / self.prf)
