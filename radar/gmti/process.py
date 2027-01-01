"""Signal processing chain: pulse compression -> Doppler -> STAP -> CFAR -> angle/Doppler refinement."""
from dataclasses import dataclass
import numpy as np
from .sim import chirp

N_ADJ = 3      # adjacent Doppler bins used by the extended factored approach (EFA)
N_BLOCK = 4    # range blocks; each is filtered with weights trained on the others
GUARD = 8      # gates dropped around the block under test


def range_filter(radar):
    """Hamming-weighted matched filter with unit noise gain."""
    h = chirp(radar, np.arange(radar.n_chirp) / radar.fs) * np.hamming(radar.n_chirp)
    return h / np.linalg.norm(h)


def range_correlation(radar):
    """Range gates per independent noise sample, in the variance-of-the-mean sense.

    The matched filter correlates noise between gates: complex correlation rho(k) at lag k, hence
    |rho(k)|^2 for power. A mean over n gates then has the variance of n / (sum of |rho|^2) samples.
    """
    h = range_filter(radar)
    return float(np.sum(np.abs(np.correlate(h, h, "full")) ** 2))


def pulse_compress(radar, raw, nfft=1024):
    h = range_filter(radar)
    H = np.conj(np.fft.fft(h, nfft))
    return np.fft.ifft(np.fft.fft(raw, nfft, axis=0) * H[:, None, None], axis=0)[:radar.n_gate]


def doppler_matrix(radar):
    """Rows are windowed DFT filters, scaled for unit noise gain."""
    M = radar.n_pulse
    w = np.hanning(M + 2)[1:-1]
    m = np.arange(M)
    return w / np.linalg.norm(w) * np.exp(-2j * np.pi * np.outer(m, m) / M)


def bin_speed(radar, k):
    """Closing speed at (possibly fractional) Doppler bin k, in [-v_platform, v_platform)."""
    f = (np.asarray(k, float) / radar.n_pulse + 0.5) % 1 - 0.5
    return f * radar.prf * radar.lam / 2


def cfar_scale(pfa, n_ref):
    return n_ref * (pfa ** (-1 / n_ref) - 1)


def ca_cfar(p, pfa, guard=4, ref=32, corr=1.0):
    """Cell-averaging CFAR along axis 0; edge cells use whatever reference cells exist.

    corr is the number of cells per independent sample (see range_correlation). Correlation leaves
    the mean unbiased but makes it noisier, so only the threshold factor uses the reduced count.
    """
    L = len(p)
    c = np.vstack([np.zeros((1, p.shape[1])), np.cumsum(p, 0)])
    i = np.arange(L)
    clip = lambda x: np.clip(x, 0, L)
    a0, a1, b0, b1 = clip(i - guard - ref), clip(i - guard), clip(i + guard + 1), clip(i + guard + 1 + ref)
    n = (a1 - a0) + (b1 - b0)
    mean = (c[a1] - c[a0] + c[b1] - c[b0]) / n[:, None]
    return p / (mean * cfar_scale(pfa, n / corr)[:, None])     # detection where ratio > 1


@dataclass
class Detection:
    r: float
    u: float
    v_close: float
    snr: float
    cov: np.ndarray      # 2x2 covariance of (u, v_close)


class Stap:
    """Post-Doppler adaptive processor (EFA) with an adaptive-matched-filter statistic."""

    def __init__(self, radar, T_hat, alive, loading=1.0):
        self.radar, self.T, self.alive, self.loading = radar, T_hat, alive, loading
        self.F = doppler_matrix(radar)

    def _steer(self, k, u, v):
        bins = np.arange(k - N_ADJ // 2, k + N_ADJ // 2 + 1) % self.radar.n_pulse
        s = (self.T @ self.radar.spatial(u))[self.alive]
        b = self.F[bins] @ self.radar.temporal(v)
        return (s[:, None, :, None] * b[None, :, None, :]).reshape(-1, s.shape[1], b.shape[1])

    def run(self, cube, u0):
        """AMF power map (gates x Doppler bins) at steering direction u0."""
        L, M = len(cube), self.radar.n_pulse
        D = np.einsum("lnm,km->lnk", cube[:, self.alive], self.F, optimize=True)
        out = np.empty((L, M))
        self.Rinv, self.data = {}, D
        edges = np.linspace(0, L, N_BLOCK + 1).astype(int)
        self.edges = edges
        gate = np.arange(L)
        for k in range(M):
            X = self._snap(k)
            v = self._steer(k, u0, bin_speed(self.radar, k))[:, 0, 0]
            for b in range(N_BLOCK):
                lo, hi = edges[b], edges[b + 1]
                tr = X[(gate < lo - GUARD) | (gate >= hi + GUARD)]
                R = tr.T @ tr.conj() / len(tr) + self.loading * np.eye(X.shape[1])
                Ri = np.linalg.inv(R)
                self.Rinv[k, b] = Ri
                w = Ri @ v
                out[lo:hi, k] = np.abs(X[lo:hi] @ w.conj()) ** 2 / np.real(v.conj() @ w)
        return out

    def _snap(self, k):
        bins = np.arange(k - N_ADJ // 2, k + N_ADJ // 2 + 1) % self.radar.n_pulse
        return self.data[:, :, bins].reshape(len(self.data), -1)

    def refine(self, l, k, u0, half_u=0.08):
        """Maximum-likelihood angle and speed: maximise the AMF statistic on a local grid."""
        b = np.searchsorted(self.edges, l, side="right") - 1
        Ri, x = self.Rinv[k, b], self._snap(k)[l]
        us = u0 + np.linspace(-half_u, half_u, 33)
        ks = k + np.linspace(-1, 1, 17)
        V = self._steer(k, us, bin_speed(self.radar, ks))
        num = np.abs(np.einsum("i,iuv->uv", (Ri @ x).conj(), V)) ** 2
        den = np.einsum("iuv,ij,juv->uv", V.conj(), Ri, V, optimize=True).real
        q = num / den
        i, j = np.unravel_index(np.argmax(q), q.shape)
        du, dv = us[1] - us[0], radar_step(self.radar) * (ks[1] - ks[0])
        est, cov = np.array([us[i], float(bin_speed(self.radar, ks[j]))]), np.diag([0.02, 1.0]) ** 2
        if 0 < i < len(us) - 1 and 0 < j < len(ks) - 1:
            # q is the log-likelihood, so its curvature gives the covariance. Near the clutter ridge
            # the peak is broad and tilted, and the tracker is told so.
            n = q[i - 1:i + 2, j - 1:j + 2]
            g = np.array([(n[2, 1] - n[0, 1]) / 2, (n[1, 2] - n[1, 0]) / 2])
            huv = (n[2, 2] - n[2, 0] - n[0, 2] + n[0, 0]) / 4
            H = np.array([[2 * n[1, 1] - n[0, 1] - n[2, 1], -huv], [-huv, 2 * n[1, 1] - n[1, 0] - n[1, 2]]])
            if np.linalg.eigvalsh(H)[0] > 0:
                S = np.diag([du, dv])
                est = est + S @ np.clip(np.linalg.solve(H, g), -1, 1)
                cov = S @ np.linalg.inv(H) @ S
        return est, cov, q[i, j]


def radar_step(radar):
    """Closing-speed width of one Doppler bin."""
    return radar.prf * radar.lam / 2 / radar.n_pulse


def conventional(radar, cube, T_hat, alive, u0):
    """Non-adaptive baseline: low-sidelobe beam followed by windowed Doppler filters."""
    from .array import synthesize
    w = synthesize(radar, T_hat, u0, alive)
    w = w / np.linalg.norm(w)
    y = np.einsum("lnm,n->lm", cube, w.conj())
    return np.abs(y @ doppler_matrix(radar).T) ** 2


def detect(radar, power, pfa, guard=4):
    """CFAR plus local-maximum thinning; returns a list of (gate, bin)."""
    ratio = ca_cfar(power, pfa, guard, corr=range_correlation(radar))
    hits = np.argwhere(ratio > 1)
    hits = hits[np.argsort(-power[hits[:, 0], hits[:, 1]])]
    keep = []
    for l, k in hits:
        if all(abs(l - a) > 4 or min((k - b) % radar.n_pulse, (b - k) % radar.n_pulse) > 3 for a, b in keep):
            keep.append((int(l), int(k)))
    return keep


def measure(radar, stap, power, cells, u0):
    """Convert detected cells into range, angle and closing-speed measurements."""
    out = []
    for l, k in cells:
        off = 0.0
        if 0 < l < len(power) - 1:
            a, b, c = np.log(power[l - 1:l + 2, k])
            if b >= a and b >= c and a + c < 2 * b:
                off = 0.5 * (a - c) / (a - 2 * b + c)
        (u, v), cov, q = stap.refine(l, k, u0)
        out.append(Detection(radar.r_min + (l + off) * radar.dr, u, v, q, cov))
    return out


def sinr_loss(radar, truth, T_hat, R, u0, speeds):
    """SINR relative to the noise-only optimum, for known covariance R. Returns three curves in dB.

    speeds are target radial speeds relative to the ground at u0.
    """
    a = truth.alive
    sel = np.repeat(a, radar.n_pulse)
    R = R[np.ix_(sel, sel)]
    s_true, s_hat = truth.response(radar, u0)[a, 0], (T_hat @ radar.spatial(u0))[a, 0]
    F = doppler_matrix(radar)
    from .array import synthesize
    w_sp = synthesize(radar, T_hat, u0, a)[a]
    Ri = np.linalg.inv(R)
    best = np.linalg.norm(s_true) ** 2 * radar.n_pulse
    full, efa, conv = [], [], []
    for v in speeds:
        vc = radar.v_platform * u0 + v
        b = radar.temporal(vc)[:, 0]
        t = np.kron(s_true, b)
        sinr = lambda w: abs(w.conj() @ t) ** 2 / np.real(w.conj() @ R @ w) / best
        full.append(sinr(Ri @ np.kron(s_hat, b)))
        k = int(round(vc * 2 / radar.lam / radar.prf * radar.n_pulse))
        bins = np.arange(k - 1, k + 2) % radar.n_pulse
        W = np.kron(np.eye(a.sum()), F[bins].conj().T)            # space-time -> EFA subspace
        w = W @ np.linalg.solve(W.conj().T @ R @ W, W.conj().T @ np.kron(s_hat, b))
        efa.append(sinr(w))
        conv.append(sinr(np.kron(w_sp, F[k % radar.n_pulse].conj())))
    return tuple(10 * np.log10(np.array(c)) for c in (full, efa, conv))
