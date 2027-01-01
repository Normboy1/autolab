"""Tracks cars on the ground: EKF on [north, east, v_north, v_east], with the height taken from the terrain map."""
import numpy as np
from scipy.optimize import linear_sum_assignment

from .valley import RADAR, antenna

AMBIGUITY = RADAR.prf * RADAR.lam / 2      # closing speeds repeat at this interval


def wrap(v):
    return (v + AMBIGUITY / 2) % AMBIGUITY - AMBIGUITY / 2


class Geometry:
    """Converts between radar measurements (range, direction cosine, closing speed) and the ground."""

    def __init__(self, valley, pose):
        self.h, self.p, self.v = valley.height, pose["p"], pose["v"]
        self.nose, self.bore, _ = antenna(pose["R"])

    def locate(self, r, u):
        """Where the range sphere, the angle cone and the terrain meet, on the side the antenna faces."""
        down = -self.p[2] - 100.0
        side = np.array([self.bore[0], self.bore[1]]) / np.hypot(*self.bore[:2])
        fwd = np.array([side[1], -side[0]])
        fwd = fwd * np.sign(fwd @ self.nose[:2])
        a, b, c = fwd @ self.nose[:2], side @ self.nose[:2], self.nose[2]
        for _ in range(12):
            g = np.sqrt(max(r * r - down * down, 1.0))
            # solve a*x + b*y = r*u - c*down with x^2 + y^2 = g^2 and y > 0
            k, rho = r * u - c * down, np.hypot(a, b)
            th = np.arctan2(b, a) + np.arccos(np.clip(k / (g * rho), -1, 1))
            q = self.p[:2] + g * (np.cos(th) * fwd + np.sin(th) * side)
            down += 0.7 * (-self.p[2] - self.h(*q) - 1.0 - down)
        return q

    def observe(self, s):
        d = np.array([s[0], s[1], -self.h(s[0], s[1]) - 1.0]) - self.p
        r = np.linalg.norm(d)
        x = d / r
        return np.array([r, x @ self.nose, self.v @ x - s[2] * x[0] - s[3] * x[1]])

    def jacobian(self, s):
        step = np.array([1.0, 1.0, 0.1, 0.1])
        return np.column_stack([(self.observe(s + e) - self.observe(s - e)) / (2 * k) for e, k in zip(np.diag(step), step)])

    def ground_speed(self, r, u, v_close):
        """Speed towards (+) or away from the radar along the ground, platform motion removed."""
        return wrap(v_close - self.observe([*self.locate(r, u), 0, 0])[2])


class Track:
    def __init__(self, tid, z, R, geo, sigma_v=15.0):
        q = geo.locate(z[0], z[1])
        self.id, self.x = tid, np.array([*q, 0.0, 0.0])
        H = geo.jacobian(self.x)
        J = np.linalg.inv(H[:2, :2])
        self.P = np.diag([0, 0, sigma_v**2, sigma_v**2]).astype(float)
        self.P[:2, :2] = J @ R[:2, :2] @ J.T
        nu = z - geo.observe(self.x)
        nu[2] = wrap(nu[2])
        self.update(nu[2:], H[2:], R[2:, 2:])
        self.hits, self.misses, self.confirmed = [1], 0, False

    def predict(self, dt, q):
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + q * np.kron([[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]], np.eye(2))

    def update(self, nu, H, R):
        K = np.linalg.solve(H @ self.P @ H.T + R, H @ self.P).T
        self.x = self.x + K @ nu
        A = np.eye(4) - K @ H
        self.P = A @ self.P @ A.T + K @ R @ K.T


class Tracker:
    """Global nearest neighbour, 3 hits in 5 scans to confirm, dropped after `drop` misses in a row."""

    def __init__(self, q=1.0, gate=16.3, drop=6, sigma_r=3.0, floor=(0.002, 0.15)):
        self.q, self.gate, self.drop = q, gate, drop
        self.sigma_r, self.floor = sigma_r, np.diag(np.square(floor))
        self.tracks, self.count = [], 0

    def step(self, dets, geo, dt=1.0):
        Z = np.array([[d.r, d.u, d.v_close] for d in dets]).reshape(-1, 3)
        Rm = np.zeros((len(Z), 3, 3))
        for j, d in enumerate(dets):
            Rm[j, 0, 0], Rm[j, 1:, 1:] = self.sigma_r**2, d.cov + self.floor
        cost, cache = np.full((len(self.tracks), len(Z)), 1e6), []
        for i, t in enumerate(self.tracks):
            t.predict(dt, self.q)
            H, nu = geo.jacobian(t.x), Z - geo.observe(t.x)
            nu[:, 2] = wrap(nu[:, 2])
            d2 = np.einsum("ij,ij->i", nu, np.linalg.solve(H @ t.P @ H.T + Rm, nu[..., None])[..., 0])
            cost[i] = np.where(d2 < self.gate, d2, 1e6)
            cache.append((H, nu))
        used, hit = set(), set()
        for i, j in zip(*linear_sum_assignment(cost)):
            if cost[i, j] < 1e6:
                self.tracks[i].update(cache[i][1][j], cache[i][0], Rm[j])
                used.add(j), hit.add(i)
        for i, t in enumerate(self.tracks):
            t.hits = (t.hits + [int(i in hit)])[-5:]
            t.misses = 0 if i in hit else t.misses + 1
            t.confirmed |= sum(t.hits) >= 3
        self.tracks = [t for t in self.tracks if t.misses < self.drop and (t.confirmed or t.misses < 2)]
        for j in range(len(Z)):
            if j not in used:
                self.count += 1
                self.tracks.append(Track(self.count, Z[j], Rm[j], geo))
        return [t for t in self.tracks if t.confirmed]
