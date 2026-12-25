"""Structured C-grid around a sharp-trailing-edge airfoil, for 2D RANS; writes an OpenFOAM polyMesh.

Grid lines:
  i  runs along the C: the downstream outflow boundary -> along the lower wake cut -> trailing edge ->
     lower surface -> leading edge -> upper surface -> trailing edge -> upper wake cut -> outflow.
  j  runs away from the wall/wake cut to the farfield.
Construction: the j = 0 curve (wake cut + airfoil) is marched outward along smoothed normals with
geometric spacing from `first_cell` (wall-resolved for y+ ~ 1) to a farfield ~`farfield` chords away
(the NASA TMR grids sit ~500 c out). Normal smoothing grows with distance so the outer layers relax
into a near-circular farfield; near-wall layers stay orthogonal to the surface.

The 2D mesh is extruded one cell in z (front/back patches `empty`, as OpenFOAM needs for 2D).
Patches: `airfoil` (wall), `farfield` (outer C + outflow ends), `frontAndBack` (empty).
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np


def geometric(first, total, n):
    """n increments starting at `first` summing to `total` (ratio found by bisection)."""
    if first * n >= total:
        return np.full(n, total / n)
    lo, hi = 1.0 + 1e-9, 2.0
    for _ in range(200):
        r = 0.5 * (lo + hi)
        s = first * (r ** n - 1) / (r - 1)
        lo, hi = (r, hi) if s < total else (lo, r)
    return first * r ** np.arange(n)


def _resample(xy, n, cluster_le=0.002, cluster_te=0.0015):
    """Resample one surface (LE -> TE) to n+1 points with given end spacings (tanh-like by blending)."""
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])
    S = s[-1]
    # Vinokur-style two-sided stretching via the cosine map, then corrected to the end spacings
    t = np.linspace(0, 1, n + 1)
    u = 0.5 * (1 - np.cos(math.pi * t))
    # blend: pure cosine gives ~ S*(pi/n)^2/4 at each end; mix in uniform to meet the requested sizes
    target = max(cluster_le, cluster_te)
    cos_end = S * (1 - math.cos(math.pi / n)) / 2
    w = np.clip((target - cos_end) / (S / n - cos_end), 0.0, 1.0)
    u = (1 - w) * u + w * t
    return np.column_stack([np.interp(u * S, s, xy[:, 0]), np.interp(u * S, s, xy[:, 1])])


class CGrid:
    def __init__(self, upper_fn, lower_fn=None, n_surface=256, n_wake=96, n_normal=160, first_cell=4e-6,
                 farfield=500.0, wake_length=None, te_spacing=None, le_spacing=0.0015, smooth=0.6,
                 wake_growth=0.0):
        """upper_fn(x) -> y on the upper surface for x in [0, 1] (lower = mirror unless lower_fn given)."""
        self.first_cell, self.farfield, self.wake_growth = first_cell, farfield, wake_growth
        wake_length = farfield if wake_length is None else wake_length
        x = 0.5 * (1 - np.cos(np.linspace(0, math.pi, 4001)))
        up = np.column_stack([x, upper_fn(x)])
        lo = np.column_stack([x, lower_fn(x) if lower_fn else -upper_fn(x)])
        up[-1, 1] = lo[-1, 1] = 0.0
        half = n_surface // 2
        up = _resample(up, half, le_spacing)
        lo = _resample(lo, half, le_spacing)
        ds_te = float(np.hypot(*(up[-1] - up[-2]))) if te_spacing is None else te_spacing
        dw = geometric(ds_te, wake_length, n_wake)
        wx = 1.0 + np.concatenate([[0], np.cumsum(dw)])               # TE -> outflow
        wake = np.column_stack([wx, np.zeros_like(wx)])
        # C curve: outflow -> wake (lower side) -> TE -> lower -> LE -> upper -> TE -> wake -> outflow
        c = np.vstack([wake[::-1], lo[::-1][1:], up[1:], wake[1:]])
        self.n_wake, self.n_surf = n_wake, n_surface
        self.i_te_lo, self.i_te_up = n_wake, n_wake + n_surface
        # wall spacing on each line: `first_cell` on the airfoil; in the wake (no wall, no y+ target) it
        # grows as first_cell + wake_growth*(x-1)^2, so the far-wake cut cells are not 4e-6 x 100 c slivers
        xw = np.maximum(c[:, 0] - 1.0, 0.0)
        firsts = first_cell + wake_growth * xw ** 2
        firsts[self.i_te_lo:self.i_te_up + 1] = first_cell
        self.firsts = firsts
        self.grid = self._march(c, [geometric(f, farfield, n_normal) for f in firsts], smooth)

    def _march(self, c, ds, smooth=None):
        """Grid lines from the C curve to a C-shaped farfield (half circle of radius R about the
        max-thickness station + lines y = -+R to the outflow plane).

        1. A natural end point for each line: straight down/up for the wake and the aft airfoil, along the
           surface normal for the nose.
        2. The spacing of those end points along the outer boundary is smoothed (in log space), so cell
           size grows gradually around the farfield: the natural mapping alone puts ~0.01 c wide slivers next
           to ~3 c wide cells 500 c out, which wrecks the pressure solve.
        3. Each line leaves the wall along the surface normal and turns onto the straight line to its end
           point within `blend` (0.1 c): orthogonal boundary-layer cells, no crossings further out.
        Near the TE the surface normals are blended toward vertical over the aft 15 % of chord, so lines
        there run parallel to the wake-cut lines instead of leaning into them."""
        ni = len(c)
        R = float(np.sum(ds[0]))
        t = np.zeros_like(c)
        t[1:-1] = c[2:] - c[:-2]
        t[0], t[-1] = c[1] - c[0], c[-1] - c[-2]
        t /= np.linalg.norm(t, axis=1)[:, None]
        nrm = np.column_stack([-t[:, 1], t[:, 0]])
        nrm[: self.i_te_lo + 1] = (0.0, -1.0)
        nrm[self.i_te_up:] = (0.0, 1.0)
        wt = np.clip((c[:, 0] - 0.85) / 0.15, 0.0, 1.0) ** 2
        side = np.where(np.arange(ni) <= (self.i_te_lo + self.i_te_up) // 2, -1.0, 1.0)
        surf = slice(self.i_te_lo, self.i_te_up + 1)
        nrm[surf] = (1 - wt[surf, None]) * nrm[surf] + wt[surf, None] * np.column_stack([np.zeros(ni), side])[surf]
        nrm /= np.linalg.norm(nrm, axis=1)[:, None]
        lo = np.arange(self.i_te_lo, (self.i_te_lo + self.i_te_up) // 2 + 1)
        up = np.arange((self.i_te_lo + self.i_te_up) // 2, self.i_te_up + 1)
        k_lo = lo[np.argmin(c[lo, 1])]
        k_up = up[np.argmax(c[up, 1])]
        xs = 0.5 * (c[k_lo, 0] + c[k_up, 0])
        x_out = float(c[0, 0])
        L1 = x_out - xs                                       # straight part of the outer boundary
        Lc = math.pi * R
        Ltot = 2 * L1 + Lc

        def outer(sig):                                       # arc length from the lower outflow corner
            sig = np.asarray(sig, float)
            P = np.zeros((len(sig), 2))
            a = sig < L1
            P[a] = np.column_stack([x_out - sig[a], np.full(a.sum(), -R)])
            b = (sig >= L1) & (sig <= L1 + Lc)
            ph = -0.5 * math.pi - (sig[b] - L1) / R
            P[b] = np.column_stack([xs + R * np.cos(ph), R * np.sin(ph)])
            cc = sig > L1 + Lc
            P[cc] = np.column_stack([xs + (sig[cc] - L1 - Lc), np.full(cc.sum(), R)])
            return P

        sig = np.zeros(ni)
        for i in range(ni):
            if i <= k_lo:
                sig[i] = x_out - c[i, 0] if c[i, 0] > xs else L1
            elif i >= k_up:
                sig[i] = L1 + Lc + max(0.0, c[i, 0] - xs)
            else:
                th = math.atan2(nrm[i, 1], nrm[i, 0]) % (2 * math.pi)
                sig[i] = L1 + R * (1.5 * math.pi - th)
        sig = np.maximum.accumulate(sig)
        dsig = np.maximum(np.diff(sig), 1e-6 * Ltot)
        logd = np.log(dsig)
        w = max(3, ni // 12)
        kern = np.ones(w) / w
        for _ in range(4):
            logd = np.convolve(np.pad(logd, (w // 2, w - 1 - w // 2), mode="edge"), kern, mode="valid")
        dsig = np.exp(logd)
        sig = np.concatenate([[0.0], np.cumsum(dsig)]) * Ltot / np.sum(dsig)
        out = outer(sig)
        self.split = (int(k_lo), int(k_up), float(xs))
        blend = 0.1
        G = np.zeros((ni, len(ds[0]) + 1, 2))
        for i in range(ni):
            dist = np.concatenate([[0], np.cumsum(ds[i])])
            P0, P1 = c[i], out[i]
            D = float(np.linalg.norm(P1 - P0))
            # the wall spacing is exactly `first_cell` on every line; the line-length difference (D vs R)
            # is taken up far out. Scaling the whole distribution by D/R made the 100 c-long, 4e-6-thick
            # far-wake cells trapezoids whose centroids shift ~0.05 c: across the wake cut the two cell
            # centres then sit side by side and OpenFOAM sees ~90 deg non-orthogonality.
            sn = dist / dist[-1]
            d = dist * (1.0 + (D / dist[-1] - 1.0) * sn ** 2)
            line = (P1 - P0) / D
            ww = np.clip(d / blend, 0.0, 1.0)
            ww = ww * ww * (3 - 2 * ww)
            direc = (1 - ww)[:, None] * nrm[i] + ww[:, None] * line
            direc /= np.linalg.norm(direc, axis=1)[:, None]
            path = P0 + np.vstack([[0.0, 0.0], np.cumsum(np.diff(d)[:, None] * 0.5 * (direc[1:] + direc[:-1]), axis=0)])
            G[i] = path + (P1 - path[-1]) * ((d / D) ** 2)[:, None]
        return G

    @classmethod
    def from_plot3d(cls, path):
        """Load a 2D single-block PLOT3D C-grid (e.g. the NASA TMR NACA 0012 family grids, .p2dfmt[.gz]):
        i runs around the C from the lower outflow, j outward; the wake cut is where j=0 leaves the body."""
        import gzip
        opener = gzip.open if str(path).endswith(".gz") else open
        with opener(path, "rt") as fh:
            vals = fh.read().split()
        nb, ni, nj = int(vals[0]), int(vals[1]), int(vals[2])
        if nb != 1:
            raise ValueError("expected one block")
        a = np.array(vals[3:3 + 2 * ni * nj], float)
        x = a[: ni * nj].reshape(nj, ni).T
        y = a[ni * nj:].reshape(nj, ni).T
        g = cls.__new__(cls)
        g.grid = np.stack([x, y], -1)
        w = g.grid[:, 0]
        # wake-cut points coincide with their mirror (i <-> ni-1-i); the body starts where they stop
        same = np.all(np.isclose(w, w[::-1], rtol=0, atol=1e-12), axis=1)
        k = 0
        while same[k] and k < ni // 2:
            k += 1
        g.i_te_lo, g.i_te_up = k - 1, ni - k
        g.n_wake, g.n_surf = g.i_te_lo, g.i_te_up - g.i_te_lo
        d = np.hypot(*(g.grid[:, 1] - g.grid[:, 0]).T)
        g.first_cell = float(d[g.i_te_lo:g.i_te_up + 1].min())
        g.farfield = float(np.linalg.norm(g.grid[:, -1] - [0.5, 0], axis=1).min())
        g.source = str(path)
        return g

    # ---------------------------------------------------------------------------------------- quality
    def quality(self):
        G = self.grid
        a = G[1:, :-1] - G[:-1, :-1]
        b = G[:-1, 1:] - G[:-1, :-1]
        c2 = G[1:, 1:] - G[:-1, :-1]
        area = 0.5 * ((a[..., 0] * c2[..., 1] - a[..., 1] * c2[..., 0]) + (c2[..., 0] * b[..., 1] - c2[..., 1] * b[..., 0]))
        cosang = np.abs(np.sum(a * b, -1)) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))
        return {"cells": int(area.size), "min_area": float(area.min()), "negative": int((area <= 0).sum()),
                "max_nonortho_deg": float(np.degrees(np.arcsin(np.clip(cosang, 0, 1))).max()),
                "first_cell": self.first_cell, "farfield": float(np.linalg.norm(G[:, -1] - [0.5, 0], axis=1).min())}

    def face_nonortho(self):
        """OpenFOAM's definition: angle between each internal face normal and the owner->neighbour centre
        vector (degrees). Returns (max, location of the worst face, array per face family)."""
        G = self.grid
        cc = 0.25 * (G[:-1, :-1] + G[1:, :-1] + G[:-1, 1:] + G[1:, 1:])
        def ang(e, dvec):
            n = np.stack([e[..., 1], -e[..., 0]], -1)
            c = np.abs(np.sum(n * dvec, -1)) / (np.linalg.norm(n, axis=-1) * np.linalg.norm(dvec, axis=-1))
            return np.degrees(np.arccos(np.clip(c, 0, 1)))
        ei = G[1:-1, 1:] - G[1:-1, :-1]                      # i-faces between cells (i-1, j) and (i, j)
        ai = ang(ei, cc[1:] - cc[:-1])
        ej = G[1:, 1:-1] - G[:-1, 1:-1]                      # j-faces between (i, j-1) and (i, j)
        aj = ang(ej, cc[:, 1:] - cc[:, :-1])
        nci = G.shape[0] - 1
        iw = np.arange(self.i_te_lo)
        ew = G[iw + 1, 0] - G[iw, 0]
        aw = ang(ew, cc[nci - 1 - iw, 0] - cc[iw, 0])
        worst = max((ai.max(), "i", np.unravel_index(ai.argmax(), ai.shape)), (aj.max(), "j", np.unravel_index(aj.argmax(), aj.shape)),
                    (aw.max() if len(aw) else 0, "wake", (int(aw.argmax()) if len(aw) else 0,)), key=lambda r: r[0])
        return float(worst[0]), worst[1:], {"i": ai, "j": aj, "wake": aw}

    # ---------------------------------------------------------------------------------------- polyMesh
    def write_openfoam(self, case_dir, span=0.1):
        G = self.grid
        ni, nj = G.shape[0], G.shape[1]
        nci, ncj = ni - 1, nj - 1
        pid = lambda i, j, k: k * ni * nj + j * ni + i   # noqa: E731
        pts = np.zeros((2 * ni * nj, 3))
        for k in (0, 1):
            pts[k * ni * nj:(k + 1) * ni * nj, :2] = G.transpose(1, 0, 2).reshape(-1, 2)
            pts[k * ni * nj:(k + 1) * ni * nj, 2] = k * span
        cid = lambda i, j: j * nci + i                   # noqa: E731
        centre = np.zeros((nci * ncj, 3))
        cc = 0.25 * (G[:-1, :-1] + G[1:, :-1] + G[:-1, 1:] + G[1:, 1:])
        centre[:, :2] = cc.transpose(1, 0, 2).reshape(-1, 2)
        centre[:, 2] = span / 2
        internal, bnd = [], {"airfoil": [], "farfield": [], "frontAndBack": []}
        # faces of constant i (between cells i-1 and i)
        for j in range(ncj):
            for i in range(ni):
                f = [pid(i, j, 0), pid(i, j + 1, 0), pid(i, j + 1, 1), pid(i, j, 1)]
                if 0 < i < ni - 1:
                    internal.append((f, cid(i - 1, j), cid(i, j)))
                else:
                    bnd["farfield"].append((f, cid(0 if i == 0 else nci - 1, j)))
        # faces of constant j (between cells j-1 and j)
        for j in range(nj):
            for i in range(nci):
                f = [pid(i, j, 0), pid(i, j, 1), pid(i + 1, j, 1), pid(i + 1, j, 0)]
                if 0 < j < nj - 1:
                    internal.append((f, cid(i, j - 1), cid(i, j)))
                elif j == nj - 1:
                    bnd["farfield"].append((f, cid(i, ncj - 1)))
                elif self.i_te_lo <= i < self.i_te_up:
                    bnd["airfoil"].append((f, cid(i, 0)))
                elif i < self.i_te_lo:                                  # wake cut: lower cell i <-> upper cell mirror
                    m = nci - 1 - i
                    internal.append((f, cid(i, 0), cid(m, 0)))
        for j in range(ncj):
            for i in range(nci):
                q = [pid(i, j, 0), pid(i + 1, j, 0), pid(i + 1, j + 1, 0), pid(i, j + 1, 0)]
                bnd["frontAndBack"].append((q, cid(i, j)))
                bnd["frontAndBack"].append(([p + ni * nj for p in q], cid(i, j)))

        def orient(f, owner, nb=None):
            p = pts[f]
            nvec = np.cross(p[2] - p[0], p[3] - p[1])
            target = (centre[nb] if nb is not None else p.mean(0)) - centre[owner]
            return f if np.dot(nvec, target) > 0 else f[::-1]

        # merge the duplicated wake-cut points (upper copy -> lower copy) so every cell is topologically
        # closed: otherwise the upper wake cells' side faces use one copy and the shared cut face the other
        remap = np.arange(len(pts))
        for k in (0, 1):
            for i in range(self.i_te_lo + 1):
                remap[pid(ni - 1 - i, 0, k)] = pid(i, 0, k)
        used = np.zeros(len(pts), bool)
        used[remap] = True
        new_id = np.cumsum(used) - 1
        fix = lambda f: [int(new_id[remap[p]]) for p in f]   # noqa: E731
        internal = [(fix(f), o, n) for f, o, n in internal]
        bnd = {k: [(fix(f), o) for f, o in v] for k, v in bnd.items()}
        pts = pts[used]

        internal = [(orient(f, min(o, n), max(o, n)), min(o, n), max(o, n)) for f, o, n in internal]
        internal.sort(key=lambda r: (r[1], r[2]))
        faces = [r[0] for r in internal]
        owner = [r[1] for r in internal]
        neigh = [r[2] for r in internal]
        patches = []
        for name in ("airfoil", "farfield", "frontAndBack"):
            start = len(faces)
            for f, o in bnd[name]:
                faces.append(orient(f, o))
                owner.append(o)
            patches.append((name, start, len(faces) - start))
        d = Path(case_dir) / "constant" / "polyMesh"
        d.mkdir(parents=True, exist_ok=True)

        def header(cls, obj, note=""):
            return ("FoamFile\n{\n    version 2.0;\n    format ascii;\n    class %s;\n    note \"%s\";\n"
                    "    location \"constant/polyMesh\";\n    object %s;\n}\n\n" % (cls, note, obj))

        n_cells = nci * ncj
        with open(d / "points", "w") as fh:
            fh.write(header("vectorField", "points"))
            fh.write(f"{len(pts)}\n(\n" + "\n".join(f"({x:.17g} {y:.17g} {z:.17g})" for x, y, z in pts) + "\n)\n")
        with open(d / "faces", "w") as fh:
            fh.write(header("faceList", "faces"))
            fh.write(f"{len(faces)}\n(\n" + "\n".join("4(%d %d %d %d)" % tuple(f) for f in faces) + "\n)\n")
        note = f"nPoints:{len(pts)} nCells:{n_cells} nFaces:{len(faces)} nInternalFaces:{len(internal)}"
        with open(d / "owner", "w") as fh:
            fh.write(header("labelList", "owner", note))
            fh.write(f"{len(owner)}\n(\n" + "\n".join(map(str, owner)) + "\n)\n")
        with open(d / "neighbour", "w") as fh:
            fh.write(header("labelList", "neighbour", note))
            fh.write(f"{len(neigh)}\n(\n" + "\n".join(map(str, neigh)) + "\n)\n")
        types = {"airfoil": "wall", "farfield": "patch", "frontAndBack": "empty"}
        with open(d / "boundary", "w") as fh:
            fh.write(header("polyBoundaryMesh", "boundary"))
            fh.write(f"{len(patches)}\n(\n")
            for name, start, n in patches:
                fh.write(f"    {name}\n    {{\n        type {types[name]};\n        nFaces {n};\n        startFace {start};\n    }}\n")
            fh.write(")\n")
        return {"cells": n_cells, "faces": len(faces), "points": len(pts)}
