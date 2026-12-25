"""Shared kit for aircraft designed in build123d: solids -> mass, balance, aerodynamics, files.

Used by heron_uav.py (fixed wing) and multirotors.py. Runs in .venv-design (docs/drone_design.md).

CAD frame: X aft, Y right, Z up, millimetres (so STEP files open at true size). Everything that
leaves this module is SI. Body frame (engine): FRD about the CG, x = -(X - Xcg), y = Y - Ycg, z = -(Z - Zcg).

The aerodynamic method is the one in kestrel_uav.py (AeroBuildup + vortex lattice), written for any
AeroSandbox airplane instead of one layout.
"""
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import build123d as bd
import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[2]
VEHICLES = ROOT / "data" / "vehicles"
RHO, G = 1.225, 9.81
MM = 1000.0
T_FRD = np.diag([-1.0, 1.0, -1.0])


# ------------------------------------------------------------------------------------ parts
@dataclass
class Part:
    solid: object                      # build123d shape, mm
    mass: float                        # kg
    color: tuple = (0.25, 0.25, 0.27)
    note: str = ""
    inside: str = ""                   # name of the shell part that must contain it
    hidden: bool = False               # left out of the render mesh
    make: tuple = None                 # how it is made or bought, see bom.py
    tess: float = 0.4                  # mesh tolerance, mm and rad
    tess_angle: float = 0.25
    _p: dict = field(default=None, repr=False)

    def props(self):
        """Centroid (m), inertia per unit mass about the centroid (m^2), volume, area, mesh (m)."""
        if self._p is None:
            v, f = self.solid.tessellate(self.tess, self.tess_angle)
            m = trimesh.Trimesh(np.array([[p.X, p.Y, p.Z] for p in v]) / MM, np.array(f), process=True)
            if m.volume < 0:
                m.invert()
            self._p = dict(com=np.array(m.center_mass), I=np.array(m.moment_inertia) / m.volume, volume=float(m.volume),
                           area=float(m.area), mesh=m)
        return self._p


def shape_stats(solid):
    """(volume m^3, area m^2): exact, from the CAD kernel."""
    return solid.volume / MM ** 3, solid.area / MM ** 2


def mass_properties(parts):
    """Total mass, CG (CAD frame, m), inertia about the CG in FRD, per-part table."""
    M = sum(p.mass for p in parts.values())
    cg = sum(p.mass * p.props()["com"] for p in parts.values()) / M
    I, rows = np.zeros((3, 3)), []
    for n, p in parts.items():
        q = p.props()
        r = q["com"] - cg
        I += p.mass * (q["I"] + np.dot(r, r) * np.eye(3) - np.outer(r, r))
        rows.append({"part": n, "mass_kg": round(p.mass, 4), "com_cad_m": np.round(q["com"], 4).tolist(), "note": p.note})
    return M, cg, T_FRD @ I @ T_FRD, rows


def fit_problems(parts, tol=0.01):
    """Parts that stick out of the shell they belong in, and equipment that overlaps other equipment."""
    out = []
    for n, p in parts.items():
        if p.inside:
            common = p.solid & parts[p.inside].solid
            frac = (common.volume if common is not None else 0.0) / p.solid.volume
            if frac < 1 - tol:
                out.append(f"{n}: {100 * (1 - frac):.0f} % outside {p.inside}")
    eq = [(n, p) for n, p in parts.items() if p.inside]
    for i, (a, pa) in enumerate(eq):
        for b, pb in eq[i + 1:]:
            common = pa.solid & pb.solid
            v = common.volume if common is not None else 0.0
            if v > tol * min(pa.solid.volume, pb.solid.volume):
                out.append(f"{a} overlaps {b} by {v / 1000:.1f} cm3")
    return out


# ------------------------------------------------------------------------------------ geometry
def box(c, size):
    return bd.Pos(*c) * bd.Box(*size)


def cyl(p0, axis, r, h):
    """Cylinder from p0 along axis (mm)."""
    return bd.Plane(origin=p0, z_dir=axis) * bd.Cylinder(r, h, align=(bd.Align.CENTER, bd.Align.CENTER, bd.Align.MIN))


def tube(p0, axis, ro, ri, h):
    return cyl(p0, axis, ro, h) - cyl(p0, axis, ri, h)


def one(shape):
    """A boolean result as a single shape (ShapeList -> Compound)."""
    return bd.Compound(children=list(shape)) if isinstance(shape, (list, tuple)) else shape


def airfoil_xy(name, n=45):
    import aerosandbox as asb
    return np.asarray(asb.Airfoil(name).repanel(n_points_per_side=n).coordinates)


def section(xy, chord, le, twist_deg=0.0, vertical=False):
    """Airfoil face at leading edge `le` (mm). Wing sections lie in XZ, fin sections in XY."""
    t = math.radians(twist_deg)
    u, v = xy[:, 0], xy[:, 1]
    a, b = chord * (u * math.cos(t) + v * math.sin(t)), chord * (v * math.cos(t) - u * math.sin(t))
    pts = [(le[0] + p, le[1] + q, le[2]) if vertical else (le[0] + p, le[1], le[2] + q) for p, q in zip(a, b)]
    if math.dist(pts[0], pts[-1]) < 1e-3:
        edges = [bd.Edge.make_spline([bd.Vector(*p) for p in pts])]
    else:
        edges = [bd.Edge.make_spline([bd.Vector(*p) for p in pts]), bd.Edge.make_line(pts[-1], pts[0])]
    return bd.Face(bd.Wire(edges))


def surface(xy, stations, vertical=False):
    """Loft through (chord, le, twist) stations, mm. Ruled: straight taper between stations."""
    return bd.loft([section(xy, c, le, tw, vertical) for c, le, tw in stations], ruled=True)


HINGE_GAP = 3.0                        # mm; cfd_export closes it


def split_surface(solid, hinge_a, hinge_b, plane="XY", gap=None, reach=600.0):
    """Cut everything aft of the line hinge_a -> hinge_b (2-D points) into a control surface.
    plane XY: points are (x, y), cut vertically; plane XZ: points are (x, z), cut sideways.
    Returns (fixed part, control surface)."""
    gap = HINGE_GAP if gap is None else gap

    def prism(dx):
        pts = [(hinge_a[0] + dx, hinge_a[1]), (hinge_b[0] + dx, hinge_b[1]),
               (hinge_b[0] + reach, hinge_b[1]), (hinge_a[0] + reach, hinge_a[1])]
        p3 = [(x, y, 0) if plane == "XY" else (x, 0, y) for x, y in pts]
        f = bd.Face(bd.Wire.make_polygon([bd.Vector(*p) for p in p3], close=True))
        n = (0, 0, 1) if plane == "XY" else (0, 1, 0)
        return bd.extrude(f, amount=2000, dir=n, both=True)
    return one(solid - prism(-gap)), one(solid & prism(0.0))


def body(secs):
    """Loft of ellipses (x, width, height, z centre), mm."""
    return bd.loft([bd.Plane(origin=(x, 0, z), x_dir=(0, 1, 0), z_dir=(1, 0, 0)) * bd.Ellipse(w / 2, h / 2)
                    for x, w, h, z in secs])


def blade_prop(center, axis, diameter, chord, thick=3.0):
    """Two-blade prop stand-in: a flat pitched ellipse per prop, right mass moment and disc size."""
    p = bd.Plane(origin=center, z_dir=axis)
    return p * (bd.Rot(10, 0, 0) * bd.extrude(bd.Ellipse(diameter / 2, chord / 2), amount=thick / 2, both=True))


# ------------------------------------------------------------------------------------ files
def export(name, parts, cg, hinges=None):
    """STEP assembly, one STL per part, body-frame PLY and the render .npz the lab's viewers read."""
    out = VEHICLES / f"{name}_cad"
    (out / "stl").mkdir(parents=True, exist_ok=True)
    kids = []
    for n, p in parts.items():
        s = bd.Compound(children=[bd.Solid(x.wrapped) for x in p.solid.solids()])
        s.label, s.color = n, bd.Color(*p.color)
        kids.append(s)
        p.props()["mesh"].copy().apply_scale(MM).export(out / "stl" / f"{n}.stl")
    bd.export_step(bd.Compound(label=name, children=kids), str(out / f"{name}.step"))
    V, F, C, P, off, whole = [], [], [], [], 0, []
    for i, (n, p) in enumerate(parts.items()):
        m = p.props()["mesh"].copy()
        m.vertices = (m.vertices - cg) @ T_FRD           # T_FRD is a rotation (det +1): winding is kept
        whole.append(m)
        if p.hidden:
            continue
        if len(m.faces) > 1500:
            m = m.simplify_quadric_decimation(face_count=1200)
        V.append(m.vertices); F.append(m.faces + off); off += len(m.vertices)
        C.append(np.tile((np.array(p.color) * 255).astype(np.uint8), (len(m.faces), 1)))
        P.append(np.full(len(m.faces), i))
    np.savez_compressed(out / f"{name}_render.npz", vertices=np.vstack(V).astype(np.float32),
                        faces=np.vstack(F).astype(np.int32), colors=np.vstack(C), part=np.concatenate(P).astype(np.int16),
                        part_names=np.array(list(parts)), hinges=json.dumps(hinges or {}))
    w = trimesh.util.concatenate(whole)
    w.export(out / f"{name}_body_frd.ply")
    return out, w


def render(name, parts, path, title=""):
    """Four views (three-quarter, top, side, front) of the CAD, drawn off screen with VTK."""
    import vtk
    from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray
    win = vtk.vtkRenderWindow()
    win.SetOffScreenRendering(1); win.SetSize(1600, 1100); win.SetMultiSamples(8)
    lo = np.min([p.props()["mesh"].bounds[0] for p in parts.values()], 0)
    hi = np.max([p.props()["mesh"].bounds[1] for p in parts.values()], 0)
    c, size = (lo + hi) / 2, hi - lo
    actors = []
    for p in parts.values():
        m = p.props()["mesh"]
        pd = vtk.vtkPolyData()
        vp = vtk.vtkPoints(); vp.SetData(numpy_to_vtk(m.vertices.astype(np.float32), deep=True)); pd.SetPoints(vp)
        cells = np.c_[np.full(len(m.faces), 3), m.faces].astype(np.int64).ravel()
        ca = vtk.vtkCellArray(); ca.SetCells(len(m.faces), numpy_to_vtkIdTypeArray(cells, deep=True)); pd.SetPolys(ca)
        nf = vtk.vtkPolyDataNormals(); nf.SetInputData(pd); nf.SetFeatureAngle(35)
        mp = vtk.vtkPolyDataMapper(); mp.SetInputConnection(nf.GetOutputPort()); mp.ScalarVisibilityOff()
        a = vtk.vtkActor(); a.SetMapper(mp); a.GetProperty().SetColor(*p.color)
        a.GetProperty().SetSpecular(0.2); a.GetProperty().SetAmbient(0.25)
        actors.append(a)
    views = [("three-quarter", (-1.0, -0.9, 0.65), (0, 0, 1), (0, .42, 1, 1)), ("top", (0, 0, 1), (-1, 0, 0), (0, 0, .36, .42)),
             ("side", (0, -1, 0), (0, 0, 1), (.36, 0, .68, .42)), ("front", (-1, 0, 0), (0, 0, 1), (.68, 0, 1, .42))]
    for label, d, up, vp in views:
        r = vtk.vtkRenderer(); r.SetViewport(*vp); r.SetBackground(0.93, 0.945, 0.96)
        for a in actors:
            r.AddActor(a)
        d = np.array(d, float) / np.linalg.norm(d)
        cam = r.GetActiveCamera(); cam.SetFocalPoint(*c); cam.SetPosition(*(c + d * 5 * size.max())); cam.SetViewUp(*up)
        cam.ParallelProjectionOn()
        win.AddRenderer(r)
        r.ResetCamera(); cam.Zoom(1.45 if label == "three-quarter" else 1.25); r.ResetCameraClippingRange()
        t = vtk.vtkTextActor(); t.SetInput(f"{title or name}" if label == "three-quarter" else label)
        t.GetTextProperty().SetColor(.15, .17, .2); t.GetTextProperty().SetFontSize(26 if label == "three-quarter" else 18)
        t.SetPosition(16, 12); r.AddViewProp(t)
    win.Render()
    f = vtk.vtkWindowToImageFilter(); f.SetInput(win); f.ReadFrontBufferOff(); f.Update()
    w = vtk.vtkPNGWriter(); w.SetFileName(str(path)); w.SetInputConnection(f.GetOutputPort()); w.Write()


# ------------------------------------------------------------------------------------ aerodynamics
def _f(x):
    return float(np.ravel(x)[0])


def _buildup(plane, alpha, V, deriv=False):
    import aerosandbox as asb
    r = asb.AeroBuildup(plane, op_point=asb.OperatingPoint(velocity=V, alpha=alpha))
    return r.run_with_stability_derivatives(alpha=True, beta=True, p=False, q=False, r=False) if deriv else r.run()


def _vlm(plane, alpha, V, deriv=False):
    import aerosandbox as asb
    r = asb.VortexLatticeMethod(plane, op_point=asb.OperatingPoint(velocity=V, alpha=alpha),
                                spanwise_resolution=8, chordwise_resolution=6)
    return r.run_with_stability_derivatives() if deriv else r.run()


def _body_delta(make, cg, alpha, V):
    full, bare = make(cg), make(cg)
    bare.fuselages = []
    a, b = _buildup(full, alpha, V, True), _buildup(bare, alpha, V, True)
    return {k: _f(a[k]) - _f(b[k]) for k in ("CLa", "Cma", "CYb", "Clb", "Cnb", "Cm")}


def neutral_point(make, cg, V, alpha=2.0):
    """(x of the stick-fixed neutral point, m; mean chord). make(cg, da, de, dr) -> asb.Airplane."""
    ap = make(cg)
    v, d = _vlm(ap, alpha, V, True), _body_delta(make, cg, alpha, V)
    return float(cg[0] - ap.c_ref * (_f(v["Cma"]) + d["Cma"]) / (_f(v["CLa"]) + d["CLa"])), ap.c_ref


def aero(make, cg, V, extra_cda=0.0):
    """Engine coefficients about the CG. extra_cda: drag area (m^2) of what the buildup cannot see."""
    ap = make(cg)
    S, b = ap.s_ref, ap.b_ref
    AR = b ** 2 / S
    al = np.linspace(-4, 8, 13)
    rs = [_buildup(ap, a, V) for a in al]
    CL, CD = np.array([_f(r["CL"]) for r in rs]), np.array([_f(r["CD"]) for r in rs]) + extra_cda / S
    (CDp, k), *_ = np.linalg.lstsq(np.c_[np.ones_like(CL), CL ** 2], CD, rcond=None)
    hi = np.arange(6, 20, 1.0)
    CLh = np.array([_f(_buildup(ap, a, V)["CL"]) for a in hi])
    a_c = float(np.interp(0.5, CL, al))
    v, d = _vlm(ap, a_c, V, True), _body_delta(make, cg, a_c, V)
    der = {k_: _f(v[k_]) for k_ in ("CLa", "Cma", "CYb", "Clb", "Cnb", "CYp", "Clp", "Cnp", "CYr", "Clr", "Cnr", "CLq", "Cmq")}
    for k_ in ("CLa", "Cma", "CYb", "Clb", "Cnb"):
        der[k_] += d[k_]
    lin = (al >= -2) & (al <= 4)
    CL0 = float(np.mean(CL[lin] - der["CLa"] * np.radians(al[lin])))
    Cm0 = _f(_vlm(ap, 0.0, V)["Cm"]) + _body_delta(make, cg, 0.0, V)["Cm"]

    def ctrl(key):
        p, m = _buildup(make(cg, **{key: 5.0}), a_c, V), _buildup(make(cg, **{key: -5.0}), a_c, V)
        return {c: (_f(p[c]) - _f(m[c])) / math.radians(10) for c in ("CL", "CY", "Cl", "Cm", "Cn")}
    dA, dE, dR = ctrl("da"), ctrl("de"), ctrl("dr")
    # engine signs: +aileron rolls right, +elevator pitches down, +rudder yaws left
    sa, se, sr = (1 if dA["Cl"] > 0 else -1), (1 if dE["Cm"] < 0 else -1), (1 if dR["Cn"] < 0 else -1)
    co = {"CL0": CL0, "CLa": der["CLa"], "CLq": der["CLq"], "CLde": se * dE["CL"],
          "CD0": CDp, "CDa": 0.0, "CDq": 0.0, "CDde": 0.0, "CDp": CDp,
          "Cm0": Cm0, "Cma": der["Cma"], "Cmq": der["Cmq"], "Cmde": se * dE["Cm"],
          "CY0": 0.0, "CYb": der["CYb"], "CYp": der["CYp"], "CYr": der["CYr"], "CYda": sa * dA["CY"], "CYdr": sr * dR["CY"],
          "Cl0": 0.0, "Clb": der["Clb"], "Clp": der["Clp"], "Clr": der["Clr"], "Clda": sa * dA["Cl"], "Cldr": sr * dR["Cl"],
          "Cn0": 0.0, "Cnb": der["Cnb"], "Cnp": der["Cnp"], "Cnr": der["Cnr"], "Cnda": sa * dA["Cn"], "Cndr": sr * dR["Cn"],
          "stall_M": 50.0, "stall_alpha0": math.radians(float(hi[int(np.argmax(CLh))]))}
    info = {"S": S, "b": b, "c": ap.c_ref, "AR": AR, "e": 1 / (math.pi * AR * k), "CL_max": float(CLh.max()),
            "alpha_stall_deg": float(hi[int(np.argmax(CLh))]), "LD_max": float(np.max(CL / CD)),
            "alpha_deg": al.tolist(), "CL": CL.tolist(), "CD": CD.tolist()}
    return {k_: round(float(x), 5) for k_, x in co.items()}, info


def static_stability(co):
    """Reasons the airframe is not statically stable or damped (empty = fine)."""
    need = {"Cma": -1, "Cmq": -1, "Clb": -1, "Clp": -1, "Cnb": 1, "Cnr": -1}
    return [f"{k} = {co[k]:+.3f} has the wrong sign" for k, s in need.items() if co[k] * s <= 0]


def propulsion(diameter_in, pitch_in, rpm, static_thrust, tau=0.08):
    """The engine's momentum model T = 0.5 rho S C ((k u)^2 - V^2), from static thrust and pitch speed."""
    S = math.pi * (diameter_in * 0.0254) ** 2 / 4
    k = pitch_in * 0.0254 * rpm / 60
    return {"S_prop": round(S, 5), "C_prop": round(2 * static_thrust / (RHO * S * k ** 2), 5), "k_motor": round(k, 5),
            "motor": {"max_speed": rpm * 2 * math.pi / 60, "tau_up": tau}}


def trim(mass, co, info, prop, V):
    q = 0.5 * RHO * V ** 2
    CL = mass * G / (q * info["S"])
    a, de = np.linalg.solve([[co["CLa"], co["CLde"]], [co["Cma"], co["Cmde"]]], [CL - co["CL0"], -co["Cm0"]])
    D = q * info["S"] * (co["CDp"] + CL ** 2 / (math.pi * info["e"] * info["AR"]))
    u = math.sqrt(V ** 2 + 2 * D / (RHO * prop["S_prop"] * prop["C_prop"])) / prop["k_motor"]
    return {"V": V, "CL": CL, "alpha_deg": math.degrees(a), "elevator_deg": math.degrees(de), "drag_N": D,
            "LD": mass * G / D, "throttle": u / 0.92}
