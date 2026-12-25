"""AeroStudio M1 unit tests (fast; the OpenFOAM validation runs via `python -m aerostudio validate m1`)."""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from aerostudio.aero.panel2d import PanelSolver  # noqa: E402
from aerostudio.atmosphere import condition, isa  # noqa: E402
from aerostudio.catalog import Catalog, case_hash  # noqa: E402
from aerostudio.geometry.airfoils import KarmanTrefftz, naca4  # noqa: E402
from aerostudio.mesh.cgrid2d import CGrid  # noqa: E402
from aerostudio.validation.m1 import check_isa, tmr_upper  # noqa: E402


def test_isa_table():
    assert check_isa().passed
    assert isa(11000).T == pytest.approx(216.65)
    c = condition(h=0, V=16.0, length=0.23)          # Kestrel cruise
    assert c["Re"] == pytest.approx(2.52e5, rel=0.02)


def test_tmr_naca0012_geometry():
    xy = naca4("0012", 400, tmr=True)
    assert np.allclose(xy[0], [1, 0]) and np.allclose(xy[-1], [1, 0])
    assert 2 * xy[:, 1].max() == pytest.approx(0.11894, abs=2e-4)


def test_panel_matches_karman_trefftz():
    kt = KarmanTrefftz()
    xy, _ = kt.surface(400)
    r = PanelSolver(xy).solve(5.0)
    assert r.cl_kj == pytest.approx(kt.cl(5.0), rel=1e-3)
    assert r.cl == pytest.approx(kt.cl(5.0), rel=5e-3)


def test_thin_airfoil_limit():
    # a 1 % thick symmetric section approaches the thin-airfoil lift slope 2*pi per radian
    xy = naca4("0001", 400)
    r = PanelSolver(xy).solve(4.0)
    assert r.cl_kj / math.radians(4.0) == pytest.approx(2 * math.pi, rel=0.015)


def test_cgrid_is_valid():
    g = CGrid(tmr_upper, n_surface=128, n_wake=48, n_normal=80)
    q = g.quality()
    # corner non-orthogonality; the smoothed farfield mapping trades ~30 deg here for no cell-size jumps
    # far out (OpenFOAM's limit is 70)
    assert q["negative"] == 0 and q["max_nonortho_deg"] < 40
    assert q["farfield"] == pytest.approx(500, rel=0.01)
    G = g.grid
    assert np.linalg.norm(G[g.i_te_lo + 10, 1] - G[g.i_te_lo + 10, 0]) == pytest.approx(4e-6, rel=0.01)


def test_polymesh_writer(tmp_path):
    g = CGrid(tmr_upper, n_surface=32, n_wake=12, n_normal=16)
    info = g.write_openfoam(tmp_path)
    assert info["cells"] == (32 + 2 * 12) * 16
    owner = (tmp_path / "constant/polyMesh/owner").read_text()
    assert "nCells:%d" % info["cells"] in owner
    # wake-cut points are merged (one copy per side of the cut), so every cell is topologically closed
    ni, nj = g.grid.shape[:2]
    assert ("nPoints:%d" % (2 * (ni * nj - (g.i_te_lo + 1)))) in owner


def test_plot3d_roundtrip(tmp_path):
    g = CGrid(tmr_upper, n_surface=32, n_wake=12, n_normal=16)
    ni, nj = g.grid.shape[:2]
    f = tmp_path / "g.p2dfmt"
    vals = np.concatenate([g.grid[..., 0].T.ravel(), g.grid[..., 1].T.ravel()])
    f.write_text(f"1\n{ni} {nj}\n" + "\n".join(f"{v:.17g}" for v in vals) + "\n")
    h = CGrid.from_plot3d(f)
    assert (h.i_te_lo, h.i_te_up) == (g.i_te_lo, g.i_te_up)
    assert np.array_equal(h.grid, g.grid)


def test_catalog_hash_and_lookup(tmp_path):
    cat = Catalog(tmp_path)
    assert case_hash("s", {"a": 1, "b": 2}) == case_hash("s", {"b": 2, "a": 1})
    case = cat.case("panel2d", {"n": 10})
    assert cat.result(case) is None
    with cat.run(case) as run:
        run.finish({"cl": 1.0})
    assert cat.result(case) == {"cl": 1.0}
    assert (case["dir"] / "provenance.json").exists()
