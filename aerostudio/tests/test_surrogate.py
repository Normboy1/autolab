"""The trained network against the panel method. Needs no torch: it runs on numpy."""
import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np
import pytest

from aerostudio.aero.panel2d import PanelSolver
from aerostudio.geometry.airfoils import naca4
from aerostudio.surrogate import (ANGLES, MAX_CL, MAX_CP_RMS, PANELS, Surrogate, check, codes, curves, handler, lift, mix,
                                  score, split)


def test_any_angle_is_a_mix_of_two():
    r = PanelSolver(naca4("4415", PANELS)).solve(7.3)
    vt = mix(curves("4415"), 7.3)
    assert np.allclose(vt, r.vt, atol=1e-10)
    assert lift("4415", vt) == pytest.approx(r.cl, rel=5e-3)


def test_no_section_is_in_two_sets():
    a, b, c = map(set, split())
    assert not (a & b or a & c or b & c)
    assert set(codes()) <= a | b | c


def test_accuracy_on_sections_it_never_saw():
    """V-SUR-1"""
    s, names = Surrogate(), split()[2]
    guess, true = (np.stack([np.stack([mix(f(c), a) for a in ANGLES]) for c in names]) for f in (s.curves, curves))
    r = score(guess, true, names)
    assert r["cl_max"] < MAX_CL and r["cp_rms"] < MAX_CP_RMS


@pytest.mark.parametrize("code, alpha", [("2430", 4), ("9412", 4), ("2112", 4), ("0412", 4), ("2412", 15), ("2412", float("nan")),
                                         ("abcd", 0), ("241", 0)])
def test_refuses_what_it_was_not_trained_for(code, alpha):
    with pytest.raises(ValueError):
        check(code, alpha)


def test_server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler(Surrogate()))
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def get(q):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{srv.server_port}{q}", timeout=5) as r:
                return r.status, json.load(r)
        except urllib.error.HTTPError as e:
            return e.code, json.load(e)
    try:
        status, r = get("/predict?airfoil=2412&alpha=4&cp=1")
        assert status == 200 and r["cl"] == pytest.approx(0.74, abs=0.02) and len(r["cp"]) == PANELS
        assert get("/predict?airfoil=2499&alpha=4")[0] == get("/predict?airfoil=2412")[0] == 400
        assert get("/nothing")[0] == 404
    finally:
        srv.shutdown()
