import tomllib

import pytest

from boeing.check import fly
from boeing.ofp import mutate, ofp, verify


def test_c_program_passes_verification():
    r = verify.verify()
    assert r["passed"], (r["problems"], [c for c in r["checks"] if not c[2]], [t for t in r["tests"] + r["flights"] if not t[2]])
    assert "**Result: PASS**" in verify.report(r)


def test_traceability_gaps_are_found():
    reqs = tomllib.loads('[SYS-1]\ntext="a"\n[SYS-2]\ntext="unused"\n[HLR-1]\nparent="SYS-1"\nmethod=["test"]\ntext="b"\n'
                         '[HLR-2]\nparent="SYS-9"\nmethod=["test"]\ntext="c"\n[HLR-3]\nparent="SYS-1"\nmethod=["test"]\nstatus="open"\ntext="d"')
    src = "/* [HLR-1] [HLR-3] [HLR-7] */\nstatic float a(float x) {\n}\n\nvoid b(int x) {\n}\n"
    problems, rows = verify.trace(reqs, src, [("HLR-1", "x", False), ("HLR-8", "x", True)], [], [])
    text = "\n".join(problems)
    for want in ("code mention HLR-7", "tests mention HLR-8", "function b traces", "HLR-2 has no system", "HLR-2 has no code", "HLR-2 has no test",
                 "HLR-3 is marked open", "SYS-2 has no software"):
        assert want in text
    assert "function a" not in text and [r[2] for r in rows] == ["FAIL", "FAIL", "OPEN"]


def test_a_planted_bug_is_caught_on_the_ground_and_in_the_air(tmp_path, monkeypatch):
    with open(verify.FC) as f:
        src = f.read()
    bad = src.replace("out->aileron = clampf((0.08f", "out->aileron = -clampf((0.08f")
    assert bad != src and mutate.caught((0, "", "", bad, "logic")) and mutate.crashes((0, "", "", bad, "logic"))
    assert mutate.caught((0, "", "", src, "logic")) is False


def test_c_errors_reach_the_user(tmp_path, monkeypatch):
    (tmp_path / "fc.h").write_text("")
    (tmp_path / "fc.c").write_text("int x = ;")
    monkeypatch.setattr(ofp, "SRC", str(tmp_path))
    with pytest.raises(RuntimeError, match="does not compile"):
        ofp.library()


def test_only_runs_at_its_design_rate():
    with pytest.raises(ValueError):
        ofp.FlightSoftware().step({}, {}, 0.01)


def test_same_flight_twice_gives_the_same_result():
    path = ofp.__file__
    assert fly("turn", path) == fly("turn", path)
