"""The outside of an aircraft as one closed STL for CFD (metres, CAD frame: X aft, Y right, Z up).

    .venv-design/bin/python tools/cad/cfd_geometry.py heron|wren|atlas OUT_DIR

Hinge gaps are closed, props and hidden equipment left out, and all solids fused. Also writes ref.json
(CG, reference area, chord, speed) for tools/cfd/airframe_cfd.py.
"""
import json
import sys
from pathlib import Path

import numpy as np

import uavkit as uk
from uavkit import MM


def main():
    name, out = sys.argv[1], Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    uk.HINGE_GAP = -0.5                              # overlap: fixed part and control surface fuse
    v = json.loads((uk.VEHICLES / f"{name}.json").read_text())
    cg = json.loads((uk.VEHICLES / f"{name}_cad" / "design_report.json").read_text())["cg_cad_m"]
    if name == "heron":
        import heron_uav as h
        P, _ = h.build(battery_x=v["design"]["battery_x_m"] * MM)
        ref = {"S": v["geometry"]["S"], "c": v["geometry"]["c"], "V": h.D.cruise}
    else:
        import multirotors as m
        P = m.build(m.DESIGNS[name])
        ref = {"S": 1.0, "c": 1.0, "V": m.DESIGNS[name].max_speed}
    solids = [p.solid for n, p in P.items() if not p.hidden and not n.startswith("prop")]
    whole = solids[0].fuse(*solids[1:])
    whole = uk.one(whole)
    f = uk.Part(whole, 1.0, tess=0.02, tess_angle=0.05).props()["mesh"]
    f.export(out / "body.stl")
    ref.update(name=name, cg=cg, bounds=np.round(f.bounds, 4).tolist(), watertight=bool(f.is_watertight), triangles=len(f.faces))
    (out / "ref.json").write_text(json.dumps(ref, indent=1))
    print(ref)


if __name__ == "__main__":
    main()
