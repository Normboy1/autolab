"""Turn whatever names a drone into a vehicle dict, and put it in a scenario.

    load_vehicle("x500")                       # data/vehicles/x500.json
    load_vehicle("data/vehicles/mine.json")    # a vehicle file
    load_vehicle("my_hex.yaml")                # a spec sheet: built on the fly
    load_vehicle("my_hex.urdf")                # a URDF with inertials (+ Gazebo motor plugins)
    load_vehicle({...})                        # a vehicle dict or a spec-sheet dict
    scenario_with_vehicle("scenarios/racing_aigp_vq.json", "my_hex.yaml")   # -> scenario dict
"""
import copy
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
DATA = os.environ.get("AEROSIM_DATA", os.path.join(ROOT, "data"))
SPEC_KEYS = {"frame", "wheelbase_mm", "wheelbase_m", "arm_length_mm", "mass_g", "urdf", "thrust_test"}


def _is_spec(d):
    return bool(SPEC_KEYS & set(d)) or ("motor" in d and "kv" in d.get("motor", {}))


def _absolutise(v, base):
    v = copy.deepcopy(v)
    pr = v.get("prop", {})
    if pr.get("table") and not os.path.isabs(pr["table"]):
        for cand in (os.path.join(base, pr["table"]), os.path.join(DATA, pr["table"])):
            if os.path.exists(cand):
                pr["table"] = os.path.abspath(cand)
                break
    return v


def resolve_vehicle(spec):
    """-> (vehicle dict, where it came from)."""
    from .builder import build
    if isinstance(spec, dict):
        return (build(spec) if _is_spec(spec) else copy.deepcopy(spec)), "dict"
    s = str(spec)
    cands = [s, os.path.join(DATA, s), os.path.join(DATA, "vehicles", s), os.path.join(DATA, "vehicles", s + ".json"),
             os.path.join(DATA, "vehicles", "examples", s + ".json"), os.path.join(DATA, "vehicles", "examples", s + ".yaml")]
    path = next((c for c in cands if os.path.isfile(c)), None)
    if path is None:
        raise FileNotFoundError(f"vehicle '{spec}': not a file, not in {os.path.join(DATA, 'vehicles')}")
    path = os.path.abspath(path)
    if path.endswith(".urdf"):
        return build({"name": os.path.splitext(os.path.basename(path))[0], "urdf": path}), path
    if path.endswith((".yaml", ".yml")):
        return build(path), path
    with open(path) as f:
        d = json.load(f)
    if _is_spec(d):
        return build(path), path
    return _absolutise(d, os.path.dirname(path)), path


def load_vehicle(spec):
    return resolve_vehicle(spec)[0]


def scenario_with_vehicle(scenario, vehicle, index=0, keep_camera=False):
    """A scenario (path relative to data/ or dict) with vehicle `index` replaced by yours, inline.
    The scenario's per-vehicle camera override is dropped unless keep_camera (yours has its own)."""
    if isinstance(scenario, dict):
        sc = copy.deepcopy(scenario)
    else:
        p = scenario if os.path.isfile(scenario) else os.path.join(DATA, scenario)
        with open(p) as f:
            sc = json.load(f)
    v = load_vehicle(vehicle)
    jv = sc["vehicles"][index]
    jv.pop("config", None)
    jv["vehicle"] = v
    if not keep_camera and v.get("sensors", {}).get("camera"):
        jv.pop("camera", None)
    for k in ("environment", "track"):                     # paths inside stay relative to data/
        if isinstance(sc.get(k), str) and not os.path.isabs(sc[k]) and not os.path.exists(sc[k]):
            sc[k] = os.path.join(DATA, sc[k]) if os.path.exists(os.path.join(DATA, sc[k])) else sc[k]
    return sc
