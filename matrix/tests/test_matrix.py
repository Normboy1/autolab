"""Matrix: the Ridgeview world, fleet autopilot and the command API."""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from matrix.fleet import DT, Fleet, FleetError  # noqa: E402
from matrix.server import Api, ApiError  # noqa: E402
from matrix.world import World  # noqa: E402


@pytest.fixture(scope="module")
def world():
    return World()


def run(f, seconds):
    for _ in range(int(seconds / DT)):
        f.step()


def test_world_is_flat_and_earth_like(world):
    assert world.size == 6000 and world.half == 3000
    for k in ("airfield", "town", "lake", "south_peak", "wind_farm", "radio_tower", "quarry"):
        assert k in world.places
    assert world.surface(*world.places["lake"]) == "water"
    assert world.ground(*world.places["lake"]) == pytest.approx(world.water_level)
    assert world.ground(*world.places["south_peak"]) > world.ground(*world.places["airfield"]) + 250
    assert world.inside(0, 0) and not world.inside(3100, 0)


def test_export_layout(world):
    meta, blob = world.export()
    n = meta["samples"]
    assert len(blob) == n * n * 10
    assert meta["surface_names"][5] == "water" and len(meta["objects"]) > 300
    json.dumps(meta)


def test_objects_are_solid(world):
    mast = next(o for o in world.objects if "radio" in o["group"] and o["kind"] == "box")
    c = mast["center"]
    assert world.hit_object(c[0], c[1], -c[2])
    assert not world.hit_object(0.0, 0.0, 2000.0)


def test_goto_place_then_orbit(world):
    f = Fleet(world, wind_ms=0.0)
    f.spawn("a", at="airfield", alt=120)
    f.command("a", "goto", place="town")
    run(f, 150)
    s = f.state()["drones"][0]
    tn, te = world.places["town"]
    assert s["status"] == "flying" and s["mode"] == "ORBIT"
    assert ((s["n"] - tn) ** 2 + (s["e"] - te) ** 2) ** 0.5 < 300
    assert 60 < s["agl"] < 220


def test_hand_launch_climbs_out(world):
    f = Fleet(world, wind_ms=2.0)
    f.spawn("l", at="airfield", heading=0, launch=True)
    run(f, 40)
    s = f.state()["drones"][0]
    assert s["status"] == "flying" and s["agl"] > 40


def test_terrain_following_over_the_peak(world):
    f = Fleet(world, wind_ms=0.0)
    f.spawn("p", at="quarry", alt=80, heading=0)
    f.command("p", "goto", place="south_peak")
    run(f, 300)
    s = f.state()["drones"][0]
    assert s["status"] == "flying", s
    pn, pe = world.places["south_peak"]
    assert ((s["n"] - pn) ** 2 + (s["e"] - pe) ** 2) ** 0.5 < 400 and s["agl"] > 30


def test_flying_into_the_lake_ditches(world):
    f = Fleet(world, wind_ms=0.0)
    f.spawn("c", at="lake", alt=60)
    run(f, 1.2)
    f.drones["c"].fdm.p[2] = -(world.water_level + 0.1)
    run(f, 0.1)
    s = f.state()["drones"][0]
    assert s["status"] == "crashed"
    assert "water" in f.log[-1]["text"]


def test_bad_commands_are_rejected(world):
    f = Fleet(world)
    f.spawn("a", at="town")
    with pytest.raises(FleetError):
        f.spawn("a", at="lake")
    with pytest.raises(FleetError):
        f.spawn("b", n=5000, e=0)
    with pytest.raises(FleetError):
        f.command("a", "selfdestruct")
    with pytest.raises(FleetError):
        f.command("a", "goto", place="atlantis")
    with pytest.raises(FleetError):
        f.command("a", "follow", leader="a")


def test_console(world):
    api = Api(Fleet(world))
    assert api.console("spawn x town")["name"] == "x"
    assert api.console("launch y airfield")["mode"] == "LAUNCH"
    assert api.console("goto x wind_farm")["mode"] == "GOTO"
    assert api.console("goto x 100 -200")["target"] == (100.0, -200.0)
    assert api.console("orbit x lake 300")["orbit_r"] == 300
    r = api.console("mission x lake -500,200,80 town loop")
    assert r["mode"] == "MISSION" and len(r["mission"]) == 3
    assert "airfield" in api.console("places")
    assert len(api.console("hold all")) == 2
    with pytest.raises(ApiError):
        api.console("goto x narnia")
    with pytest.raises(ApiError):
        api.console("fly x")


# ------------------------------------------------------------------ formations and combat
def _slot_error(d):
    s = d._slot(d.follow)
    return ((s[0] - d.ne[0]) ** 2 + (s[1] - d.ne[1]) ** 2) ** 0.5


@pytest.mark.parametrize("shape", ["v", "echelon", "line", "column", "diamond", "ring"])
def test_formation_holds_station(world, shape):
    f = Fleet(world)                                              # default wind and turbulence
    f.formation(shape, "blue")                                    # musters the squad
    run(f, 40)
    worst = 0.0
    for _ in range(20):
        run(f, 1)
        worst = max([worst] + [_slot_error(d) for d in f.drones.values() if d.follow])
    assert len(f.drones) == 4 and sum(d.leading for d in f.drones.values()) == 1
    assert worst < 6.0


def test_formation_orders(world):
    f = Fleet(world)
    f.spawn("a", at="town")
    with pytest.raises(FleetError):
        f.formation("v", "fleet")                                 # one drone is no formation
    f.spawn("b", at="town")
    with pytest.raises(FleetError):
        f.formation("banana", "fleet")
    f.formation("line", "fleet")
    assert f.drones["b"].follow is f.drones["a"]
    f.formation("off", "fleet")
    assert not any(d.follow or d.leading or d.shape for d in f.drones.values())


def test_combat_on_off_and_bystanders(world):
    f = Fleet(world)
    f.spawn("civil", at="town")
    api = Api(f)
    assert api.console("combat on") == {"active": True}
    st = f.state()
    assert st["combat"]["alive"] == {"blue": 4, "red": 4}
    assert sum(d["fighting"] for d in st["drones"]) == 8
    with pytest.raises(FleetError):
        f.command("viper", "goto", place="town")
    with pytest.raises(FleetError):
        f.formation("v", "blue")
    assert len(api.console("hold all")) == 1                      # only the bystander takes orders
    f.remove("hawk")
    run(f, 12)
    json.dumps(f.state())
    assert api.console("combat off") == {"active": False}
    run(f, 40)
    up = [d for d in f.drones.values() if d.team and d.status == "flying"]
    assert up and all(d.fighter is None for d in up)
    assert f.drones["civil"].status == "flying" and f.drones["civil"].health() == 1.0
    f.set_combat(True)                                            # a rematch starts with fresh, full squads
    assert f.combat.alive() == {"blue": 4, "red": 4} and all(d.health() == 1.0 for d in f.drones.values())


def test_shot_down_drone_falls_and_round_ends(world):
    f = Fleet(world)
    f.set_combat(True)
    run(f, 2)
    for c in [c for c in f.combat.crafts if c.team == "red"]:
        c.dmg.apply_hit("avionics", 9)
        f.combat._kill(c, c.dmg.cause())
    assert f.drones["raven"].status == "down"
    run(f, 0.1)
    assert f.combat.winner == "blue" and not f.combat.active
    run(f, 60)
    assert f.drones["raven"].status == "crashed"
    assert any(d.follow for d in f.drones.values() if d.team == "blue")


def test_stork_mesh_is_the_real_airframe():
    import numpy as np
    from matrix import airframe
    assert airframe.pack("/nonexistent.npz") is None
    blob = airframe.pack()
    if blob is None:
        pytest.skip("Stork CAD render not built on this machine")
    o = 4 + int(np.frombuffer(blob, "<u4", 1)[0])
    lods, verts = json.loads(blob[4:o])["lods"], []
    for parts in lods:
        assert [g["name"] for g in parts] == ["body", *airframe.SURFACES, "prop"]
        verts.append({})
        for g in parts:
            v = np.frombuffer(blob, "<f4", 3 * g["nv"], o).reshape(-1, 3)
            assert np.frombuffer(blob, "<u4", 3 * g["nf"], o + 12 * g["nv"]).max() < g["nv"]
            verts[-1][g["name"]] = v
            o += 12 * g["nv"] + 16 * g["nf"]
    assert o == len(blob)
    for v in verts:                                               # both versions have the Stork's real size
        size = np.ptp(np.vstack(list(v.values())), axis=0)
        assert size[0] == pytest.approx(1.05, abs=0.03) and size[1] == pytest.approx(1.62, abs=0.03)
    full, light = (sum(g["nf"] for g in parts) for parts in lods)
    assert light < 0.15 * full
    for g in lods[0][1:5]:                                        # a positive angle moves the trailing edge down
        r = verts[0][g["name"]].mean(0) - g["pivot"]
        assert np.cross(g["axis"], r)[2] > 0


def test_stork_mesh_is_not_served_openly(world):
    import threading
    import urllib.error
    import urllib.request
    from matrix.server import MatrixServer

    def get(port, query="", **headers):
        try:
            with urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/models/stork.bin{query}", headers=headers)) as r:
                return r.status
        except urllib.error.HTTPError as e:
            return e.code

    f = Fleet(world)
    for token in (None, "secret"):
        srv = MatrixServer(f, port=0, token=token)
        srv.stork = b"mesh"                                       # the real file is not in the repository
        threading.Thread(target=srv.httpd.serve_forever, daemon=True).start()
        if token:
            assert get(srv.port) == 401 and get(srv.port, "?token=secret", **{"Cf-Connecting-Ip": "1.2.3.4"}) == 200
        else:
            assert get(srv.port) == 200 and get(srv.port, **{"Cf-Connecting-Ip": "1.2.3.4"}) == 403
        srv.httpd.shutdown()
