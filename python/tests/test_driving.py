"""City driving: road network, paint, car dynamics, lidar, traffic rules and the two envs."""
import math

import numpy as np
import pytest

from aerosim.driving import City, LidarVisionDrivingEnv, VisionDrivingEnv
from aerosim.driving.car import Car, CarSpec, LidarSpec
from aerosim.driving.city import DRIVABLE, PAINT, SignalPlan


def follow(env, v_set=8.0, see_hazards=True):
    """Reference driver on ground truth (pure pursuit, stops for red and for what is ahead)."""
    c = env.car
    s, _ = env._progress()
    look = max(4.5, c.speed * 0.8)
    p, _ = env.route.at(s + look)
    ang = math.atan2(p[1] - c.e, p[0] - c.n) - c.yaw
    ang = math.atan2(math.sin(ang), math.cos(ang))
    steer = math.atan2(2 * env.car_spec.wheelbase * math.sin(ang), look)
    v_t = v_set
    nxt = env._next_stop(s)
    if nxt is not None and env.city.signal_state(nxt[1], nxt[2], env.t) != "green":
        d = nxt[0] - s - env.car_spec.length / 2 - 1.0
        if d > -2.0:
            v_t = min(v_t, max(0.0, math.sqrt(max(0.0, 5.0 * d)) - 0.5))
    if see_hazards:
        for r in env._objects_table():
            if r[4] and 0 < r[0] < 30 and abs(r[1]) < 2.2:
                v_t = min(v_t, max(0.0, (r[0] - 7.0) * 0.6))
    return [steer / env.car_spec.max_steer, float(np.clip((v_t - c.speed) * 0.6, -1, 1))]


LIGHT = dict(image_size=(96, 64), camera_hz=2.0, lidar_spec=LidarSpec(beams=8, h_res=2.0))   # cheap sensors for tests


def drive(env, seed, see_hazards=True, max_steps=4000, until=None):
    env.reset(seed=seed)
    for _ in range(max_steps):
        obs, r, term, trunc, info = env.step(follow(env, see_hazards=see_hazards))
        if term or trunc or (until and until(env, info)):
            return obs, info
    return obs, info


def test_city_lane_graph_and_paint():
    import json

    import aerosim
    city = City(seed=11)
    assert len(city.lanes) > 40 and len(city.connectors) > 80
    for L in city.lanes:                                     # every lane leads somewhere
        assert L.out, L
    sim = aerosim.Simulation()
    sim.load_scenario_json(json.dumps({"name": "c", "mode": "general", "environment": city.arena(),
                                       "vehicles": [{"config": "vehicles/x500.json", "name": "p", "position": [5000, 5000, 0]}]}))
    for c in city.connectors:                                # turn paths and the car's width stay on asphalt
        for s in np.linspace(0, c.path.length, 15):
            p, yaw = c.path.at(s)
            r = np.array([-math.sin(yaw), math.cos(yaw)])
            for off in (-0.95, 0.95):
                q = p + r * off
                assert sim.paint_at(float(q[0]), float(q[1])) in DRIVABLE, (c.turn, off)
                if s == 0.0:                                 # the Python twin agrees with the scene
                    assert city.paint_kind_at(*q) == sim.paint_at(float(q[0]), float(q[1]))
    L = city.lanes[0]                                        # lanes keep to the right of the centre line
    p, yaw = L.path.at(L.path.length / 2)
    right = np.array([-math.sin(yaw), math.cos(yaw)])
    assert city.paint_kind_at(*(p - right * (1.75 - 0.15))) == PAINT["line_yellow"]    # double yellow, 0.15 m each side
    assert city.paint_kind_at(*(p + right * 5.5)) == PAINT["sidewalk"]


def test_signal_plan_never_shows_conflicting_greens():
    plan = SignalPlan()
    for t in np.arange(0, plan.cycle * 2, 0.25):
        ns, ew = plan.state("N", t), plan.state("E", t)
        assert not (ns != "red" and ew != "red")
        assert plan.state("N", t) == plan.state("S", t)


def test_car_dynamics_turn_radius_braking_and_slip():
    import aerosim
    sim = aerosim.Simulation()
    sim.load_scenario_json('{"name":"flat","mode":"general","vehicles":[{"config":"vehicles/x500.json","name":"p","position":[900,900,0]}]}')
    car = Car(sim, CarSpec())
    car.reset(0, 0, 0, speed=0.0)
    for _ in range(100):                                     # 10 s of full throttle
        car.step(0.0, 10.0, 0.1)
    assert 25 < car.speed < 35                               # about 100 km/h after 10 s (power limited)
    v0 = car.speed
    t = 0.0
    while car.speed > 0:
        car.step(0.0, -100.0, 0.01, substeps=1)
        t += 0.01
    assert v0 / t == pytest.approx(car.spec.max_brake, rel=0.12)   # brakes near 0.9 g
    car.reset(0, 0, 0, speed=2.0)                            # walking pace: kinematic turning circle
    for _ in range(200):
        car.step(car.spec.max_steer, 0.2, 0.05)
    R = car.speed / max(abs(car.r), 1e-6)
    assert R == pytest.approx(car.spec.wheelbase / math.tan(car.spec.max_steer), rel=0.2)
    car.reset(0, 0, 0, speed=20.0)                           # fast on a wet road: full lock saturates the tyres
    car.wet = 1.0
    ays = []
    for _ in range(20):
        car.step(car.spec.max_steer, 0.0, 0.05)
        ays.append(abs(car.ay))
    assert max(ays) < car.spec.mu * 0.6 * 9.81 * 1.15        # lateral grip is limited by friction
    R = car.speed / max(abs(car.r), 1e-6)
    assert R > 3 * car.spec.wheelbase / math.tan(car.spec.max_steer)   # so it ploughs wide (understeer)


def test_lidar_scan_geometry_and_intensity():
    env = LidarVisionDrivingEnv(n_cars=0, n_pedestrians=0, randomize=False, image_size=(96, 64), seed=0)
    obs, _ = env.reset(seed=0)
    L = env.lidar_spec
    assert obs["lidar_range"].shape == (L.beams, L.columns)
    n = int(obs["lidar_count"][0])
    pts = obs["lidar_points"][:n]
    assert n > 0.6 * L.beams * L.columns
    ground = pts[np.abs(pts[:, 2] - 1.95) < 0.1]             # the road is 1.95 m below the roof sensor
    assert len(ground) > 2000
    # lane paint reflects more than asphalt
    ids = env.scan["ids"]
    paint_line = env.scan["points"][ids == -10 - PAINT["line_yellow"], 3]
    asphalt = env.scan["points"][ids == -10 - PAINT["road"], 3]
    assert paint_line.size and asphalt.size and paint_line.mean() > asphalt.mean() + 0.2
    assert not np.isin(ids, list(env.car.ego_ids)).any()     # the car's own body is filtered out


def test_lidar_sweep_skews_a_wall_while_moving():
    import aerosim
    sim = aerosim.Simulation()
    sim.load_scenario_json('{"name":"wall","mode":"general","environment":{"objects":[{"name":"wall","position":[20,0,-5],"size":[0.5,80,10]}]},'
                           '"vehicles":[{"config":"vehicles/x500.json","name":"p","position":[900,900,0]}]}')
    car = Car(sim, CarSpec(), rng=np.random.default_rng(0))
    car.reset(0, 0, 0, speed=20.0)
    spec = LidarSpec(beams=4, v_fov=(-2, 2), noise=0.0, dropout=0.0)
    fixed = car.lidar(LidarSpec(beams=4, v_fov=(-2, 2), noise=0.0, dropout=0.0, sweep=False))
    swept = car.lidar(spec)
    fw, sw = fixed["points"], swept["points"]
    near_front = lambda P: P[(np.abs(P[:, 1]) < 3) & (P[:, 0] > 0), 0]   # noqa: E731
    # at 20 m/s and 10 Hz the car moves 2 m during a turn; the forward column fired half a turn before
    # the end, so in the end-of-turn frame the wall looks about 1 m further away in that direction
    assert near_front(sw).mean() - near_front(fw).mean() == pytest.approx(1.0, abs=0.25)


@pytest.mark.parametrize("Env", [LidarVisionDrivingEnv, VisionDrivingEnv])
def test_env_spaces_and_a_clean_drive(Env):
    env = Env(task="route", route_length=(150.0, 250.0), **LIGHT, seed=3)
    obs, info = env.reset(seed=3)
    for k, space in env.observation_space.spaces.items():
        assert space.contains(obs[k]), k
    if Env is VisionDrivingEnv:
        assert "lidar_range" not in obs and {"camera_front", "camera_front_left", "camera_front_right"} <= set(obs)
    else:
        assert "lidar_range" in obs and "camera_front" in obs
    obs, info = drive(env, seed=3)
    d = info["driving"]
    assert d["end"] == "route_complete" and d["route_completion"] == 1.0, d
    assert d["infraction_counts"] == {}, d


def test_hazards_hit_a_driver_who_ignores_them():
    env = LidarVisionDrivingEnv(task="pedestrian", **LIGHT, seed=5)
    _, info = drive(env, seed=5, see_hazards=False)
    assert info["driving"]["infraction_counts"].get("collision_pedestrian") == 1
    past = lambda e, i: e.max_s > e.scenario["at_s"] + 15          # noqa: E731
    _, info = drive(env, seed=5, see_hazards=True, until=past)
    assert env.scenario.get("started_t") is not None               # the pedestrian did step out
    assert not env.infractions and env.max_s > env.scenario["at_s"] + 10
    env = LidarVisionDrivingEnv(task="lead_brake", **LIGHT, seed=5)
    _, info = drive(env, seed=5, see_hazards=False)
    assert info["driving"]["infraction_counts"].get("collision_vehicle") == 1


def test_red_light_is_reported():
    env = LidarVisionDrivingEnv(task="route", n_cars=0, n_pedestrians=0, seed=2, randomize=False, **LIGHT)
    env.reset(seed=2)
    for node in env.city.nodes.values():                     # every light red, always
        node.offset = 0.0
    env.city.plan.state = lambda heading, t: "red"
    red = []
    for _ in range(1200):
        a = follow(env)
        a[1] = 0.4                                           # but drive on regardless
        _, _, term, trunc, info = env.step(a)
        red += [e for e in info["infractions"] if e["kind"] == "red_light"]
        if term or trunc:
            break
    passed = sum(1 for st in env.stops if env.max_s + env.car_spec.length / 2 > st[0])
    assert len(red) == passed and passed >= 1
