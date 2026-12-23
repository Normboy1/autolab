"""Paired straight-road braking experiments on generated city streets.

The controller only receives a noisy single-ring front lidar scan, wheel
speed and the requested cruise speed. Ground truth is reserved for scoring.
"""
from dataclasses import dataclass
import math

import numpy as np

from .car import CarSpec, LidarSpec
from .env import CityDrivingEnv


CASES = ("crossing", "braking", "waiting", "clear")
POLICIES = ("reactive", "predictive")
SCAN = LidarSpec(beams=1, v_fov=(0.0, 0.0), h_res=0.4, max_range=45.0, min_range=0.08,
                 sweep=False, noise=0.025, dropout=0.025)
DT = 0.05


@dataclass(frozen=True)
class Decision:
    acceleration: float
    reason: str
    gap: float = None
    lateral: float = None
    lateral_speed: float = None
    closing_speed: float = None


def cluster_scan(points):
    """Split scan-ordered XYZ returns at range discontinuities in the lane and its margins."""
    forward = points[(points[:, 0] > 0) & (points[:, 0] < 38) & (abs(points[:, 1]) < 4.6), :2]
    if len(forward) < 2:
        return []
    breaks = np.flatnonzero(np.linalg.norm(np.diff(forward, axis=0), axis=1) > 0.58) + 1
    clusters = []
    for group in np.split(forward, breaks):
        if len(group) < 2:
            continue
        # Use the near face so a long side panel does not shift the track.
        close = group[group[:, 0] < group[:, 0].min() + 0.48]
        if len(close) >= 2:
            clusters.append((float(np.median(close[:, 0])), float(np.mean(close[:, 1]))))
    return clusters


class BrakePlanner:
    """Compare current occupancy with a constant-velocity crossing forecast.

    Both variants share the scanner and association gates. The predictive
    variant also checks lateral motion and a hard stop by a moving lead.
    """

    def __init__(self, policy, cruise):
        if policy not in POLICIES:
            raise ValueError(policy)
        self.predictive = policy == "predictive"
        self.cruise = cruise
        self.tracks = []
        self.last = 0.0

    def update(self, points, speed):
        available = list(self.tracks)
        self.tracks = []
        demand = min(2.2, max(-1.0, 1.45 * (self.cruise - speed) + 0.16))
        best = Decision(demand, "Cruise")
        for x, y in sorted(cluster_scan(points)):
            def cost(track):
                px, py, vx, vy, _ = track
                return ((x - px - 0.1 * vx) / 1.9)**2 + ((y - py - 0.1 * vy) / 0.54)**2

            match = min(available, key=cost, default=None)
            if match and cost(match) < 1:
                available.remove(match)
                px, py, vx, vy, age = match
                vx = 10.0 * (x - px) if age == 1 else 0.54 * vx + 4.6 * (x - px)
                vy = 0.58 * vy + 4.2 * (y - py)
                age += 1
            else:
                vx, vy, age = -speed, 0.0, 1
            self.tracks.append((x, y, vx, vy, age))
            closing = max(0., -vx)
            inside = abs(y) < 1.24
            crossing = False
            if self.predictive and age >= 3 and y * vy < 0 and abs(vy) > 0.55:
                # Does the track intersect the car's swept width around arrival?
                arrival = min(3., x / max(speed, 2.))
                crossing = abs(y + vy * arrival) < 1.65 and abs(y) < 3.8
            if not (inside or crossing) or x > 34:
                continue
            if age == 1 and x > 13:
                continue
            decel = closing**2 / (2 * max(0.12, x - 2.55 - 0.23 * closing))
            if closing < 0.2 and x > 3.1:
                decel = -min(1.6, 0.56 * (x - 3.1))
            if self.predictive and inside and age >= 2 and speed > 1.:
                # Reserve space if a lead starts braking at 8 m/s² now.
                # A receding return does not need a closing-speed response.
                lead = max(0., speed + vx)
                space = x - 2.6 - 0.32*speed + lead**2 / 16.
                if lead < speed + 0.4 and x < 1.8*speed + 3:
                    decel = max(decel, speed**2 / (2*max(0.12, space)))
            request = -min(8.8, decel)
            if x < 5.6 and speed < 2.2 and vx < 0.15:
                request = min(request, -2.2)
            if request < best.acceleration:
                reason = "Forecast crossing" if not inside else "Lane occupied"
                best = Decision(request, reason, x, y, vy, closing)
        # Limit the rate of ordinary acceleration changes, with an emergency override.
        accel = min(self.last + 0.65, best.acceleration)
        if accel > -5.5:
            accel = max(self.last - 1.25, accel)
        self.last = accel
        return Decision(accel, best.reason, best.gap, best.lateral, best.lateral_speed, best.closing_speed)


def setup(case, seed, wet):
    """One controlled encounter on a straight curb lane with no unrelated traffic."""
    if case not in CASES:
        raise ValueError(case)
    env = CityDrivingEnv(cameras=(), lidar=False, randomize=False, n_cars=0, n_pedestrians=0)
    env.reset(seed=seed, options={"city_seed": seed, "weather": "rain" if wet else "clear"})
    rng = np.random.default_rng(seed)
    lanes = [lane for lane in env.city.lanes if lane.index == lane.lanes-1 and lane.path.length >= 72]
    if not lanes:
        raise ValueError(f"No long curb lane in city {seed}")
    lane = lanes[int(rng.integers(len(lanes)))]
    env.route_seq = [("lane", lane.id)]
    env.route = lane.path
    env._route_info()
    c = env.car
    # A separate bumper scanner leaves the standard roof lidar and its observations intact.
    c.spec = CarSpec(lidar_mount=(c.spec.length / 2 + 0.015, 0, -0.86))
    cruise = float(rng.uniform(9.2, 13.2))
    p, yaw = env.route.at(4.)
    c.reset(*p, yaw, speed=cruise)
    c.wet = float(wet)
    env._pose_ego()
    speed = float(rng.uniform(1.25, 1.85))
    start = float(rng.uniform(0.46, 0.82))
    where = 4 + c.spec.length/2 + cruise * (start + 3.35/speed + rng.uniform(-0.42, 0.4))
    actor = None
    if case in ("crossing", "waiting"):
        p, yaw = lane.path.at(where)
        right = np.array([-math.sin(yaw), math.cos(yaw)])
        actor = env.traffic.add_pedestrian_at(p + right * 3.35)
        actor.yaw = yaw - math.pi/2
        if case == "crossing":
            env.task = "pedestrian"
            env.scenario = dict(ped=actor, trigger_s=4+cruise*start, speed=speed, walk_m=7.0)
    elif case == "braking":
        where = float(rng.uniform(21., 28.))
        actor = env.traffic.spawn_car(lane=lane.id, s=where, v=cruise*0.81)
        env.task = "lead_brake"
        env.scenario = dict(lead=actor, brake_at=start, v0=actor.v0)
    env.traffic.refresh_ids()
    env.traffic.update(0., 0.)
    if wet:
        env.sim.set_weather("rain", time_of_day_h=18.08, visibility_m=740)
    return env, actor, cruise, where


def clearance(car, actor):
    """Separation between axis-aligned ground footprints on these straight approaches."""
    if actor is None:
        return None
    s, c = math.sin(car.yaw), math.cos(car.yaw)
    dn, de = actor.n-car.n, actor.e-car.e
    # Pedestrians face across the lane, while the lead car faces along it.
    turn = actor.yaw - car.yaw
    along, across = abs(math.cos(turn)), abs(math.sin(turn))
    length = along * actor.length + across * actor.width
    width = along * actor.width + across * actor.length
    dx = abs(c*dn + s*de) - (car.spec.length + length)/2
    dy = abs(-s*dn + c*de) - (car.spec.width + width)/2
    return math.hypot(max(0., dx), max(0., dy))


def run_case(case, seed, wet, policy, capture=None):
    """Run a 20 Hz closed loop, sampling lidar and updating the planner every second tick.

    capture(env, actor, lidar_xy, decision) is called immediately before applying
    the command. This keeps images, point clouds and their annotations aligned.
    """
    env, actor, cruise, station = setup(case, seed, wet)
    planner = BrakePlanner(policy, cruise)
    car = env.car
    first_brake, closest, contact, passed = None, math.inf, False, False
    speeds, accelerations = [car.speed], []
    reached_stop = 0
    outcome = "timeout"
    try:
        for tick in range(160):
            if tick % 2 == 0:
                points = car.lidar(SCAN)["points"]
                decision = planner.update(points[:, :2], car.wheel_speed())
                if capture:
                    capture(env, actor, points[:, :2], decision)
                if decision.acceleration < -0.6 and first_brake is None:
                    first_brake = round(env.t, 3)
            a = decision.acceleration
            _, _, ended, truncated, info = env.step([0, a/(car.spec.max_accel if a >= 0 else car.spec.max_brake)])
            gap = clearance(car, actor)
            if gap is not None:
                closest = min(closest, gap)
            if car.collided is not None or gap == 0.:
                outcome, contact = "contact", True
                break
            accelerations.append((car.speed-speeds[-1])/DT)
            speeds.append(car.speed)
            if ended or truncated or not info["on_road"]:
                outcome = "off route"
                break
            if case == "braking":
                stopped = car.speed < 0.2 and actor.v < 0.3 and gap < 8
                reached_stop = reached_stop + 1 if stopped else 0
                if reached_stop >= 10:
                    outcome, passed = "stopped", True
                    break
            elif env.max_s > station + 5.:
                outcome, passed = "cleared", True
                break
        if capture:
            capture(env, actor, car.lidar(SCAN)["points"][:, :2], Decision(0., outcome.title()))
        # Derivative of a 0.25 s moving mean, excluding discontinuities from collision resolution.
        acc = np.asarray(accelerations)
        jerk = (acc[5:] - acc[:-5]) / (5*DT)
        return dict(case=case, seed=int(seed), wet=bool(wet), policy=policy, outcome=outcome,
                    success=passed, contact=contact, time_s=round(env.t, 3), entry_mps=round(cruise, 3),
                    first_brake_s=first_brake, min_gap_m=None if math.isinf(closest) else round(closest, 3),
                    peak_decel_mps2=round(float(max(0., -min(acc, default=0.))), 3),
                    p95_jerk_mps3=round(float(np.percentile(np.abs(jerk), 95)), 3) if jerk.size else None)
    finally:
        env.close()
