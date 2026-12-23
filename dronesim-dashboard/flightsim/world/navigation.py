"""Waypoint guidance shared by the live world and the headless learning environment.

Coordinates here are north, east, altitude. The policy sets a horizontal speed
limit. The vehicle's flight software still controls every motor from sensors.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math


def bounded(value, low, high, name):
    if type(value) not in (int, float) or not low <= value <= high:
        raise ValueError(f"{name} must be in [{low}, {high}]")
    return float(value)


@dataclass(frozen=True)
class ApproachPolicy:
    """Linear feedback on remaining horizontal distance and closing velocity."""
    gain: float
    brake: float

    def __post_init__(self):
        bounded(self.gain, 0, 5, "gain")
        bounded(self.brake, 0, 5, "brake")

    def __call__(self, observation):
        n, e, _, vn, ve, _ = observation
        distance = math.hypot(n, e)
        closing = (n * vn + e * ve) / max(distance, 1e-6)
        return max(0.5, self.gain * distance - self.brake * closing)


class Route:
    """One episode, clocked entirely in physics ticks. Manual commands preempt it."""

    def __init__(self, vehicle, waypoints, speed=6, policy=None):
        if not isinstance(waypoints, (list, tuple)) or not 1 <= len(waypoints) <= 64:
            raise ValueError("provide 1 to 64 waypoints")
        self.points = []
        for n, e, alt in waypoints:
            self.points.append([bounded(n, -5000, 5000, "north"), bounded(e, -5000, 5000, "east"),
                                bounded(alt, 1, 500, "altitude")])
        self.speed = bounded(speed, 0.5, 20, "speed")
        self.policy = ApproachPolicy(**policy) if policy is not None else None
        self.v = vehicle
        self.start = vehicle.k
        self.period = max(1, round(vehicle.world.physics_rate / 4))
        self.next_tick = vehicle.k
        self.index = 0
        self.elapsed = self.score = 0.0
        self.previous = self.limit = None
        self.status = "preflight" if vehicle.sim.vehicle.state.on_ground else "flying"
        self.observation = self.observe()
        self.deadline = 10
        if self.status == "flying":
            self.begin_leg()

    @property
    def active(self):
        return self.status in ("preflight", "arming", "climbing", "flying")

    def observe(self):
        state = self.v.sim.vehicle.state
        n, e, alt = self.points[self.index]
        return (n - state.pos[0], e - state.pos[1], alt + state.pos[2],
                state.vel[0], state.vel[1], -state.vel[2])

    def begin_leg(self):
        self.status = "flying"
        self.observation = self.observe()
        self.previous = math.hypot(*self.observation[:3])
        self.deadline = self.elapsed + 20 + 2 * self.previous / min(self.speed, 1.5)
        self.limit = None

    def finish(self, status):
        self.status = status
        self.v.sim.event("route", status, f"{self.index}/{len(self.points)} waypoints")

    def act(self, limit):
        limit = min(self.speed, max(0.5, float(limit)))
        if self.limit != limit:
            n, e, alt = self.points[self.index]
            self.v.command(dict(cmd="goto", n=n, e=e, alt=alt, speed=limit))
            self.limit = limit

    def tick(self, manual=False):
        """Advance the task. Return True when a new action is due in manual mode."""
        if not self.active:
            return False
        v = self.v
        sim = v.sim
        self.elapsed = (v.k - self.start) * v.world.dt
        if sim.fsw_error or sim.vehicle.crashed or v.stopped or sim.fsw_mode in ("FAILSAFE_LAND", "LAND", "RTL"):
            self.score -= 25
            self.finish("failed")
            return False
        if v.k < self.next_tick:
            return False
        self.next_tick = v.k + self.period
        if self.status in ("climbing", "flying") and sim.fsw_mode == "DISARMED":
            self.score -= 25
            self.finish("failed")
            return False
        if self.elapsed >= self.deadline:
            self.score -= 25
            self.finish("timeout")
            if not sim.vehicle.state.on_ground:
                v.command({"cmd": "hold"})
            return False
        if self.status == "preflight":
            if v.k * v.world.dt >= 1.25:
                v.command({"cmd": "arm"})
                self.status = "arming"
            return False
        if self.status == "arming":
            if sim.fsw_log.get("armed") == 0:
                self.finish("rejected")
            else:
                v.command({"cmd": "takeoff", "alt": self.points[0][2]})
                self.status = "climbing"
                self.deadline = self.elapsed + 15 + self.points[0][2]
            return False
        if self.status == "climbing":
            if -sim.vehicle.state.pos[2] < self.points[0][2] - 0.5:
                return False
            self.begin_leg()

        self.observation = self.observe()
        distance = math.hypot(*self.observation[:3])
        velocity = math.hypot(*self.observation[3:])
        if self.limit is not None:
            # Dense progress reward with a time cost and a penalty for fast approaches.
            cost = 1 + 0.1 * velocity ** 2 / (1 + distance)
            self.score += self.previous - distance - self.period * v.world.dt * cost
        self.previous = distance
        if distance <= 1.5 and velocity <= 1.5:
            self.score += 10
            self.index += 1
            sim.event("route", "waypoint", str(self.index))
            if self.index == len(self.points):
                self.finish("complete")
                return False
            self.begin_leg()
        if not manual:
            self.act(self.policy(self.observation) if self.policy else self.speed)
        return True

    def state(self):
        return {"status": self.status, "active": self.active, "reached": self.index, "waypoints": self.points,
                "score": round(self.score, 2), "elapsed": round(self.elapsed, 2), "speed": self.speed,
                "limit": self.limit, "policy": asdict(self.policy) if self.policy else None}
