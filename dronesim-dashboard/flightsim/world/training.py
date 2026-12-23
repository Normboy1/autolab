"""Dependency-free policy training on isolated worlds with the reference X500."""
from __future__ import annotations

from dataclasses import asdict
import random
import threading

from ..runner import REFERENCE_FSW
from .navigation import ApproachPolicy, Route, bounded


class NavigationEnv:
    """Gym-style API. Each action sets the horizontal speed limit for 0.25 s."""

    def __init__(self, waypoints=((20, 0, 5),), speed=8, wind=(2, 1, 0), fsw=None):
        self.waypoints, self.speed, self.wind = waypoints, speed, wind
        self.fsw = fsw or f"py:{REFERENCE_FSW}:ReferenceFSW"
        self.world = None

    def reset(self, *, seed=1):
        from .core import World

        self.close()
        self.world = World({"world": {"seed": seed, "fsw": self.fsw},
                            "environment": {"wind": self.wind, "turbulence": 0.4}})
        try:
            vehicle = self.world.spawn({"name": "learner", "model": "x500/x500.urdf"})
            self.route = Route(vehicle, self.waypoints, self.speed)
            while not self.route.tick(manual=True) and self.route.active:
                self.world.step(self.route.period)
            if not self.route.active:
                raise RuntimeError(f"episode could not start ({self.route.status})")
        except Exception:
            self.close()
            raise
        return self.route.observation, self.route.state()

    def step(self, action):
        if self.world is None or not self.route.active:
            raise RuntimeError("call reset() before stepping a new episode")
        route = self.route
        before = route.score
        route.act(bounded(action, 0.5, self.speed, "speed"))
        self.world.step(route.period)
        route.tick(manual=True)
        timeout = route.status == "timeout"
        return route.observation, route.score - before, not route.active and not timeout, timeout, route.state()

    def close(self):
        if self.world:
            self.world.stop()
            self.world = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def _rollout(policy, target, wind, seed, cancel):
    with NavigationEnv([target], wind=wind) as env:
        obs, info = env.reset(seed=seed)
        while info["active"]:
            if cancel and cancel.is_set():
                return None
            action = min(env.speed, policy(obs)) if policy else env.speed
            obs, _, _, _, info = env.step(action)
        return {key: info[key] for key in ("score", "status", "elapsed")}


def train(candidates=8, seed=1, cancel=None):
    """Seeded random search. Yield progress after each flight, then held-out scores."""
    if type(candidates) is not int or candidates < 1 or type(seed) is not int:
        raise ValueError("expected a positive number of candidates and an integer seed")
    rng = random.Random(seed)
    best, best_score = None, float("-inf")
    scores = []
    for i in range(candidates + 1):
        # Compare every policy and the constant-speed baseline on identical disturbances.
        policy = None if i == 0 else ApproachPolicy(rng.uniform(0.4, 2.2), rng.uniform(0, 2.5))
        results = []
        for offset, east in enumerate((-6, 6)):
            flight = _rollout(policy, [18, east, 5], (2, 1, 0), seed + offset, cancel)
            if flight is None:
                return
            results.append(flight["score"])
            yield {"completed": 2 * i + offset + 1}
        mean = round(sum(results) / len(results), 2)
        scores.append(mean)
        if i and mean > best_score:
            best, best_score = policy, mean
        yield {"scores": list(scores), "best": asdict(best) if best else None}

    validation = []
    for policy in (None, best):
        flight = _rollout(policy, [16, 9, 5], (-1, 3, 0), seed + 2, cancel)
        if flight is None:
            return
        validation.append(flight)
        yield {"completed": 2 * (candidates + 1) + len(validation)}
    yield {"validation": validation}


class TrainingJob:
    """One bounded background job per server. It never runs user-supplied code."""

    def __init__(self):
        self.cancel = threading.Event()
        self.state = {"status": "idle"}

    def start(self, candidates, seed):
        if self.state["status"] == "running":
            raise ValueError("a training job is already running")
        if type(candidates) is not int or not 1 <= candidates <= 32 or type(seed) is not int:
            raise ValueError("expected 1–32 candidates and an integer seed")
        self.cancel.clear()
        self.state = {"status": "running", "seed": seed, "completed": 0, "total": 2 * candidates + 4,
                      "scores": [], "best": None}
        threading.Thread(target=self._run, args=(candidates, seed), daemon=True, name="policy-search").start()
        return self.state

    def _run(self, candidates, seed):
        try:
            for update in train(candidates, seed, self.cancel):
                self.state = {**self.state, **update}
            self.state = {**self.state, "status": "cancelled" if self.cancel.is_set() else "complete"}
        except Exception as exc:
            self.state = {**self.state, "status": "error", "message": str(exc)[:200]}
