# Dogfight game (`python/aerosim/combat`)

An original air-combat game: two teams of AI-flown Storks fight with a fictional forward gun. It is a
game on top of the lab's flight physics. It is separate from the real-aircraft stack (ArduPilot SITL,
MAVLink, the surveillance autonomy) and never talks to an autopilot.

```
PYTHONPATH=python .venv/bin/python tools/dogfight.py --seed 1 --per-team 3 --time 300
# -> runs/dogfight/seed1/battle.jsonl (20 Hz states, rounds, events) and summary.json (scoreboard)
```

## What is simulated

| Part | Model |
|---|---|
| Aircraft | `QuadplaneFDM("stork")` at 400 Hz: CAD aero tables, measured prop, motor, battery, servo lag, stall, Dryden turbulence |
| Damage (`damage.py`) | Hit spheres per part: wings, tail, motor, battery, flight controller, fuselage. Damage feeds into the FDM through `aero_hook`: lost lift and a rolling moment on a holed wing, lost tail authority and stability, lower motor efficiency, frozen controls when the battery or flight controller is destroyed |
| Gun | Fictional. 230 m/s rounds with gravity and quadratic drag, 16 rounds/s, 600 rounds, 0.35° dispersion, on a ±7° stabilised mount slewing at 90°/s |
| Inner loop (`flight.py`) | Bank → roll rate → aileron, g → pitch rate → elevator with alpha and g limiters and gain scheduling, sideslip damper, airspeed/throttle |
| AI pilot (`pilot.py`) | Fighter tactics: terrain recovery, collision avoidance, defensive breaks with jinks, lead/lag/pure pursuit with ballistic lead and line-of-sight-rate feed-forward, corner-speed energy management, separation out of stalemates, bouncing busy targets. Pilots see forward only, check six now and then, and learn who shot them |
| Battle (`battle.py`) | Teams start 900 m apart at 150 m AGL over the flat field. Kills are credited to the last attacker within 30 s; collisions and ground strikes are nobody's kill |

## State

- Battles run at about 3× real time for 3v3 on a laptop.
- Gun kills happen. Accuracy is around 10% of rounds fired. Fights between equal aircraft often end
  in a turning stalemate or on the time limit, much as they would in reality.
- Mid-air collisions still happen too often.
- No replay video renderer yet. The log has everything a renderer needs: positions, attitudes,
  surfaces, gun angles, rounds and events.

`python/tests/test_combat.py` checks the damage physics, the time-of-flight formula and a short battle.
