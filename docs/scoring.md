# Run scoring

Finishing is not the whole story. A run that clips every gate by 5 cm, or whose position
estimate is 2 m off, or that stops sending commands for half a second, finished but is not
ready. `aerosim.scoring` records a run and says how it went, with the reasons.

## What it measures

| Section | What | Strike when (defaults in `Limits`) |
|---|---|---|
| Gates | Every crossing of a gate's plane: where it crossed (across and down from the centre), margin to the inner frame, speed, angle to the gate's axis, direction, whether it was the next gate | margin under 0.15 m (close call), through the frame outside the opening, backwards, out of sequence, gates the race counted as missed |
| Tracking | Distance to a reference path you give (RMS, p95, max) | RMS over 1 m |
| Estimator | The flyer's own position estimate against the truth, overall, near gates (within 3 m) and away from them | RMS over 0.5 m |
| Freezes | Gaps between commands and between camera frames used while airborne; hovering in place | no command for 0.5 s, no frame for 0.25 s, stalled for 3 s |
| Latency | Capture to command (age of the picture a command was based on) and capture to use | p95 capture-to-command over 100 ms |
| Result | Finished, race time, lap times, gates, collisions, why it ended | a crash |

A summary is plain JSON: `result`, `gates` (with every crossing), `tracking`, `estimator`,
`latency`, `strikes` (each with time, kind and a sentence), `strike_counts`, `clean`
(finished with no strikes) and the `limits` used.

## Use it

Any loop, any controller:

```python
from aerosim.scoring import RunRecorder, Limits
rec = RunRecorder(sim, reference=path_xyz, limits=Limits(close_call_m=0.2), meta={"seed": 3})
rec.record()
while flying:
    rec.on_frame(t_capture)                          # a camera frame was used (optional)
    rec.on_command(based_on_frame=t_capture)         # a command went out (optional)
    sim.step(1)
    rec.record(est_position=my_estimate)             # estimate optional
rec.save("summary.json")
```

The AIGP stack's link does all of that for you: `links.SimLink(sim, recorder=rec).run(racer)`.

Gymnasium: wrap the race env and read the score when the episode ends.

```python
from aerosim.scoring import ScoredEnv
env = ScoredEnv(AigpRaceEnv(camera=True, frame_delay=True))
obs, info = env.reset()
...
env.set_estimate(my_position_estimate)               # optional, before each step
obs, r, term, trunc, info = env.step(action)
if term or trunc:
    print(info["score"]["strike_counts"])
```

Repeat and aggregate:

```python
from aerosim.scoring import run_trials
runs, agg = run_trials(lambda seed: one_run(seed), seeds=range(20))
agg  # finish_rate, clean_runs, race_time_s stats, min_gate_margin_m stats, strikes_per_run, dnf_reasons
```

or from the command line, for the reference stack on random courses:

```bash
PYTHONPATH=python python3 tools/aigp_score.py --camera oracle --seeds 0 20 --out runs/
PYTHONPATH=python python3 tools/aigp_score.py --camera render --real-camera --delay --seeds 0 5 --out runs_real/
```

## Tests

`python/tests/test_scoring.py` flies straight lines through a gate by teleporting and checks
the crossing offsets and margins against the geometry, the close-call, frame-hit and
backwards strikes, the gate frame for a rotated gate, tracking, estimator error, a command
freeze and the latency budget on a hover, and a full reference race that scores clean.
