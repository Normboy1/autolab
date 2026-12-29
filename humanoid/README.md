# Humanoid: teaching a T800 to walk

EngineAI's T800 is a real full-size humanoid (85 kg, 25 joints here). This project teaches it to walk in simulation, by
trial and error, on a laptop: 2,048 copies practise at once. Tell it how fast to go forward, sideways and round, and it
does that, and catches itself when shoved. **Simulation only: it has never run on a real robot.**

    .venv/bin/pip install mujoco torch                 # optional extras of the lab; torch only for training
    .venv/bin/python -m humanoid.robot                 # fetches the maker's model (100 MB, once)
    .venv/bin/python -m humanoid.show exam --first 1000    # 200 trials, about half a minute
    .venv/bin/python -m humanoid.show film             # runs/humanoid/walk.mp4
    .venv/bin/python -m humanoid.app                   # drive it yourself: http://127.0.0.1:8102/
    .venv/bin/python -m humanoid.train --minutes 40    # practise

## Result

The pass marks were fixed before training. Each trial lasts 20 s, with five different commands and five shoves of 0.6 m/s,
in the maker's complete model, with noisy sensors, late motors, and a floor grip, load and motor strength of its own.

| 200 trials not used for tuning (seeds 1000-1199) | Result | Pass mark |
|---|---|---|
| Falls | 2 (1%) | at most 5% |
| Forward speed error, average | 0.05 m/s | under 0.15 |
| Sideways speed error, average | 0.05 m/s | under 0.15 |
| Turning error, average | 0.08 rad/s | none set |

Both falls came while it was told to stand still.

## Drive it yourself

`humanoid.app` runs the full model live and draws it in the browser. Drive with W A S D, Q and E, or click the floor and it
turns round and walks there (`steer`; this part uses its true position, which a real robot would have to estimate). The
buttons cause trouble; B picks one at random. Falls in 60 trials each, a quarter each of standing,
walking, walking in a curve and stepping sideways:

| Trouble | Falls in 60 |
|---|---|
| Shove, 0.8 m/s | 0 |
| 15 kg more on its back, for 15 s | 0 |
| Left knee motor at 60%, for 10 s | 0 |
| Slippery floor, grip 0.2, for 8 s | 4 |
| Wind, 60 N, for 4 s | 15 |

It only ever practised with short shoves, never a steady push, so the wind is its weakest point.

The idea of a live studio with a key for sudden trouble comes from [DroneLab](https://github.com/lucialuka/DroneLab). That
project has no licence, so none of its code is used here.

## How it works

- The controller runs 50 times a second. It sees the gyro, which way is down, joint angles and speeds, its last action,
  the command and a stride clock. It is not told its own speed or position, which a real robot cannot measure directly.
- The network adds its corrections to a fixed marching motion (`march` in `env.py`) that has no balance of its own.
- While standing, a knock felt by the gyro starts two strides of stepping (`Reflex`).
- Training is PPO, written here in one file (`train.py`). Everything is also learned mirrored, left for right.

## What went wrong on the way

| Version | Falls in 200 | What was wrong |
|---|---|---|
| 1 | 200 | Stood still and ignored commands: the rewards paid for it |
| 2 | stopped early | Paid less for standing still, but never discovered stepping. The marching motion fixed that |
| 3 | 147 | Walked, but had to keep its feet planted while standing, so a shove felled it. Hardly turned |
| 4 | 68 | Its legs passed through each other in the simple training model, and clashed in the full one |
| 5 | 1 | Trained with leg and forearm contacts |

These are the trials used for tuning (seeds 0-199), which is why the result above comes from new ones.

## Limits

- Flat floor only: no stairs, slopes, or getting up after a fall. The arms only swing at the shoulder.
- The exam's shoves always arrive at the same moment of the stride. With random moments, version 5 fell in 2% of 160 trials.
- The network that ships is the result of about 100 minutes in three runs, versions 3 to 5, with the settings changed in
  between. One run from nothing with the final settings has not been tried.
- A real robot would also need the motors' torque-speed limits and heat, and careful testing on a hoist.

The robot model is EngineAI's, BSD 3-Clause, from
[engineai_robotics_native_sdk](https://github.com/engineai-robotics/engineai_robotics_native_sdk); it is downloaded, not
copied here. The motor gains and standing pose are the maker's published training values.
