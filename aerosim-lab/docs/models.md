# Bring your own models: racing policies and YOLO gate detectors

The AIGP racing stack has two learned parts you can swap for your own:

| Part | Loader | Formats |
|---|---|---|
| Racing policy (state → setpoint) | `aerosim.aigp.policies.load_policy` | Stable-Baselines3 `.zip` (PPO, SAC, TD3, A2C, DDPG, sb3-contrib incl. RecurrentPPO), ONNX, PyTorch (`torch.export` `.pt2`, or a whole module saved with `torch.save`) |
| Gate detector (camera → gates) | `aerosim.aigp.detectors.load_detector` | YOLO via Ultralytics `.pt` (v5u, v8, v11, YOLO26, ...) or ONNX export; detect, segment or pose models; or the built-in `classic` colour detector |

Every tool takes them the same way:

```bash
# evaluate a policy in the simulator (state-based, 10 episodes: 1 clean + 9 randomised and noisy)
PYTHONPATH=python .venv/bin/python tools/eval_policy.py runs/my_ppo
PYTHONPATH=python .venv/bin/python tools/eval_policy.py --check my_policy.onnx      # load + describe only

# fly it over the real AIGP MAVLink link, with your detector
PYTHONPATH=python .venv/bin/python tools/race_mavlink.py runs/my_ppo --detector models/gates-pose.onnx

# record a video: onboard camera with the detector's view drawn on it, attitude, motors, state
PYTHONPATH=python .venv/bin/python tools/race_video.py runs/my_ppo --detector models/gates-pose.pt
```

## Policies

`load_policy(path)` accepts:

* a **directory** with `policy.json` / `policy.yaml`, or the lab's layout (`model.zip` +
  `vecnormalize.pkl`), or a single model file;
* a **model file**: `.zip` (SB3), `.onnx`, `.pt2` (`torch.export`), `.pt` / `.pth` (`torch.save(model)`).
  A config with the same stem next to it (`my_policy.onnx` + `my_policy.json`) is picked up;
* a **config file** (`.json`, `.yaml`) whose `"model"` is relative to it.

With no config, a policy is assumed to use the lab's layout: 25 inputs (`rl.build_obs`) and 4
attitude outputs. A config describes anything else. Every key is optional:

```yaml
format: onnx               # sb3 | onnx | torch          (default: from the extension)
model: racer.onnx
algo: PPO                  # sb3 only (or SAC, TD3, RecurrentPPO, TQC, ...)
normalize: vecnormalize.pkl   # or {mean: [...], std: [...]}, or null
clip_obs: 10
frame_stack: 1             # stack the last N observations, oldest first
obs:                       # what the network sees, in order (default: the lab's 25)
  - {feature: v_body, scale: 0.1}
  - gravity_body
  - {feature: gyro, scale: 0.1}
  - {feature: gate1_rel_body, scale: 0.1}
  - gate1_axis_body
  - {feature: gate2_rel_body, scale: 0.1}
  - gate2_axis_body
  - last_action
action:
  mode: attitude           # attitude: roll, pitch, yaw offset, thrust
                           # ctbr:     roll, pitch, yaw rate, thrust
                           # quat:     w, x, y, z, thrust (absolute attitude)
  max_tilt_deg: 40         # attitude: [-1, 1] -> +-40 deg roll / pitch
  yaw_step_deg: 30         # attitude: yaw setpoint = current heading +- 30 deg
  max_rate_dps: [300, 300, 200]   # ctbr: [-1, 1] -> deg/s
  thrust: hover            # hover: 0 = hover (0.29), 1 = full, -1 = none
                           # signed: [-1, 1] -> [0, 1];  unit: already 0..1
  clip: true
```

Observation features (body frame FRD unless `_world`; NED world; gate 1 = next gate, gate 2 =
the one after; each multiplied by its `scale`):

| feature | size | | feature | size |
|---|---|---|---|---|
| `v_body`, `v_world` | 3 | | `gate1_rel_body`, `gate2_rel_body` | 3 |
| `gravity_body` | 3 | | `gate1_axis_body`, `gate2_axis_body` | 3 |
| `gyro` (rad/s) | 3 | | `gate1_rel_world`, `gate2_rel_world` | 3 |
| `quat` (w, x, y, z) | 4 | | `gate1_axis_world`, `gate2_axis_world` | 3 |
| `euler` (roll, pitch, yaw rad) | 3 | | `gate1_dist`, `gate2_dist` | 1 |
| `position` (NED m) | 3 | | `last_action` | 4 or 5 |
| `zeros:N` (padding) | N | | | |

The loader checks the observation size against the model's input and says so if they differ.
Only attitude and CTBR reach the drone: the AIGP protocol has no motor-level command.

**Exporting from PyTorch.** Torch 2.16 no longer loads TorchScript. Use one of:

```python
torch.onnx.export(actor, torch.zeros(1, n_obs), "racer.onnx", dynamo=False)   # or dynamo=True
torch.export.save(torch.export.export(actor, (torch.zeros(1, n_obs),)), "racer.pt2")
torch.save(actor, "racer.pt")                                                 # whole module
```

For an SB3 policy, the actor is `nn.Sequential(policy.mlp_extractor.policy_net, policy.action_net)`;
give its VecNormalize statistics as `normalize: {mean, std}` (std = sqrt(var + 1e-8)).

**What the policy gets.** In `eval_policy.py` / `race_video.py`, simulator truth (with
estimator-like noise on the randomised episodes). Over MAVLink (`race_mavlink.py`), only what
crosses the wire: position and velocity come from the camera + IMU gate-map estimator, so a
policy that relies on exact position will see the estimator's errors.

## Gate detectors

`load_detector(spec)` takes `classic` (default), a YOLO `.pt`, a YOLO `.onnx`, or a config:

```yaml
model: gates-pose.onnx
task: auto           # detect | segment | pose; auto reads it from the model
conf: 0.35
iou: 0.5
imgsz: 640           # default: from the model
classes: null        # class ids to keep
keypoints: [0, 1, 2, 3]   # pose: which keypoints are the 4 opening corners (any order)
corners: inner       # pose: keypoints mark the opening (inner) or the outer frame
box: outer           # detect: the box is the outer frame (or the opening: inner)
inner_m: 1.5         # opening size, m (AIGP)
outer_m: 2.7         # outer frame size, m
```

Each detection becomes the opening's 4 corners and a PnP pose, which the estimator fuses:

* **pose** (recommended): 4 corner keypoints → full pose (range, bearing and the gate's angle).
  A corner with confidence < 0.3 falls back to the box.
* **segment**: a ring mask → its hole is the opening (as the classic detector); a filled mask
  → the outer quad.
* **detect**: the box is taken as a square gate facing the camera: range and bearing only, and
  range reads a few % short with the camera's 20° uptilt.

ONNX models are decoded here (letterbox, NMS, masks, keypoints) for both raw heads (YOLOv8/11)
and NMS-free end-to-end heads (YOLO26/v10); boxes and scores match Ultralytics' own predictions on
the same ONNX file exactly. Ultralytics' anonymous usage sync can be turned off with
`yolo settings sync=False`.

## Training a gate detector on simulator images

```bash
# 3000 labelled images from the four tracks (detect, segment and pose labels, shared images)
PYTHONPATH=python .venv/bin/python tools/make_gate_dataset.py --out datasets/gates --n 3000

.venv/bin/yolo pose train data=datasets/gates/pose/data.yaml model=yolo11n-pose.pt imgsz=640 epochs=40 device=mps
.venv/bin/yolo export model=runs/yolo/gates_pose/weights/best.pt format=onnx
```

Poses are sampled around the gates (mostly approaching one, with racing-like roll, pitch and
yaw); labels come from geometry, and a gate is labelled only where the depth image confirms its
frame is visible. Pose labels: box = outer frame, 4 keypoints = opening corners TL, TR, BR, BL
(`kpt_shape [4, 3]`, `flip_idx [1, 0, 3, 2]`).
