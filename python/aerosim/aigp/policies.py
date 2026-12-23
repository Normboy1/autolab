"""Load your own racing policies: Stable-Baselines3 zips, ONNX, and PyTorch (torch.export .pt2,
a whole nn.Module saved with torch.save, or TorchScript where the installed torch still loads it).

    from aerosim.aigp.policies import load_policy
    pol = load_policy("runs/my_ppo")            # a directory, a model file or a config file
    a = pol.act(ctx)                            # ctx: PolicyContext (what the drone knows)
    kind, setpoint, thrust = pol.command(a, q)  # "attitude" quaternion or "ctbr" rates, thrust 0..1

A policy is described by a small config (JSON or YAML) next to the model, or passed
explicitly. Every key is optional; the defaults are the lab's own racer (tools/train_race.py):

    {
      "format": "sb3",                  # sb3 | onnx | torch | torchscript   (default: from the file)
      "model": "model.zip",             # path, relative to the config file
      "algo": "PPO",                    # sb3 only: PPO, SAC, TD3, A2C, DDPG, or sb3_contrib's
                                        #   RecurrentPPO / TQC / ...
      "normalize": "vecnormalize.pkl",  # VecNormalize pickle, {"mean": [...], "std": [...]}, or null
      "clip_obs": 10.0,
      "obs": "default",                 # or a list of features, e.g.
                                        #   [{"feature": "v_body", "scale": 0.1}, "gravity_body", ...]
      "frame_stack": 1,                 # stack this many past observations (oldest first)
      "action": {
        "mode": "attitude",             # attitude: roll, pitch, yaw offset, thrust
                                        # ctbr:     roll rate, pitch rate, yaw rate, thrust
                                        # quat:     w, x, y, z, thrust (absolute attitude)
        "max_tilt_deg": 40, "yaw_step_deg": 30,           # attitude scaling of [-1, 1]
        "max_rate_dps": [300, 300, 200],                  # ctbr scaling of [-1, 1]
        "thrust": "hover",              # hover: 0 = hover, 1 = full (the lab's)
                                        # signed: [-1, 1] -> [0, 1];   unit: already 0..1
        "hover": 0.29,
        "clip": true
      },
      "output": null                    # onnx: output name or index (default: first)
    }

Observation features (all body frame FRD unless "_world"; gate 1 is the next gate, gate 2 the
one after). Each is multiplied by its "scale" (default 1):

    v_body 3, v_world 3, gravity_body 3, gyro 3, quat 4, euler 3, position 3,
    gate1_rel_body 3, gate1_axis_body 3, gate2_rel_body 3, gate2_axis_body 3,
    gate1_rel_world 3, gate1_axis_world 3, gate2_rel_world 3, gate2_axis_world 3,
    gate1_dist 1, gate2_dist 1, last_action n, zeros:N N

The default observation is exactly `rl.build_obs` (25 values).
"""
import json
import math
import os
import pickle
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from . import rl

DEFAULT_OBS = [{"feature": "v_body", "scale": 0.1}, {"feature": "gravity_body"},
               {"feature": "gyro", "scale": 0.1},
               {"feature": "gate1_rel_body", "scale": 0.1}, {"feature": "gate1_axis_body"},
               {"feature": "gate2_rel_body", "scale": 0.1}, {"feature": "gate2_axis_body"},
               {"feature": "last_action"}]

DEFAULT_ACTION = {"mode": "attitude", "max_tilt_deg": math.degrees(rl.MAX_TILT),
                  "yaw_step_deg": math.degrees(rl.YAW_STEP),
                  "max_rate_dps": [math.degrees(rl.POLICY_RATE)] * 2 + [math.degrees(rl.POLICY_YAW_RATE)],
                  "thrust": "hover", "hover": rl.HOVER_THRUST, "clip": True}

CONFIG_NAMES = ("policy.json", "policy.yaml", "policy.yml")


@dataclass
class PolicyContext:
    """What the drone knows when it picks an action (world frame NED, attitude [w,x,y,z])."""
    q: np.ndarray
    p: np.ndarray
    v: np.ndarray
    gyro: np.ndarray
    gate_centers: np.ndarray
    gate_axes: np.ndarray
    k: int
    k2: int
    last_action: np.ndarray = field(default_factory=lambda: np.zeros(4))


def _euler(q):
    w, x, y, z = q
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    return np.array([roll, pitch, math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))])


def _feature(name, c, Rt, n_act):
    rel = {1: c.gate_centers[c.k] - c.p, 2: c.gate_centers[c.k2] - c.p}
    ax = {1: c.gate_axes[c.k], 2: c.gate_axes[c.k2]}
    if name.startswith("zeros:"):
        return np.zeros(int(name.split(":")[1]))
    table = {
        "v_body": lambda: Rt @ c.v, "v_world": lambda: np.asarray(c.v, float),
        "gravity_body": lambda: Rt @ np.array([0.0, 0.0, 1.0]), "gyro": lambda: np.asarray(c.gyro, float),
        "quat": lambda: np.asarray(c.q, float), "euler": lambda: _euler(c.q), "position": lambda: np.asarray(c.p, float),
        "gate1_rel_body": lambda: Rt @ rel[1], "gate1_axis_body": lambda: Rt @ ax[1],
        "gate2_rel_body": lambda: Rt @ rel[2], "gate2_axis_body": lambda: Rt @ ax[2],
        "gate1_rel_world": lambda: rel[1], "gate1_axis_world": lambda: ax[1],
        "gate2_rel_world": lambda: rel[2], "gate2_axis_world": lambda: ax[2],
        "gate1_dist": lambda: np.array([np.linalg.norm(rel[1])]), "gate2_dist": lambda: np.array([np.linalg.norm(rel[2])]),
        "last_action": lambda: np.resize(np.asarray(c.last_action, float), n_act),
    }
    if name not in table:
        raise ValueError(f"unknown observation feature {name!r}; known: {sorted(table)} and zeros:N")
    return table[name]()


def _read_config(path):
    with open(path) as f:
        if path.endswith((".yaml", ".yml")):
            import yaml
            return yaml.safe_load(f) or {}
        return json.load(f)


def _resolve(path_or_config):
    """-> (config dict, base directory)."""
    p = os.path.abspath(path_or_config)
    if os.path.isdir(p):
        for n in CONFIG_NAMES:
            if os.path.exists(os.path.join(p, n)):
                return _read_config(os.path.join(p, n)), p
        if os.path.exists(os.path.join(p, "model.zip")):           # the lab's layout
            cfg = {"format": "sb3", "model": "model.zip"}
            if os.path.exists(os.path.join(p, "vecnormalize.pkl")):
                cfg["normalize"] = "vecnormalize.pkl"
            return cfg, p
        models = [f for f in os.listdir(p) if f.endswith((".zip", ".onnx", ".pt2", ".pt", ".pth", ".ts", ".jit"))]
        if len(models) == 1:
            return {"model": models[0]}, p
        raise FileNotFoundError(f"{p}: no policy.json/yaml, model.zip or single model file")
    if p.endswith((".json", ".yaml", ".yml")):
        return _read_config(p), os.path.dirname(p)
    base, stem = os.path.dirname(p), os.path.splitext(os.path.basename(p))[0]
    for ext in (".json", ".yaml", ".yml"):                           # my_policy.onnx + my_policy.json
        side = os.path.join(base, stem + ext)
        if os.path.exists(side):
            cfg = _read_config(side)
            cfg.setdefault("model", os.path.basename(p))
            return cfg, base
    return {"model": os.path.basename(p)}, base


class LoadedPolicy:
    """A policy of any supported format plus its observation and action conventions."""

    def __init__(self, cfg, base="."):
        self.cfg = dict(cfg)
        self.base = base
        self.model_path = os.path.join(base, cfg["model"]) if "model" in cfg else None
        fmt = cfg.get("format")
        if fmt is None:
            ext = os.path.splitext(self.model_path or "")[1]
            fmt = {".zip": "sb3", ".onnx": "onnx", ".pt2": "torch", ".pt": "torch", ".pth": "torch",
                   ".ts": "torchscript", ".jit": "torchscript"}.get(ext)
            if fmt is None:
                raise ValueError(f"can't tell the policy format of {self.model_path!r}; set \"format\"")
        self.format = fmt
        self.action_cfg = {**DEFAULT_ACTION, **(cfg.get("action") or {})}
        self.mode = self.action_cfg["mode"]
        if self.mode not in ("attitude", "ctbr", "quat"):
            raise ValueError(f"action mode {self.mode!r}: use attitude, ctbr or quat")
        self.n_act = 5 if self.mode == "quat" else 4
        obs = cfg.get("obs", "default")
        self.obs_spec = [o if isinstance(o, dict) else {"feature": o}
                         for o in (DEFAULT_OBS if obs in (None, "default") else obs)]
        self.frame_stack = int(cfg.get("frame_stack", 1))
        self.clip_obs = float(cfg.get("clip_obs", 10.0))
        self.deterministic = bool(cfg.get("deterministic", True))
        self._load_model()
        self._load_normalizer(cfg.get("normalize"))
        self.reset()
        n = self.obs_dim
        if self.expected_obs_dim is not None and self.expected_obs_dim != n:
            raise ValueError(f"the model expects {self.expected_obs_dim} inputs but the observation config "
                             f"gives {n} ({self.frame_stack} x {n // self.frame_stack}); fix \"obs\" or \"frame_stack\"")

    # -- loading ----------------------------------------------------------------------
    def _load_model(self):
        self.expected_obs_dim = None
        self._state = None
        if self.format == "sb3":
            algo = self.cfg.get("algo", "PPO")
            import stable_baselines3 as sb3
            cls = getattr(sb3, algo, None)
            if cls is None:
                import sb3_contrib
                cls = getattr(sb3_contrib, algo)
            path = self.model_path[:-4] if self.model_path.endswith(".zip") else self.model_path
            self.model = cls.load(path, device="cpu")
            shp = self.model.observation_space.shape
            self.expected_obs_dim = int(np.prod(shp)) if shp else None
            self.recurrent = hasattr(self.model.policy, "lstm_actor")
        elif self.format == "onnx":
            import onnxruntime as ort
            self.sess = ort.InferenceSession(self.model_path, providers=["CPUExecutionProvider"])
            inp = self.sess.get_inputs()[0]
            self.in_name = inp.name
            last = inp.shape[-1]
            self.expected_obs_dim = int(last) if isinstance(last, int) else None
            outs = [o.name for o in self.sess.get_outputs()]
            sel = self.cfg.get("output")
            self.out_name = outs[sel] if isinstance(sel, int) else (sel or outs[0])
        elif self.format in ("torch", "torchscript"):
            import torch
            if self.model_path.endswith(".pt2"):                       # torch.export ExportedProgram
                self.net = torch.export.load(self.model_path).module()
            elif hasattr(torch.jit, "load") and self._is_torchscript():
                self.net = torch.jit.load(self.model_path, map_location="cpu").eval()
            elif self._is_torchscript():
                raise RuntimeError(f"{self.model_path} is TorchScript, which torch {torch.__version__} can no "
                                   "longer load: re-export it with torch.export (.pt2) or to ONNX")
            else:                                                     # torch.save(model): a whole nn.Module
                self.net = torch.load(self.model_path, map_location="cpu", weights_only=False)
                if isinstance(self.net, dict):
                    raise ValueError(f"{self.model_path} holds a state_dict, not a model: save the module "
                                     "(torch.save(model)), torch.export it (.pt2) or export to ONNX")
                self.net.eval()
        else:
            raise ValueError(f"unknown policy format {self.format!r}")

    def _is_torchscript(self):
        import zipfile
        try:
            with zipfile.ZipFile(self.model_path) as z:
                return any(n.endswith("constants.pkl") or "/code/" in n for n in z.namelist())
        except zipfile.BadZipFile:
            return False

    def _load_normalizer(self, norm):
        self.mean = self.std = None
        if norm is None:
            return
        if isinstance(norm, str):
            with open(os.path.join(self.base, norm), "rb") as f:
                vn = pickle.load(f)
            self.mean = np.asarray(vn.obs_rms.mean, float)
            self.std = np.sqrt(np.asarray(vn.obs_rms.var, float) + vn.epsilon)
            self.clip_obs = float(vn.clip_obs)
        else:
            self.mean = np.asarray(norm["mean"], float)
            self.std = np.asarray(norm["std"], float) if "std" in norm else np.sqrt(np.asarray(norm["var"], float) + 1e-8)

    # -- inference --------------------------------------------------------------------
    @property
    def obs_dim(self):
        one = sum(len(_feature(o["feature"], self._probe_ctx(), np.eye(3), self.n_act)) for o in self.obs_spec)
        return one * self.frame_stack

    def _probe_ctx(self):
        z = np.zeros(3)
        return PolicyContext(np.array([1.0, 0, 0, 0]), z, z, z, np.zeros((2, 3)), np.zeros((2, 3)), 0, 1,
                             np.zeros(self.n_act))

    def reset(self):
        self.last_action = np.zeros(self.n_act)
        self.history = deque(maxlen=self.frame_stack)
        self._state = None
        self._start = np.ones((1,), bool)

    def observe(self, ctx):
        """The model's input vector for this context (before normalisation)."""
        Rt = rl.quat_to_R(ctx.q).T
        one = np.concatenate([_feature(o["feature"], ctx, Rt, self.n_act) * float(o.get("scale", 1.0))
                              for o in self.obs_spec]).astype(np.float32)
        if not self.history:
            for _ in range(self.frame_stack):
                self.history.append(one)
        else:
            self.history.append(one)
        return np.concatenate(list(self.history))

    def _infer(self, x):
        if self.mean is not None:
            x = np.clip((x - self.mean) / self.std, -self.clip_obs, self.clip_obs)
        x = x.astype(np.float32)
        if self.format == "sb3":
            if getattr(self, "recurrent", False):
                a, self._state = self.model.predict(x, state=self._state, episode_start=self._start,
                                                    deterministic=self.deterministic)
                self._start = np.zeros((1,), bool)
                return np.asarray(a, float)
            a, _ = self.model.predict(x, deterministic=self.deterministic)
            return np.asarray(a, float)
        if self.format == "onnx":
            out = self.sess.run([self.out_name], {self.in_name: x[None]})[0]
            return np.asarray(out, float).reshape(-1)[: self.n_act]
        import torch
        with torch.no_grad():
            out = self.net(torch.from_numpy(x[None]))
        if isinstance(out, (tuple, list)):
            out = out[0]
        return out.numpy().astype(float).reshape(-1)[: self.n_act]

    def act(self, ctx):
        """Action in the policy's own convention (clipped to [-1, 1] if "clip")."""
        a = self._infer(self.observe(ctx))
        if self.action_cfg.get("clip", True):
            a = np.clip(a, -1.0, 1.0)
        self.last_action = a
        return a

    # -- action -> setpoint --------------------------------------------------------------
    def thrust(self, u):
        mode = self.action_cfg["thrust"]
        if mode == "hover":
            return rl.policy_thrust(u, self.action_cfg["hover"])
        if mode == "signed":
            return float(np.clip((u + 1.0) / 2.0, 0.0, 1.0))
        if mode == "unit":
            return float(np.clip(u, 0.0, 1.0))
        raise ValueError(f"thrust convention {mode!r}: use hover, signed or unit")

    def command(self, a, q_now):
        """-> ("attitude", quaternion [w,x,y,z], thrust) or ("ctbr", rates rad/s, thrust)."""
        ac = self.action_cfg
        if self.mode == "attitude":
            tilt, ystep = math.radians(ac["max_tilt_deg"]), math.radians(ac["yaw_step_deg"])
            q = rl.euler_to_quat(a[0] * tilt, a[1] * tilt, rl.yaw_of(q_now) + a[2] * ystep)
            return "attitude", q, self.thrust(a[3])
        if self.mode == "quat":
            q = np.asarray(a[:4], float)
            q = q / (np.linalg.norm(q) + 1e-9)
            return "attitude", (-q if q[0] < 0 else q), self.thrust(a[4])
        r = np.radians(np.asarray(ac["max_rate_dps"], float))
        return "ctbr", np.asarray(a[:3], float) * r, self.thrust(a[3])

    def env_action(self, a, q_now, env_control):
        """The same command as an AigpRaceEnv action (`env_control` = the env's control mode)."""
        kind, sp, thrust = self.command(a, q_now)
        if kind != ("attitude" if env_control == "attitude" else "ctbr"):
            raise ValueError(f"policy commands {kind} but the env runs {env_control}")
        if kind == "attitude":
            return np.concatenate([sp, [2.0 * thrust - 1.0]]).astype(np.float32)
        return np.array([sp[0] / rl.MAX_RATE, sp[1] / rl.MAX_RATE, sp[2] / rl.MAX_YAW_RATE,
                         2.0 * thrust - 1.0], np.float32)

    @property
    def env_control(self):
        return "ctbr" if self.mode == "ctbr" else "attitude"

    def describe(self):
        feats = ", ".join(f"{o['feature']}" + (f"x{o['scale']}" if o.get("scale", 1) != 1 else "") for o in self.obs_spec)
        return (f"{self.format} policy {os.path.relpath(self.model_path) if self.model_path else ''}\n"
                f"  inputs  {self.obs_dim} = {self.frame_stack} x [{feats}]"
                f"{'  (normalised)' if self.mean is not None else ''}\n"
                f"  outputs {self.n_act} -> {self.mode} ({self.action_cfg['thrust']} thrust)")


def load_policy(path_or_config, **overrides):
    """Load a policy from a directory, a model file (.zip .onnx .pt2 .pt) or a config (.json .yaml)."""
    cfg, base = _resolve(path_or_config)
    cfg.update(overrides)
    return LoadedPolicy(cfg, base)


def context_from_env(raw, last_action, laps=1, p=None, v=None):
    """PolicyContext from AigpRaceEnv's dict observation (privileged=("state",)).
    Pass p, v to use an estimate instead of the true state."""
    ps, gates = raw["priv_state"], raw["gates"]
    n = int(gates[:, 6].sum())
    k = int(np.argmax(raw["next_gate"]))
    k2 = rl.gate_after(k, n, laps)
    return PolicyContext(q=np.asarray(raw["attitude"], float),
                         p=np.asarray(ps[:3] if p is None else p, float), v=np.asarray(ps[3:6] if v is None else v, float),
                         gyro=np.asarray(raw["imu"][3:6], float), gate_centers=gates[:n, :3].astype(float),
                         gate_axes=gates[:n, 3:6].astype(float), k=k, k2=k2, last_action=last_action)
