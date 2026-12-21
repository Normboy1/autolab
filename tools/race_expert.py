"""A privileged expert for the race env: true state in, policy-space attitude action out.

Used as the teacher for behaviour cloning / DAgger (`train_race.py bc`): PPO from scratch learned
to pass 4-7 gates on VQ2 but kept flying straight past gates that need a turn (gate_09 after
gate_08), so the network is first taught to fly the course and PPO then only has to speed it up.

Guidance: before a gate, aim at a point on the gate's axis in front of it, closer as the gate
nears, so the path curves into line with the opening; within half a metre, aim through it. The
desired velocity points there at `speed` (slower before a sharp turn); a P loop on velocity gives
the desired acceleration, which becomes thrust direction (roll, pitch at the commanded heading)
and thrust magnitude.
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "python"))
from aerosim.aigp.rl import HOVER_THRUST, MAX_TILT, YAW_STEP, gate_after, yaw_of

G = 9.81
MAX_ACCEL = G / HOVER_THRUST        # thrust 1.0 (thrust is linear in the command, hover = 0.29)


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _thrust_action(t):
    t = float(np.clip(t, 0.0, 1.0))
    return (t - HOVER_THRUST) / (1 - HOVER_THRUST) if t >= HOVER_THRUST else t / HOVER_THRUST - 1.0


def expert_action(o, laps=1, speed=9.0, kv=4.0, max_tilt=math.radians(38.0), kp=2.0, kp_min=0.8):
    """Dict observation of AigpRaceEnv(privileged=('state',)) -> 4-vector policy action."""
    ps, gates = o["priv_state"], o["gates"]
    p, v = np.asarray(ps[:3], float), np.asarray(ps[3:6], float)
    n = int(gates[:, 6].sum())
    k = int(np.argmax(o["next_gate"]))
    c, ax = gates[k, :3].astype(float), gates[k, 3:6].astype(float)
    k2 = gate_after(k, n, laps)
    c2 = gates[k2, :3].astype(float) if k2 is not None and k2 >= 0 else c + 5 * ax

    along = float((p - c) @ ax)
    # slow down before a sharp turn: the more the next leg bends away from this gate's axis
    nxt = c2 - c
    bend = float(ax @ nxt / max(np.linalg.norm(nxt), 1e-6))     # 1 straight on, -1 hairpin
    v_des = speed * (0.55 + 0.45 * max(0.0, bend)) if -along < 8.0 else speed

    if along < 0.3:
        # one continuous law: along the gate axis at s, plus a pull onto the axis line whose
        # gain falls with distance (like aiming at a point ~0.6 L out in front of the gate) and
        # holding back forward speed while the offset is large for the room left (the start
        # gate's centre is 2 m above a drone sitting 3 m in front of it)
        L = -along
        perp = (p - c) - along * ax
        e = float(np.linalg.norm(perp))
        kp_eff = float(np.clip(v_des / (0.6 * L + 0.5), kp_min, kp))
        vp = -kp_eff * perp
        npp = float(np.linalg.norm(vp))
        if npp > v_des:
            vp *= v_des / npp
        vp[2] = float(np.clip(vp[2], -2.5, 2.5))   # climb/descend gently: no overshoot onto a bar
        room = max(0.6, 0.35 * L)
        s = v_des * float(np.clip(1.0 - max(0.0, e - 0.2) / room, 0.15, 1.0))
        if abs(perp[2]) > 0.25 and float(np.linalg.norm(v[:2])) < 3.0 and L < 6.0:
            s = min(s, 0.8)                        # take-off: get to the gate's height first
        vd = s * ax + vp
    else:
        d = c + ax * 3.0 - p                    # just through: carry on along the axis
        vd = v_des * d / max(float(np.linalg.norm(d)), 1e-6)

    a = kv * (vd - v)
    a[2] = float(np.clip(a[2], -8.0, 8.0))
    ah = a[:2]
    amax = G * math.tan(max_tilt)
    nh = float(np.linalg.norm(ah))
    if nh > amax:
        a[:2] *= amax / nh
    f = a - np.array([0.0, 0.0, G])          # specific force (NED): points up, i.e. -z
    T = float(np.linalg.norm(f))
    zb = -f / max(T, 1e-6)                    # body z (FRD: down)

    q = np.asarray(o["attitude"], float)
    psi = yaw_of(q)
    to_gate = c - p                           # nose (camera) on the next gate, its axis when close
    psi_d = math.atan2(to_gate[1], to_gate[0]) if -along > 1.5 else math.atan2(ax[1], ax[0])
    a_yaw = float(np.clip(_wrap(psi_d - psi) / YAW_STEP, -1, 1))
    psi_s = psi + a_yaw * YAW_STEP
    cs, sn = math.cos(psi_s), math.sin(psi_s)
    zr = np.array([cs * zb[0] + sn * zb[1], -sn * zb[0] + cs * zb[1], zb[2]])
    roll = math.asin(float(np.clip(-zr[1], -1, 1)))
    pitch = math.atan2(zr[0], zr[2])
    return np.array([np.clip(roll / MAX_TILT, -1, 1), np.clip(pitch / MAX_TILT, -1, 1), a_yaw,
                     np.clip(_thrust_action(T / MAX_ACCEL), -1, 1)], np.float32)


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from train_race import make_env
    speed = float(sys.argv[1]) if len(sys.argv) > 1 else 9.0
    for seed in range(6):
        env = make_env("vq2", seed, randomize=seed > 0, noise=seed > 0)()
        o, _ = env.reset(seed=seed)
        laps = env.env.track.get("laps", 1)
        while True:
            o, r, term, trunc, info = env.step(expert_action(env.raw, laps, speed))
            if term or trunc:
                break
        rs = info["race"]
        print(seed, "finished" if rs["finished"] else (rs["dnf_reason"] or ("stalled" if info.get("stalled") else "?")),
              "gates", rs["gates_passed"], "time", round(rs["race_time"], 2), "vmax", round(rs["max_speed"], 1))
