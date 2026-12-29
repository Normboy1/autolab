"""EngineAI's T800 humanoid (about 85 kg, 25 joints) in MuJoCo, from the maker's own model (BSD 3-Clause).

The model is fetched once with git, pinned to one version, into runs/humanoid/. Motor gains, action sizes and the
standing pose are the maker's published training values (engineai_rl_lab, tracking/robots/t800.py).
"""
import os
import subprocess

import mujoco
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(ROOT, "runs", "humanoid")
REPO = "https://github.com/engineai-robotics/engineai_robotics_native_sdk.git"
VERSION = "6065bb219e3c15cbf93ab240fcfd737d6f007816"
FOLDER = "/assets/resource/robot/t800/"
XML = os.path.join(RUNS, "t800", FOLDER[1:], "xml", "serial_t800.xml")

# per joint of one leg, waist, one arm, head: stiffness, damping, standing angle (left side), action size
LEG = [(180, 5, -0.06, 0.5), (100, 3, 0, 0.2), (100, 3, 0, 0.2), (180, 5, 0.12, 0.5), (40, 2, -0.06, 0.5), (40, 2, 0, 0.2)]
WAIST = [(100, 3, 0, 0.2)]
ARM = [(50, 0.3, 0, 0.2), (50, 0.3, 0.15, 0.2), (50, 0.3, 0, 0.05), (50, 0.3, -0.25, 0.2), (50, 0.3, 0, 0.05)]
HEAD = [(50, 0.3, 0, 0.2), (50, 0.3, 0, 0.2)]
TABLE = np.array(LEG + LEG + WAIST + ARM + ARM + HEAD, float)
TABLE[19, 2] *= -1                                          # the right shoulder rolls the other way
KP, KD, STAND, SCALE = TABLE.T
MOVED = np.array([*range(12), 12, 13, 18])                  # what the network moves: legs, waist, shoulder swing
JOINTS = len(TABLE)

# left and right swapped, as if seen in a mirror: joint order, and the sign of joints that turn or roll
MIRROR = np.array([*range(6, 12), *range(6), 12, *range(18, 23), *range(13, 18), 23, 24])
SIGN = np.array([1, -1, -1, 1, 1, -1] * 2 + [-1] + [1, -1, -1, 1, -1] * 2 + [1, -1], float)


def fetch():
    if os.path.exists(XML):
        return
    d = os.path.join(RUNS, "t800")
    os.makedirs(d, exist_ok=True)
    print("fetching the T800 model (100 MB, once)", flush=True)

    def git(*a):
        subprocess.run(["git", "-C", d, *a], check=True)
    if not os.path.exists(os.path.join(d, ".git")):
        git("init", "-q")
        git("remote", "add", "origin", REPO)
    git("sparse-checkout", "set", "--no-cone", "/LICENSE.txt", FOLDER + "xml/", FOLDER + "texture/", FOLDER + "meshes/*.obj")
    git("fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", VERSION)
    git("-c", "advice.detachedHead=false", "checkout", "-q", "FETCH_HEAD")


def groups(body):
    """The fast model's contacts (MuJoCo's type and affinity bits): feet on the floor, one leg against the other,
    forearms against hips. Leaving out the last two taught a walk whose legs passed through each other."""
    left, hip = body.endswith("_L"), body.startswith("LINK_HIP")
    if body.startswith(("LINK_ELBOW", "LINK_WRIST")):
        return 8, 0
    if hip or body.startswith(("LINK_KNEE", "LINK_FOOT")):
        return (2, 4) if left and not hip else (4, 2) if not hip else (2, 4 | 8) if left else (4, 2 | 8)
    return 0, 0


def build(full=False, grip=1.0, load=0.0, strength=1.0, dt=0.005):
    """full: the maker's meshes, and every limb can hit every other. Otherwise only the contacts in groups(), which is fast.
    load: extra kg on the torso. strength: how strongly the motors answer, 1 = as specified."""
    fetch()
    spec = mujoco.MjSpec.from_file(XML)
    spec.option.timestep = dt
    if not full:
        for g in list(spec.geoms):
            if g.type == mujoco.mjtGeom.mjGEOM_MESH:
                spec.delete(g)
        for things in (spec.meshes, spec.materials, spec.textures):
            for x in list(things):
                spec.delete(x)
        spec.option.iterations, spec.option.ls_iterations, spec.option.tolerance = 6, 10, 1e-8
    feet = [spec.body(f"LINK_FOOT_{s}") for s in "LR"]
    for b in spec.bodies:
        for g in b.geoms:
            if g.type == mujoco.mjtGeom.mjGEOM_MESH:
                continue
            on_foot = b.name.startswith("LINK_FOOT")
            if on_foot:
                g.friction[0] = grip
            if not full:
                g.contype, g.conaffinity = groups(b.name)
    if not full:
        for name in ("LINK_FOOT_L", "LINK_FOOT_R"):
            for g in spec.body(name).geoms:
                g.conaffinity |= 1
    floor = spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], contype=1, conaffinity=int(full))
    floor.friction[0] = grip
    if full:
        floor.rgba = [0.22, 0.25, 0.30, 1]
    torso = spec.body("LINK_WAIST_YAW")
    if load:
        torso.mass += load
    for f, s in zip(feet, "LR"):
        f.add_site(name=f"sole_{s}", pos=[0.03, 0, -0.064])
        f.add_site(name=f"touch_{s}", pos=[0.03, 0, -0.06], type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.2, 0.1, 0.05], group=5)
    for x in list(spec.sensors):
        spec.delete(x)
    S = mujoco.mjtSensor
    for s in "LR":
        spec.add_sensor(name=f"height_{s}", type=S.mjSENS_FRAMEPOS, objtype=mujoco.mjtObj.mjOBJ_SITE, objname=f"sole_{s}")
        spec.add_sensor(name=f"speed_{s}", type=S.mjSENS_FRAMELINVEL, objtype=mujoco.mjtObj.mjOBJ_SITE, objname=f"sole_{s}")
        spec.add_sensor(name=f"force_{s}", type=S.mjSENS_TOUCH, objtype=mujoco.mjtObj.mjOBJ_SITE, objname=f"touch_{s}")
    for a, kp, kd in zip(spec.actuators, KP * strength, KD * strength):      # torque = kp (target - angle) - kd speed
        limit = a.ctrlrange.copy()
        a.gaintype, a.biastype = mujoco.mjtGain.mjGAIN_FIXED, mujoco.mjtBias.mjBIAS_AFFINE
        a.gainprm[0], a.biasprm[1], a.biasprm[2] = kp, -kp, -kd
        a.ctrllimited, a.forcelimited, a.forcerange = 0, 1, limit
    return spec.compile()


def standing(m):
    """The state with the standing pose, soles on the floor."""
    d = mujoco.MjData(m)
    d.qpos[:3], d.qpos[3:7], d.qpos[7:] = (0, 0, 1.2), (1, 0, 0, 0), STAND
    mujoco.mj_forward(m, d)
    d.qpos[2] -= min(d.site(f"sole_{s}").xpos[2] for s in "LR") - 0.001
    return d.qpos.copy()


if __name__ == "__main__":
    fetch()
    print("robot:", XML)
