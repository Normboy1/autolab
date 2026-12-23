"""Preview pictures of the farm world, rendered with the core's CPU camera (no Unreal needed).

    PYTHONPATH=python python tools/render_farm_previews.py --out previews/
"""
import argparse
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from aerosim.farm.env import FarmDroneEnv, FarmRobotEnv  # noqa: E402
from aerosim.farm.robot import quat_zyx  # noqa: E402

BG, FG, DIM = "#0b0d12", "#d6dbe3", "#7d8696"
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": "#12151c", "text.color": FG, "axes.titlecolor": FG,
                     "axes.labelcolor": FG, "xtick.color": DIM, "ytick.color": DIM, "font.family": "DejaVu Sans",
                     "axes.titleweight": "bold"})
FOOT = "AeroSim Lab   /   CPU spectator camera   /   Visual geometry follows the simulated field layout"


def overview(out):
    env = FarmRobotEnv(task="row", image_mode="none", lidar=False, seed=0)
    v = env.sim.render_view([-175.0, 95.0, -75.0], quat_zyx(0.0, 0.0, math.radians(-38)), 1600, 900, 75.0, -24.0, 900.0, cinematic=True)
    fig = plt.figure(figsize=(16, 9.4))
    ax = fig.add_axes([0, 0.04, 1, 0.88])
    ax.imshow(v["rgb"])
    ax.axis("off")
    fig.text(0.02, 0.96, "Farm world: 600 x 600 m, corn and soybeans in 30-inch rows, apple-style orchard, farmstead",
             fontsize=17, weight="bold")
    fig.text(0.02, 0.93, "Corn 2.2 m with a closed canopy, soybeans 0.7 m with weeds between rows, 8 x 14 orchard at "
             "5.5 x 3.5 m, rocks in lanes, fence, utility poles, woodlots on rolling ground", color=DIM, fontsize=11)
    fig.text(0.5, 0.01, FOOT, ha="center", color=DIM, fontsize=9)
    fig.savefig(out, dpi=100, facecolor=BG)
    plt.close(fig)


def robot_sensors(out):
    env = FarmRobotEnv(task="row", privileged=("state", "depth"), image_size=(640, 480), seed=0)
    obs, info = env.reset(seed=4)
    for _ in range(240):                     # about 10 m: well inside the field, under the canopy
        obs, *_ = env.step(np.array([0.5, 0.0], np.float32))
    rng, ang = env.robot.lidar()
    orch = FarmRobotEnv(task="orchard", image_size=(640, 480), seed=0)
    o2, _ = orch.reset(seed=2)
    for _ in range(30):
        o2, *_ = orch.step(np.array([0.4, 0.0], np.float32))
    fig = plt.figure(figsize=(16, 10.5))
    a = fig.add_subplot(2, 2, 1)
    a.imshow(obs["image"]); a.axis("off")
    a.set_title("Under-canopy robot, corn lane: RGB camera (0.30 m up)")
    a = fig.add_subplot(2, 2, 2)
    a.imshow(np.clip(obs["priv_depth"], 0, 15), cmap="magma_r"); a.axis("off")
    a.set_title("Depth (training only), 0-15 m")
    a = fig.add_subplot(2, 2, 3, projection="polar")
    a.set_facecolor("#12151c")
    a.plot(ang, rng, ".", ms=2, color="#3ddc84")
    a.set_theta_zero_location("N"); a.set_theta_direction(-1); a.set_rlim(0, 6)
    a.set_title(f"2D lidar, 270 deg at 0.5 deg: stalk rows {rng[np.abs(np.degrees(ang) - 90) < 2].mean():.2f} m "
                f"and {rng[np.abs(np.degrees(ang) + 90) < 2].mean():.2f} m to each side", fontsize=10)
    a = fig.add_subplot(2, 2, 4)
    a.imshow(o2["image"]); a.axis("off")
    a.set_title("Utility robot, orchard alley: RGB camera (1.05 m up, tilted down 12 deg)")
    fig.suptitle(f"Ground robot sensors. GNSS here: {'RTK fixed' if obs['gnss_quality'][0] == 2 else 'float' if obs['gnss_quality'][0] == 1 else 'lost'} "
                 "under the corn canopy; wheel encoders read more than the true speed on soft soil",
                 fontsize=14, weight="bold")
    fig.text(0.5, 0.01, "AeroSim Lab   /   Reference RGB, depth and lidar use the original crop boxes",
             ha="center", color=DIM, fontsize=9)
    fig.savefig(out, dpi=100, bbox_inches="tight", facecolor=BG)
    plt.close(fig)


def drones(out):
    env = FarmDroneEnv(task="spray", image_mode="none", privileged=("state",), seed=0)
    obs, info = env.reset(seed=3)
    for k in range(320):
        obs, r, te, tr, inf = env.step(np.array([0, 0, 0, 0.6 if k < 120 else 0.22, 1.0], np.float32))
    env.sim.teleport(0, [info["waypoints"][0][0] + 15, info["waypoints"][0][1], info["waypoints"][0][2]], yaw=0.0)
    env.sim.step(1)
    v1 = env.sim.camera(0, width=640, height=480, cinematic=True)
    sc = FarmDroneEnv(task="scout", seed=0)
    o2, i2 = sc.reset(seed=5)
    sc.sim.teleport(0, [i2["waypoints"][0][0] + 10, i2["waypoints"][0][1], i2["waypoints"][0][2] - 20], yaw=0.0)
    sc.sim.step(1)
    v2 = sc.sim.camera(0, width=640, height=480, uptilt_deg=-60, cinematic=True)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.4))
    axes[0].imshow(v1["rgb"]); axes[0].axis("off")
    axes[0].set_title(f"20 L spray drone {abs(info['waypoints'][0][2]) - 14.2:.1f} m over the corn, flying the rows "
                      f"(tank {inf['tank_l']:.1f} L)", fontsize=11)
    axes[1].imshow(v2["rgb"]); axes[1].axis("off")
    axes[1].set_title("Scouting quadcopter, camera 60 deg down, about 26 m over the field", fontsize=11)
    fig.suptitle("Farm drones: same CTBR interface as the racing drone", fontsize=14, weight="bold")
    fig.text(0.5, 0.01, FOOT, ha="center", color=DIM, fontsize=9)
    fig.savefig(out, dpi=100, bbox_inches="tight", facecolor=BG)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="previews")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    overview(os.path.join(a.out, "15_farm_overview.png"))
    robot_sensors(os.path.join(a.out, "16_farm_robot_sensors.png"))
    drones(os.path.join(a.out, "17_farm_drones.png"))


if __name__ == "__main__":
    main()
