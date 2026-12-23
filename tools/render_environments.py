"""Render the four environment families with spectator lighting, directly from the CPU camera.

    PYTHONPATH=python python tools/render_environments.py --out previews/environments
"""
import argparse
import math
import shutil
from pathlib import Path

import cv2

import aerosim
from aerosim.driving.env import CityDrivingEnv
from aerosim.farm.env import FarmDroneEnv, FarmRobotEnv
from aerosim.farm.robot import quat_zyx


def views(width, height, cinematic=True):
    def view(sim, pos, yaw, pitch, fov, depth):
        return sim.render_view(pos, quat_zyx(0, 0, math.radians(yaw)), width, height, fov, pitch, depth,
                               cinematic=cinematic)["rgb"]

    sim = aerosim.Simulation()
    sim.load_scenario("scenarios/racing_aigp_vq.json")
    yield "racing", view(sim, [-46.5, -20.5, -2.15], 17, -3, 89, 120)
    sim.load_scenario("scenarios/general_open_world.json")
    sim.set_weather("clear", time_of_day_h=17.55, visibility_m=19000)
    yield "ridgeview", view(sim, [-880, 2080, -195], -115, -9, 83, 7500)

    city = CityDrivingEnv(cameras=(), lidar=False, randomize=False, n_cars=34, n_pedestrians=18)
    city.reset(seed=5, options={"weather": "rain"})
    city.sim.set_weather("rain", time_of_day_h=18.18, visibility_m=740)
    for i in range(71):
        city.step([0, 0.85 if i < 65 else 0.07])
        if i == 54:
            yield "street", city.render(width, height, view="front", cinematic=cinematic)
    yield "city", city.render(width, height, view="chase", cinematic=cinematic)
    city.reset(seed=3, options={"weather": "clear"})
    yield "daylight", city.render(width, height, view="chase", cinematic=cinematic)
    city.close()

    for task, seed, steps, hour in (("row", 4, 180, 12.0), ("orchard", 2, 75, 15.95)):
        farm = FarmRobotEnv(task=task, image_mode="none", lidar=False)
        farm.reset(seed=seed)
        farm.sim.set_weather("clear", time_of_day_h=hour, visibility_m=3500)
        for _ in range(steps):
            farm.step([0.45, 0.0])
        key = "rows" if task == "row" else "orchard"
        yield key, farm.robot.camera(width, height, cinematic=cinematic)["rgb"]
        if task == "orchard":
            farm.sim.set_weather("clear", time_of_day_h=16.9, visibility_m=2200)
            yield "farmstead", view(farm.sim, [40, 91, -23], -54, -6, 79, 650)
            farm.sim.set_weather("clear", time_of_day_h=17.35, visibility_m=3200)
            yield "farm", view(farm.sim, [-131, 67, -33], -34, -9, 77, 950)
        farm.close()

    drone = FarmDroneEnv(task="spray", image_mode="none")
    _, plan = drone.reset(seed=3)
    north, east, down = plan["waypoints"][0]
    drone.sim.teleport(0, [north + 15, east, down], yaw=0.0)
    yield "spray", drone.sim.camera(0, width=width, height=height, cinematic=cinematic)["rgb"]
    drone.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("previews/environments"))
    parser.add_argument("--width", type=int, default=1440)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--reference", action="store_true", help="Render only the reference sensor RGB")
    mode.add_argument("--compare", action="store_true", help="Render both modes and an offline comparison page")
    args = parser.parse_args()
    if not 64 <= args.width <= 8192:
        parser.error("Width must be between 64 and 8192")
    args.out.mkdir(exist_ok=True, parents=True)
    for cinematic in ([True, False] if args.compare else [not args.reference]):
        for name, rgb in views(args.width, round(args.width * 9 / 16), cinematic):
            path = args.out / (name + ("" if cinematic else "_reference") + ".png")
            if not cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
                raise OSError(f"Could not save {path}")
            print(path, flush=True)
    if args.compare:
        page = args.out / "index.html"
        shutil.copyfile(Path(__file__).with_name("environment_gallery.html"), page)
        print(page)


if __name__ == "__main__":
    main()
