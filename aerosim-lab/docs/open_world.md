# Open world

The [Ridgeview lake circuit](autonomy_lab.md#ridgeview-circuit) connects a Python
guidance adapter to the fixed-wing simulator. Its 3D replay includes a moving
map, terrain clearance and an exportable flight log.

`scenarios/general_open_world.json` puts the general (aerospace) mode in a 6 x 6 km
valley, `arenas/open_world.json`, so multirotors and the fixed wing can fly long
missions over real relief:

- **Terrain:** rolling hills, a 400 m peak with rock on its steep faces, an eastern
  ridge, two lakes and a few natural ponds, forest (with a canopy you can crash
  into), patchwork farm fields, a quarry.
- **Sites:** a grass airfield with a 900 m runway, hangars and a tower; a town of
  about 280 buildings on a street grid with a clock tower, a water tower and a
  helipad on the square; 14 farms; six wind turbines in clearings on the ridge; a
  120 m radio mast; a power line along the airfield road; landing pads at the lake,
  on Radio Hill and by the wind farm.
- **Roads:** the airfield road, a highway from the south, the lake road, a mountain
  road, the quarry road and a track up the ridge. They cut level shelves through the
  hills, so their grade stays gentle.

Everything is generated from a seed, so the world is identical on every machine and
in every front-end. Change the seed or any value in `arenas/open_world.json` for a
new valley.

## How the core uses the terrain

`aerosim::Terrain` (`core/include/aerosim/terrain.hpp`) is a heightfield on a 10 m
grid with bilinear interpolation, a surface type per cell and a tree-canopy height.

| What | Behaviour |
|---|---|
| Ground contact | Vehicles land, sit and take off on the terrain, also on slopes. Parked vehicles in a scenario are placed on the ground. |
| Water | Touching a lake or pond is a crash ("ditched in water"). |
| Trees | Flying below the canopy of a forest is a crash ("flew into the trees"). |
| Buildings and masts | Boxes standing on the terrain; touching one is a crash, as before. |
| Camera | The CPU camera ray-marches the terrain: colour by surface, depth, and segmentation ids -1 ground, -3 trees, -4 water, -2 sky, object id for everything else. |
| Height above ground | `agl` in every telemetry frame, `sim.height_above_ground(i)` in Python. GPS and the barometer report altitude above sea level as before (`geo.alt` is the datum's altitude). |

Flat scenarios (the racing arena, the original airfield) have no terrain and behave
exactly as before.

## Missions

A vehicle in a scenario can carry a mission:

```json
"mission": {"altitude": "agl", "min_agl": 70, "speed": 25, "loop": true,
            "waypoints": [[400, -900, 120], [1500, 300, 140]]}
```

Waypoints are `[north, east, altitude]`. With `"altitude": "agl"` the altitude is
above the ground (or treetops) under the waypoint, otherwise above the datum.
`min_agl` turns on terrain following: the pilot looks ahead along its path and
climbs early for hills, trees and buildings' ground, then lets the commanded
altitude come down slowly. A multirotor mission that ends with altitude 0 lands
there at no more than 1.5 m/s.

`WaypointPilot` flies missions for both vehicle types (course, altitude and airspeed
for fixed wing; velocity guidance for multirotors):

```bash
aerosim-headless --scenario scenarios/general_open_world.json --autopilot mission --duration 900
```

```python
sim.load_scenario("scenarios/general_open_world.json")
pilots = [aerosim.WaypointPilot.from_mission(sim, i) for i in range(sim.num_vehicles)]
while True:
    for i, p in enumerate(pilots):
        p.update(sim, i)
    sim.step(10)
```

The scenario has three: a patrol aircraft on a 13 km loop at 110 to 200 m above
the ground, a delivery drone that flies the road from the airfield to the town
square and lands on the helipad, and a survey drone that circles the lake shore.

## Python

```python
sim.has_terrain, sim.terrain_info()              # size, height range, site heights
sim.terrain_height(n, e, "surface")              # or "contact" (ground / water) or "ground" (lake bed)
sim.terrain_surface(n, e)                        # "grass", "field", "forest", "water", "road", "town" ...
g = sim.terrain_grid(step=2)                     # numpy: north, east, ground, canopy, surface, variant
sim.teleport(0, [n, e, -alt], yaw=0.0)           # episode resets, camera shots
sim.camera(0, width=320, height=240, max_depth=2000)
```

`tools/render_open_world.py` draws the map, a vista and onboard camera frames.

## Your own drone

Fly and train your own airframe here: describe it with a spec sheet, thrust-stand data, a
URDF or a vehicle file (`tools/my_drone.py build ...`), then
`OpenWorldNavEnv(vehicle=...)`, `aerosim.openworld.MissionEnv(vehicle=...)` or
`tools/train_open_world.py dagger | ppo | eval | video --vehicle ...`. See
[custom_drones.md](custom_drones.md).

## Unreal

Pick **Open world** in the mode selector, or press F2. See `docs/unreal.md`.

## Limits

- The terrain is a 6 x 6 km tile; beyond its edge the outermost heights continue.
- Trees are a canopy surface, not individual trunks, and power-line wires are not
  modelled (the poles are).
- Wind does not yet follow the terrain (no ridge lift or valley channelling).
