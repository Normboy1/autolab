"""Generate the farm world: data/arenas/farm.json (terrain + objects) and data/farm/farm_layout.json.

    python tools/farm_world.py

A 600 x 600 m farm on gently rolling ground:
  corn      80 x 40 m block, 30-inch (0.76 m) rows running north, 2.2 m tall, closed canopy
  soybeans  60 x 30 m block, 0.76 m rows, 0.7 m tall, weeds in the inter-rows
  orchard   8 rows x 14 apple-style trees, 5.5 m between rows, 3.5 m in the row
  farmstead barn, machine shed, two grain bins, house, parked tractor and sprayer, hay bales
  hazards   field rocks, fence posts, utility poles along the farm road, woodlots

Real-world numbers (row spacing, crop heights, orchard spacing) are typical US
Midwest / tree-fruit values; the layout itself is invented. Each object is a box:
rows and trees are blocky, not plant-shaped (see docs/farm.md).
"""
import json
import math
import os
import random

ROOT = os.path.join(os.path.dirname(__file__), "..", "data")

# field sites: name -> (center north, east), size (north, east), height (m above datum), surface
SITES = {
    "corn": ((-70.0, -60.0), (80.0, 40.0), 12.0, "soil"),
    "soy": ((-70.0, 30.0), (60.0, 30.0), 12.0, "soil"),
    "orchard": ((60.0, -60.0), (90.0, 52.0), 14.0, "grass"),
    "farmstead": ((70.0, 50.0), (70.0, 60.0), 13.0, "paved"),
}
CORN_GREEN = [0.20, 0.42, 0.12]
CORN_LEAF = [0.24, 0.50, 0.15]
SOY_GREEN = [0.27, 0.52, 0.16]
WEED = [0.42, 0.62, 0.20]
TRUNK = [0.30, 0.22, 0.14]
CANOPY = [0.18, 0.40, 0.14]


_JITTER = random.Random(7)


def box(name, group, n, e, h_ground, size, color, z_base=0.0, collidable=True, yaw=0.0, kind="box"):
    """A box standing on ground at height h_ground (m above datum), bottom z_base above it."""
    zc = -(h_ground + z_base + size[2] / 2.0)
    j = _JITTER.uniform(0.88, 1.12)                 # no two plants quite the same shade
    color = [round(min(1.0, c * j), 4) for c in color]
    return {"name": name, "group": group, "kind": kind, "position": [round(n, 3), round(e, 3), round(zc, 3)],
            "size": [round(s, 3) for s in size], "color": color, "collidable": collidable, "yaw_deg": round(yaw, 2)}


def crop_rows(name, center, size, h, spacing, height, stalk_w, color, leaf=None, gaps=(1, 3), rng=None):
    """Rows run north. Each row is split into stand segments with a few missing-plant gaps."""
    objs, lanes, rows = [], [], []
    (cn, ce), (ln, le) = center, size
    n_rows = int(le / spacing)
    e0 = ce - (n_rows - 1) * spacing / 2.0
    n_start, n_end = cn - ln / 2.0, cn + ln / 2.0
    for r in range(n_rows):
        e = e0 + r * spacing
        rows.append(e)
        cuts = sorted(rng.uniform(n_start + 3, n_end - 3) for _ in range(rng.randint(*gaps)))
        segs, a = [], n_start
        for c in cuts:
            g = rng.uniform(0.4, 1.6)
            segs.append((a, c - g / 2))
            a = c + g / 2
        segs.append((a, n_end))
        for k, (a, b) in enumerate(segs):
            if b - a < 0.3:
                continue
            objs.append(box(f"{name}_row{r:02d}_{k}", f"farm/{name}/rows", (a + b) / 2, e, h, (b - a, stalk_w, height),
                            color, kind="crop"))
        if leaf is not None:   # leaves fill the space between rows above the robot's height: not collidable
            lw, lz = leaf
            objs.append(box(f"{name}_leaves{r:02d}", f"farm/{name}/canopy", cn, e, h, (ln, lw, height - lz), CORN_LEAF,
                            z_base=lz, collidable=False, kind="crop_canopy"))
        if r < n_rows - 1:
            lanes.append({"east": e + spacing / 2.0, "north_start": n_start, "north_end": n_end})
    return objs, lanes, rows


def main():
    rng = random.Random(42)
    objs = []
    layout = {"name": "AeroSim Lab demo farm", "ground_height": {k: v[2] for k, v in SITES.items()}}

    # ---------------------------------------------------------------- corn: under-canopy lanes
    (c, s, h, _) = SITES["corn"]
    o, lanes, rows = crop_rows("corn", c, s, h, 0.76, 2.2, 0.22, CORN_GREEN, leaf=(0.62, 0.9), rng=rng)
    objs += o
    layout["corn"] = {"center": c, "size": s, "ground": h, "row_spacing": 0.76, "crop_height": 2.2,
                      "stalk_band": 0.22, "lanes": lanes, "rows_east": rows}

    # ---------------------------------------------------------------- soybeans + weeds
    (c, s, h, _) = SITES["soy"]
    o, lanes, rows = crop_rows("soy", c, s, h, 0.76, 0.7, 0.36, SOY_GREEN, gaps=(0, 2), rng=rng)
    objs += o
    weeds = []
    for k in range(90):
        lane = rng.choice(lanes)
        n = rng.uniform(lane["north_start"] + 1, lane["north_end"] - 1)
        e = lane["east"] + rng.uniform(-0.12, 0.12)
        sz = rng.uniform(0.08, 0.2)
        weeds.append([round(n, 3), round(e, 3), round(sz, 3)])
        objs.append(box(f"weed_{k:03d}", "farm/soy/weeds", n, e, h, (sz, sz, sz * 1.2), WEED, collidable=False,
                        kind="weed"))
    layout["soy"] = {"center": c, "size": s, "ground": h, "row_spacing": 0.76, "crop_height": 0.7,
                     "stalk_band": 0.36, "lanes": lanes, "rows_east": rows, "weeds": weeds}

    # ---------------------------------------------------------------- orchard
    (c, s, h, _) = SITES["orchard"]
    trees, alleys = [], []
    n_rows, n_trees, row_sp, tree_sp = 8, 14, 5.5, 3.5
    e0 = c[1] - (n_rows - 1) * row_sp / 2
    n0 = c[0] - (n_trees - 1) * tree_sp / 2
    for r in range(n_rows):
        e = e0 + r * row_sp
        for t in range(n_trees):
            if rng.random() < 0.05:           # a missing tree now and then
                continue
            n = n0 + t * tree_sp + rng.uniform(-0.1, 0.1)
            ee = e + rng.uniform(-0.1, 0.1)
            cw = rng.uniform(2.0, 2.8)
            trees.append([round(n, 3), round(ee, 3)])
            objs.append(box(f"tree_r{r}_t{t:02d}_trunk", "farm/orchard/trunks", n, ee, h, (0.22, 0.22, 0.9), TRUNK,
                            kind="trunk"))
            objs.append(box(f"tree_r{r}_t{t:02d}_canopy", "farm/orchard/canopy", n, ee, h, (cw, cw, 2.6), CANOPY,
                            z_base=0.9, yaw=rng.uniform(0, 90), kind="canopy"))
        if r < n_rows - 1:
            alleys.append({"east": e + row_sp / 2, "north_start": n0 - 3, "north_end": n0 + (n_trees - 1) * tree_sp + 3})
    layout["orchard"] = {"center": c, "ground": h, "row_spacing": row_sp, "tree_spacing": tree_sp, "trees": trees,
                         "alleys": alleys}

    # ---------------------------------------------------------------- farmstead and machinery
    (c, s, h, _) = SITES["farmstead"]
    cn, ce = c
    objs.append(box("barn", "farm/farmstead", cn + 15, ce - 12, h, (24, 14, 9), [0.55, 0.16, 0.12]))
    objs.append(box("machine_shed", "farm/farmstead", cn - 12, ce - 14, h, (18, 26, 6), [0.62, 0.64, 0.66]))
    objs.append(box("house", "farm/farmstead", cn + 18, ce + 18, h, (12, 10, 7), [0.88, 0.86, 0.80]))
    for k, de in enumerate((6, 14)):
        objs.append(box(f"grain_bin_{k}", "farm/farmstead", cn - 2, ce + de, h, (7, 7, 11), [0.74, 0.75, 0.77]))
    objs.append(box("tractor_body", "farm/machinery", cn - 2, ce - 2, h, (4.4, 2.4, 2.0), [0.10, 0.45, 0.18],
                    z_base=0.6, yaw=20))
    objs.append(box("tractor_cab", "farm/machinery", cn - 2.8, ce - 2.3, h, (1.6, 1.6, 1.4), [0.12, 0.14, 0.16],
                    z_base=2.6, yaw=20))
    objs.append(box("sprayer", "farm/machinery", cn + 6, ce + 2, h, (6.5, 3.0, 3.0), [0.85, 0.65, 0.10], z_base=0.4))
    for k in range(10):
        objs.append(box(f"hay_bale_{k}", "farm/farmstead", cn - 20 + (k % 5) * 1.7, ce + 22 + (k // 5) * 1.7, h,
                        (1.5, 1.5, 1.5), [0.82, 0.72, 0.42], z_base=0.0 if k < 10 else 1.5))
    layout["farmstead"] = {"center": c, "ground": h}

    # ---------------------------------------------------------------- hazards
    rocks = []
    for name in ("corn", "soy"):
        (fc, fs, fh, _) = SITES[name]
        for k in range(8):
            lanes = layout[name]["lanes"]
            lane = rng.choice(lanes)
            n = rng.uniform(lane["north_start"] + 4, lane["north_end"] - 4)
            sz = rng.uniform(0.18, 0.35)
            rocks.append([name, round(n, 3), round(lane["east"], 3), round(sz, 3)])
            objs.append(box(f"rock_{name}_{k}", "farm/hazards", n, lane["east"], fh, (sz, sz, sz * 0.7),
                            [0.45, 0.43, 0.40], z_base=-0.05 * sz, kind="rock"))
    layout["rocks"] = rocks
    # fence along the north edge of the corn and soy, posts every 3 m
    for k in range(int(140 / 3)):
        e = -80 + k * 3.0
        objs.append(box(f"fence_post_{k:02d}", "farm/fence", -21.0, e, 12.0, (0.12, 0.12, 1.3), [0.40, 0.33, 0.25]))
    # utility poles along the farm road
    for k in range(8):
        n = -140 + k * 40.0
        objs.append(box(f"utility_pole_{k}", "farm/poles", n, -8.0, 12.0 + 0.4 * k, (0.3, 0.3, 10.0),
                        [0.35, 0.28, 0.22]))

    terrain = {
        "size": 600, "resolution": 1.0, "seed": 11, "hill_height": 6.0, "hill_scale": 350.0, "octaves": 4,
        "water_level": -50.0, "tree_height": 14.0, "forest_cover": 0.22, "rock_slope": 2.0,
        "flats": [{"name": k, "center": v[0], "size": [v[1][0] + 16, v[1][1] + 16], "height": v[2], "blend": 25,
                   "surface": v[3]} for k, v in SITES.items()],
        "roads": [{"name": "farm_road", "points": [[-160, -4], [-30, -4], [30, 0], [60, 20], [70, 30]], "width": 5,
                   "blend": 6}],
    }
    arena = {"name": "Farm: row crops, orchard and farmstead",
             "description": "600 x 600 m farm for agricultural robots and drones. Typical row spacings and crop "
                            "heights; invented layout; boxes stand in for plants.",
             "weather": "clear", "terrain": terrain, "objects": objs}
    os.makedirs(os.path.join(ROOT, "farm"), exist_ok=True)
    with open(os.path.join(ROOT, "arenas", "farm.json"), "w") as f:
        json.dump(arena, f, indent=0)
    with open(os.path.join(ROOT, "farm", "farm_layout.json"), "w") as f:
        json.dump(layout, f, indent=1)
    print(f"{len(objs)} objects; corn lanes {len(layout['corn']['lanes'])}, soy lanes {len(layout['soy']['lanes'])}, "
          f"orchard trees {len(trees)}")


if __name__ == "__main__":
    main()
