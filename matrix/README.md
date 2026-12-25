# Matrix: drone command center

A web command center for a fleet of simulated drones over **Ridgeview valley**, the aerosim open world.
The valley is flat (not a globe) but laid out like real country: 6 × 6 km of rolling hills, a 400 m
mountain in the south-west, two lakes, forests, farm fields, a grass airfield, a town of ~280
buildings on a street grid, roads, a power line, a wind farm on the eastern ridge and a radio tower.

```
.venv/bin/python -m matrix.server                # http://127.0.0.1:8090/
```

![Matrix over Ridgeview](docs/matrix_ridgeview.png)

## What you see

- **3D valley:** the engine's own terrain (10 m grid), coloured by surface. Also shown: water, ~50 000 trees, buildings, the runway, turbines, the mast.
- **Each drone:** a label, its trail, and a drop line to the ground.
- **Selected drone:** its target, orbit ring, mission route and home.
- **Panels:**
  - fleet list
  - selected drone: attitude indicator, telemetry, battery, commands
  - minimap (click it to look there)
  - event log and console
- **The aircraft:** the Stork's CAD mesh (`airframe.py`). Ailerons and V-tail move with the simulated servo angles and the propeller turns
  with the throttle (slowed down). Distant drones use a version with about a tenth of the faces. It comes from a purchased model pack: git-ignored, and through a tunnel or proxy only
  served with a token. Without the file, a simple stand-in is drawn.
- **Camera controls:**
  - drag to orbit, right-drag to pan, wheel to zoom
  - FOLLOW CAM (or double-click a drone) for a chase view
  - VIEW buttons jump to named places
- **Deep links:** `?place=town&dist=900`, `?view=N,E,DIST`, `?follow=alpha`.

## How real is it

- **Flight model:** every drone is a full aerosim `QuadplaneFDM("stork")`:
  - CAD aero tables
  - measured prop and motor
  - a battery that drains
  - servo lag, ISA air, wind and Dryden turbulence
- **Autopilot:**
  - course and orbit guidance, waypoint missions, formation flying
  - terrain-following altitude: height above the highest ground or treetop up to 800 m ahead
  - terrain avoidance: when the ground ahead rises faster than the Stork can climb (about 3.5 m/s), the drone climbs in a turn first
  - a geofence 200 m inside the valley edge
  - inner loop: `aerosim.combat.flight.InnerLoop`
- **Launch:** drones can start airborne, or be hand-launched from the ground. The hand launch matches the real Stork: thrown at 12 m/s, then a full-power climb-out to 40 m above the ground.
- **Crashes:** a drone that touches the ground, flies into the trees, ditches in a lake or hits a building, turbine or mast is lost.
- **Not modelled yet:** landing, VTOL hover in Matrix, other airframes.

## Formations and combat

Two squads of four, **Blue** and **Red**, fly alongside the other drones.

- **Formations:** V, echelon, line, column, diamond and ring, with 10–80 m spacing, for a squad, the other drones ("fleet") or everyone.
  Wingmen match the velocity of their moving slot and close the remaining error, on the full flight model. In the default wind they stay within
  6 m of it (tested), typically 1–2 m.
- **Combat ON:** both squads start fresh (full strength, health, ammunition, battery) and dogfight near the airfield, using the AI pilots, fictional gun and
  part-by-part damage of `aerosim.combat`. Parts are weaker and hit areas larger than in that game, so rounds are short.
- **Combat OFF:** ceasefire; the survivors form up again. A round also ends by itself when a side is out, or after 4 minutes.
- **Bystanders:** only squad drones can shoot or be hit. Drones in combat refuse other commands.
- **Not modelled:** collisions between drones outside combat.

## On a phone

Below 820 px wide (or 500 px high) the page becomes a full-screen view with a tab bar: SQUADS, FLEET, DRONE, MAP, LOG. Drag to orbit, pinch to zoom,
two fingers to pan. COMBAT is always in the top bar. To reach it from outside, run the server with `--token SECRET` behind a tunnel, for example
`cloudflared tunnel --url http://127.0.0.1:8090`, and open `https://<address>/?token=SECRET`.

## Commands

You can command drones in four ways:
- **UI:** press a button, then click the ground or the minimap.
- **Console:** type commands.
- **REST:** `POST /api/<op>`.
- **WebSocket:** send JSON requests.

WHERE is a place name or two numbers `N E` (metres north and east of the valley centre). Places:
airfield, town, lake, mill_pond, quarry, south_peak, east_ridge, wind_farm, radio_tower, centre and
three pads (`places` lists them).

| Command | Effect |
|---|---|
| `spawn NAME [WHERE] [ALT]` | new drone in the air, ALT above ground (default: airfield, 120 m) |
| `launch NAME [WHERE]` | new drone hand-launched from the ground |
| `goto NAME WHERE` | fly there, then orbit |
| `orbit NAME [WHERE] [RADIUS]` | loiter (default: here) |
| `hold NAME` / `rtl NAME` | orbit where it is / return home and orbit |
| `mission NAME WHERE ... [loop]` | waypoints as place names or `N,E[,ALT]` (UI: MISSION, click each waypoint, SEND) |
| `follow NAME LEADER` | formation: 40 m behind, 25 m right of the leader |
| `formation SHAPE [GROUP] [SPACING]` | `v`, `echelon`, `line`, `column`, `diamond`, `ring` or `off`; GROUP: `all` (default), `fleet`, `blue`, `red` |
| `combat on` / `combat off` | Blue and Red dogfight / ceasefire |
| `alt NAME M` / `speed NAME M/S` | height above ground 30–1500 / airspeed 12–24 |
| `sethome NAME WHERE` | change home |
| `recharge NAME` | sim convenience: fresh battery |
| `warp X` | time warp 0 (pause) to 32 |

`all` works as NAME for hold, rtl, alt, speed and orbit. At 20 % battery a drone returns home by itself.

WebSocket `ws://127.0.0.1:8090/ws`:
- **Send a command:** `{"id": 1, "op": "command", "params": {"name": "alpha", "cmd": "goto", "place": "wind_farm"}}`. You can use `"n": -500, "e": 300` instead of `place`.
- **State:** streams at 10 Hz. Change the rate with `{"op": "stream", "params": {"rate": N}}`.
- **Events:** arrivals, low battery, terrain avoidance and crashes are pushed as they happen.

The world itself is served for any client:
- `GET /world/meta.json`: places, objects, surface colours.
- `GET /world/terrain.bin`: a 601 × 601 grid of ground f32, canopy f32, surface u8 and variant u8, with rows running north.

## Security

The server binds to 127.0.0.1 and refuses cross-origin browser requests. To listen on a network,
`--host 0.0.0.0` requires `--token SECRET`, which callers then send as `Authorization: Bearer`.

## Performance

About 25 drones in real time on one core. The status bar shows "running ×N" when the sim can't keep up
with the requested warp.
