# Matrix: drone command center

A web command center for simulated drones on a simulated Earth. Everything is simulation: Matrix
never talks to a real aircraft.

```
.venv/bin/python matrix/tools/fetch_earth.py     # once
.venv/bin/python -m matrix.server                # http://127.0.0.1:8090/   (--no-demo for an empty fleet)
```

## The world

- **Globe:** WGS84. Imagery is NASA Blue Marble Next Generation (July 2004, 5400×2700). Elevation comes
  from NASA's rendering of GEBCO_08, at about 3.7 km cells, with oceans at sea level. Both are public domain.
- **Physics:** each drone flies the full aerosim Stork model (`aerosim-lab/python/aerosim/fdm`) at
  200 Hz:
  - CAD aero tables, measured prop and motor
  - a draining battery and servo lag
  - ISA atmosphere (thin air at altitude), wind with Dryden turbulence
  
  It flies in a local north-east-down frame anchored on the globe, re-anchored every 20 km with
  meridian convergence corrected. The ground it can hit is the elevation model.
- **Limits:**
  - The elevation source image tops out at 6400 m: Everest reads 6292 m.
  - Ground detail is ~4–7 km per pixel, so close views of the ground are blurry.
  - No Coriolis force or Earth rotation (negligible for a 2 kg drone).
  - No buildings.
  - Only fixed-wing Storks, which launch airborne (no takeoff or landing yet).

## Commands

From the UI (buttons, then click the globe), the console, `POST /api/<op>` or the WebSocket:

| Command | Effect |
|---|---|
| `spawn NAME LAT LON [ALT]` | launch a drone (ALT above ground, m) |
| `goto NAME LAT LON [ALT]` | fly a great-circle course there, then orbit |
| `orbit NAME [LAT LON] [RADIUS]` | loiter (default: here) |
| `hold NAME` / `rtl NAME` | orbit where it is / return home and orbit |
| `mission NAME LAT,LON[,ALT] ...` | waypoint mission (UI: MISSION, click each waypoint, SEND; optional loop) |
| `follow NAME LEADER` | formation: 40 m behind, 25 m right of the leader |
| `alt NAME M` / `speed NAME M/S` | height above ground (terrain-following, looks 900 m ahead) / airspeed 12–24 |
| `recharge NAME` | sim convenience: fresh battery |
| `warp X` | time warp 0 (pause) to 64 |

`all` works as NAME for hold, rtl, alt, speed and orbit. At 20 % battery a drone returns home by itself.

WebSocket `ws://127.0.0.1:8090/ws`: send `{"id": 1, "op": "command", "params": {"name": "alpha", "cmd": "goto",
"lat": 39.76, "lon": -104.95}}`. State streams at 10 Hz (`{"op": "stream", "params": {"rate": N}}`), and
events (arrivals, low battery, crashes) are pushed as they happen.

## Security

The server binds to 127.0.0.1 and refuses cross-origin browser requests. To listen on a network,
`--host 0.0.0.0` requires `--token SECRET`, which callers then send as `Authorization: Bearer`.

## Performance

About 25 drones in real time on one core. The status bar shows "running ×N" when the sim can't keep up
with the requested warp.
