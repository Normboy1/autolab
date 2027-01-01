# Data

`snapshot/` holds copies from 29 December 2026, for tests and for working without a network. `reference/` holds results to check against. `cache/` (not in the
repository) holds what the laboratory downloads.

| File | Source | Notes |
|---|---|---|
| `snapshot/iss_nasa.oem` | [NASA Johnson Space Center](https://spotthestation.nasa.gov/trajectory_data.cfm), CCSDS orbit message | Shortened to end on 4 January 2027; its header still names the original end |
| `snapshot/elements.json` | [CelesTrak](https://celestrak.org), US Space Force elements | Station 25544, Hubble 20580, Tiangong 48274 |
| `snapshot/earth_rotation.csv` | [CelesTrak](https://celestrak.org/SpaceData/), from the International Earth Rotation Service | December 2026 to June 2027, mostly predictions |
| `stations.json` | Public maps, rounded to 0.01° | Places, not antennas |
| `reference/SGP4-VER.TLE`, `tcppver.out` | Vallado and others, "Revisiting Spacetrack Report #3" (2006), from python-sgp4 2.24 | MIT licence |
| `reference/sky.csv` | ERFA 2.0.1, by `tools/make_reference.py` | |
| `reference/passes.csv` | Skyfield 1.55, by `tools/make_passes.py` | |
| `core/src/tables.inc` | EGM96 gravity (NASA Goddard and NIMA, from ICGEM) and IAU 1980 nutation (from ERFA), by `tools/make_tables.py` | |
| `web/public/img/` | NASA Blue Marble (December 2004) and Black Marble (2016) | Made smaller |
| `web/public/models/` | [NASA 3D Resources](https://github.com/nasa/NASA-3D-Resources) | Free to use. NASA does not endorse this project |
