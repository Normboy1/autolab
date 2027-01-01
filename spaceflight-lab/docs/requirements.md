# Requirements

Made by `python tools/verify.py --write` from [requirements.toml](requirements.toml). Do not edit.

## Milestone 1: Orbits, telemetry and the display (finished)

| | |
|---|---|
| TIM-001 | Time shall be kept in whole microseconds of UTC, with leap seconds since 1999, and impossible dates shall be refused. |
| FRM-001 | The turn from J2000 to the frame of the SGP4 model shall agree with the ERFA library within 0.02 arcseconds, 2000 to 2030. |
| FRM-002 | The Earth's measured rotation shall be read from the published table; a damaged table shall be refused. |
| FRM-003 | Latitude, longitude and height shall be on the WGS 84 ellipsoid, exact to a micrometre there and back. |
| SKY-001 | The direction of the Sun shall be within 0.02 degrees and of the Moon within 0.2 degrees of ERFA. |
| SKY-002 | Full shadow, half shadow and sunlight shall be told apart within 50 m of the geometric edge. |
| ATM-001 | Air density shall be given from 150 km up, and refused below. |
| ORB-001 | Positions from public orbital elements shall agree with the published SGP4 test set (33 satellites) within 0.05 m. |
| ORB-002 | A decayed satellite and impossible elements shall be reported, never drawn. |
| ORB-003 | NASA's published trajectory shall be read and interpolated; a frame, time system or manoeuvre that is not supported shall be refused. |
| ORB-004 | Numerical integration shall be of fourth order and return to its start after one two-body orbit within 0.02 m at a 10 s step. |
| ORB-005 | The gravity field shall be EGM96 to degree 20, free of curl and sources. |
| ORB-006 | Air drag shall act against the motion through air that turns with the Earth. |
| ORB-007 | From one published state, the space station shall be predicted for 24 hours within 5 km of NASA's trajectory. |
| ORB-008 | Positions of the space station from public elements shall stay within 5 km of NASA's trajectory for 24 hours. |
| PAS-001 | Passes over ground stations shall agree with Skyfield within 1 s and 0.1 degrees. |
| SIM-001 | The same start and seed shall give the same telemetry, byte for byte. |
| SUB-001 | The power system shall respect its charge current, voltage and capacity limits, down to an empty battery. |
| SUB-002 | Heat and electricity shall balance within 0.02 % of the energy received. |
| SUB-003 | Without faults, the satellite shall stay within its limits for 48 hours. |
| HLT-001 | The satellite shall name each electrical and sensor fault that can be caused, and no other. |
| HLT-002 | It shall report no fault in 48 hours without one. |
| HLT-003 | It shall switch off its payload before the battery is empty. |
| TLM-001 | Telemetry shall be CCSDS space packets, readable however the stream is cut. |
| TLM-002 | A damaged packet shall never become a value. |
| TLM-003 | Damaged and missing packets shall be counted, and shall not stop the packets after them. |
| TLM-004 | The three programs shall share one definition of the telemetry. |
| GND-001 | A value outside its limits three times in a row shall raise an alarm, once. |
| GND-002 | Silence of five periods shall be reported. |
| GND-003 | The ground station shall pass telemetry, alarms and orbits to every display. |
| GND-004 | Nonsense from a display, other web pages and paths outside its folder shall be refused. |
| DAT-001 | Each public file shall be downloaded at most once in two hours, and bad data shall never replace good. |
| DAT-002 | The laboratory shall work without a network. |
| DAT-003 | Every source shall state what it is. |
| VIS-001 | Drawn positions shall be within 1 m of the physics program, and places on the map within 50 m. |
| VIS-002 | Computed, simulated and published values shall be marked as such. |
| VIS-003 | The mission clock shall follow the telemetry, never run backwards, and stop when the telemetry stops. |

## Milestone 2: Atmosphere: density from measured solar activity, and its display

| | |
|---|---|
| ATM-010 | Air density shall follow measured solar and geomagnetic activity (NRLMSISE-00). |
| ATM-011 | The gain over the average atmosphere shall be measured against NASA's trajectory of the space station. |

## Milestone 3: Avionics: redundant units, commands, diagnosis measured over many faults

| | |
|---|---|
| AVI-010 | Commands shall travel as CCSDS packets, be checked and be acknowledged. |
| AVI-011 | Detection, false alarm and wrong diagnosis rates shall be measured over at least 1000 random faults. |

## Milestone 4: NASA mission history and documented launch vehicles

| | |
|---|---|
| HIS-010 | Trajectories of past NASA missions shall be shown from published data only. |
| HIS-011 | Launch vehicles shall be shown to published dimensions, each with its source. |

## Milestone 5: Recording and playback, profiling, packages for the three systems

| | |
|---|---|
| REC-010 | A session shall be recorded and played back exactly. |
| PKG-010 | One download shall run on Windows, macOS and Linux without a compiler. |
