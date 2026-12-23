# Betaflight in the loop (SITL)

The lab can fly a quad with the real Betaflight flight-controller firmware, compiled for a
PC (Betaflight's SITL target), in place of its own controllers. Betaflight reads the lab's
simulated IMU, runs its own rate PIDs, mixer and filters, and sends motor commands back. What
you train or test against is the same code that runs on a racing quad's flight controller.

The firmware is Betaflight's (GPL-3.0). It is not part of the lab and is not shipped with it:
you build it yourself, below. `python/aerosim/betaflight.py` talks to it over its published
UDP and MSP interfaces and contains no Betaflight code.

## Build the firmware (Linux or macOS)

```bash
git clone --depth 1 --branch 4.5.2 https://github.com/betaflight/betaflight.git
cd betaflight
make TARGET=SITL            # writes obj/main/betaflight_SITL.elf
```

The SITL target builds with your normal `gcc`. Betaflight's makefile still checks for the ARM
compiler first; if it stops with an `arm-none-eabi-gcc` error, either run
`make arm_sdk_install` or put this stand-in first on your PATH for the build:

```sh
#!/bin/sh
# arm-none-eabi-gcc stand-in: only answers the version check, the SITL build uses host gcc
if [ "$1" = "-dumpversion" ]; then echo 10.3.1; exit 0; fi
exec gcc "$@"
```

Use 4.5.x (tested with 4.5.2; 4.5.1's SITL does not link). 4.4.x works too
(`firmware="4.4"`), but there the stick input has to go over MSP, which Betaflight works through
one command per serial tick, so sticks arrive hundreds of milliseconds late. 4.5 takes sticks
over UDP straight away.

## Fly

```bash
export AEROSIM_BETAFLIGHT_SITL=/path/to/betaflight/obj/main/betaflight_SITL.elf
python3 tools/betaflight_fly.py                 # take off, hold 2 m, roll and pitch steps, land, disarm
```

It prints a report and writes `betaflight_flight.csv`. One run on the x500 (the height hold is a
plain proportional loop in the script, hence 1.8 m for a 2 m target):

```json
{ "hover_throttle": 0.769, "armed": true, "hold_height_m": 1.8, "hold_tilt_deg": 0.28,
  "roll_rate_dps":  {"commanded": 67.0,  "flown": 66.6},
  "pitch_rate_dps": {"commanded": -67.0, "flown": -66.7},
  "landed": true, "replies": 14202, "missed": 45 }
```

From Python:

```python
import aerosim
from aerosim import betaflight as bf

sitl = bf.BetaflightSitl(elf, "bf_work").start()     # configures on first start, keeps eeprom.bin
sim = aerosim.Simulation()
sim.load_scenario("scenarios/....json")                # any scenario with a quad as vehicle 0
link = bf.BetaflightLink(sim)
link.arm()                                             # waits out boot and calibration (up to ~15 s)
while flying:
    roll, pitch, yaw, thr = bf.BetaflightLink.ctbr_to_sticks(thrust_ratio, p, q, r, hover_throttle=0.77)
    link.rc(roll, pitch, yaw, thr, arm=True)
    link.step()                                        # one physics step with Betaflight's motors
link.close(); sitl.stop()
```

* `rc(roll, pitch, yaw, throttle, arm)` sets the sticks: -1..1 and 0..1, AETR plus AUX1 to arm.
  Pitch stick forward (+) is nose down, as on a radio.
* `rates_to_sticks(p, q, r)` turns body rates (rad/s, FRD) into sticks for the rates the lab
  configures: linear, 670 deg/s full stick on roll and pitch, 400 on yaw.
* `hover_throttle(mass, max_thrust_per_rotor)` estimates the hover stick;
  `ctbr_to_sticks(...)` maps collective thrust (as a fraction of hover) and body rates to sticks.
* `status` / `armed` give Betaflight's arming state and the reasons it refuses to arm, read
  10 times a second without holding up the loop.

## How the link works

| Direction | Port | What |
|---|---|---|
| lab -> Betaflight | UDP 9003 | time, gyro, specific force, attitude quaternion, velocity, position, pressure |
| lab -> Betaflight | UDP 9004 | time and 16 receiver channels (4.5) |
| Betaflight -> lab | UDP 9002 | 4 motor commands 0..1, one reply per state packet |
| both | TCP 5761 | MSP (status; sticks on 4.4) and the CLI |

* **Pacing.** Betaflight's SITL keeps its own clock and sets its speed from sim time over wall
  time between packets, so it only behaves with a steady flow. The link sends one state packet
  per physics step at `rate` x real time (1.0 by default) and waits for that packet's motor
  reply until the step's time slot ends. A late reply is counted in `missed` and the last motor
  values hold for that step; expect 1 to 3 percent. After any pause the link sends two packets
  that jump the clock, which makes Betaflight measure its speed afresh instead of crawling.
* **Setup.** On first start `BetaflightSitl` writes a few settings through the CLI and saves
  them in `eeprom.bin` in its working folder: arm on AUX1, PWM motor output (what the SITL
  sends), linear rates, and arming allowed at any angle. Pass your own `cli=[...]` lines to
  change PIDs, rates or filters; a rejected line raises an error.
* **Motor order** is the lab's quad X order, which is also the order Betaflight's SITL sends.
* **Arming** takes a while after start: Betaflight's simulated barometer calibrates for up to
  about 15 seconds, and `arm()` waits for that before flipping the switch.

## Tests

`python/tests/test_betaflight.py` checks the packet layouts, MSP framing and stick signs every
run. With `AEROSIM_BETAFLIGHT_SITL` set it also flies the real firmware: arms, holds height
within 0.6 m and tilt under 3 degrees, and flies roll and pitch steps at the commanded rates
within 30 percent with the right signs, then lands and disarms.
