# Self-driving system for a 2008 Lexus ES 350

First goal: **repeat a route in an empty private lot at up to 5 mph, with a safety driver, stopping for anything
in the way.** Everything here runs in simulation today. Nothing has been run on a real car.

```
 RTK GPS ─┐                      8-byte CAN command,           ┌─ steering motor
 lidar  ──┼─► driving computer ──20 per second, checksum ──►  safety controller ──► brake actuator
 speed  ──┘   (autonomy.py)      and counter                  (firmware/safety.c)  └─ throttle actuator
              decides where to go                              decides what is allowed
                                                                 ▲  ▲  ▲
                       driver's foot, driver's hands, emergency stop, speed and steering-angle sensors
```

The engine and automatic gearbox stay stock. The system moves the same wheel and pedals a person does. The car's size,
weight and balance are from [NHTSA's measurements and published figures](../city/lexus.py).

| File | What it is |
|---|---|
| `firmware/safety.c`, `.h` | Safety controller, portable C. The simulator runs this same file |
| `autonomy.py` | Learns a route driven once by hand, repeats it, stops for obstacles |
| `controller.py` | Compiles and calls the C code; encodes commands |
| `simcar.py` | Simulated Lexus: slow steering (150 ms) and pedals (250 ms), GPS, lidar, faults |
| `demo.py` | 3D replay of an empty-lot run |
| `app.py`, `web/` | The in-car screen, live, with a simulator panel |
| [`bench/`](bench/) | Parts, prices and wiring for the first table-top build |

```
.venv/bin/python -m drive.app                      # the in-car screen: http://127.0.0.1:8097/
.venv/bin/python -m drive.demo                     # http://127.0.0.1:8096/
.venv/bin/python -m pytest -q drive/tests
```

## Rules the safety controller enforces

- **To start:** stopped, foot on the brake, press the button. The car moves when the foot lifts.
- **To take over:** press the brake or turn the wheel. Everything is released to the driver at once.
- **Any fault** (computer silent for 0.2 s, bad GPS, blind lidar, lost sensor, steering not following, too fast):
  throttle closed, brake to a stop, hold until the driver takes over.
- **Emergency stop:** hard brake, steering released. After a reset it never resumes by itself.
- **Limits:** 5 mph, steering angle and speed, cornering force, quarter throttle.

## Simulated stopping from 4.5 mph

| Event | Distance |
|---|---|
| Emergency stop | 1.2 m |
| Computer dies | 1.8 m |
| GPS or lidar lost | 2.1 m |
| Person appears 2.5 m or more ahead | stops in time (0.4 m to spare at 2.5 m) |
| Person appears 2 m or less ahead | **hits them** |

These are from a model whose brake strength and delays are assumptions until measured on the car.

## Hardware

| Job | Part | Must have |
|---|---|---|
| Steering | Motor and gearbox on the wheel or column | Weak enough for a person to overpower; angle sensor |
| Pedals | One linear actuator each | Springs back when power is lost; leaves the pedal usable by foot |
| Safety controller | Microcontroller with CAN and a hardware watchdog (Teensy 4.1 class) | Own power supply |
| Driving computer | Laptop first, Jetson AGX Orin later | |
| Position | RTK GPS with two antennas (heading) and motion sensor | Reports its own accuracy |
| Obstacles | Lidar (Livox Mid-360 class), low on the front | Sees a child-height object right in front of the bumper |
| Driver's foot | Force sensor on the pedal face | Tells a foot from the actuator |
| Driver's hands | Torque or motor-current sensing | |
| Speed | Wheel-speed sensor | Works below 0.3 mph |
| Emergency stop | Buttons inside and outside, plus a radio one | Also cuts throttle-actuator power directly, without software |

**Known weak point:** if the brake actuator itself fails, only the driver's foot or the handbrake stops the car.
That is why there must always be a safety driver, and why this is not for public roads.

**Known for this car: a stuck accelerator.** The 2007-2010 ES 350 was recalled because a floor mat could trap the pedal
(NHTSA 09V-388). In [NHTSA's tests](https://www.govinfo.gov/content/pkg/FR-2009-11-02/html/E9-26265.htm) with the throttle
held open, stopping took over 150 lb on the brake pedal instead of 30, and over 1,000 feet instead of under 200, because the
stock brake booster runs on engine vacuum. As built, pressing the brake did not close the throttle. So, before anything else:

- check that the recall work was done (a dealer can look up the VIN), and take the driver's floor mat out;
- the throttle actuator must let go when its power is cut, and the emergency stop must cut that power;
- the brake actuator must be strong enough without booster vacuum. Measure this with the car on stands.

The simulator in this folder does not model booster vacuum. The [city model](../city/README.md) tests a stuck throttle, but with
an electric booster that needs no vacuum.

## Steps to the real car

1. **Done:** simulation, with failures injected.
2. **Bench:** controller, motors and emergency stop on a table. Pass: every fault test repeated with real wires.
3. **Wheels off the ground:** car on stands. Pass: brake or wheel takes over every time in 50 tries.
4. **Game controller in the lot:** no autonomy. Measure real delays and braking, put them in `simcar.py`, rerun the tests.
5. **Follow the route**, walking pace, no people, then foam obstacles.
6. **5 mph**, after 20 clean runs in a row.

Not written yet: board code (pins, CAN, sensor reading) and GPS and lidar drivers. They depend on the exact parts bought.
