# Bench build: prove the safety controller on real parts

One steering motor clamped to a table, driven by the same safety code as the simulator. No car needed.

![Wiring](wiring.svg)

## Parts (prices checked December 2026)

| Part | Job | Price |
|---|---|---|
| [Keya KY170DD01005-08G](https://www.keyaservo.com/automatic-steering-motor/) steering motor, **12 V, CAN version** | Turns the wheel. Made to fit on a tractor's steering column | $420-440 from the maker; $1,245+ from US resellers |
| [Teensy 4.1](https://www.sparkfun.com/teensy-4-1.html) | Runs the safety controller | $31.50 |
| 2 × [Adafruit CAN Pal](https://www.adafruit.com/product/5708) | Connects the Teensy to each CAN bus | $7.90 |
| [CANable 2.0](https://canable.io/) | Connects the laptop to CAN | $35 |
| [AS5600 angle sensor](https://www.jameco.com/z/6357-Adafruit-Industries-Adafruit-AS5600-Magnetic-Angle-Sensor_2884663.html) | Measures the real shaft angle, separately from the motor | $7.75 |
| [Omron A22E-M-02](https://www.zoro.com/omron-emergency-stop-push-button-22-mm-2nc-red-a22e-m-02/i/G1179193) emergency stop, two normally closed contacts | Cuts motor power directly and tells the controller | $65.89 |
| 12 V 40 A relay with socket | Switched by the emergency stop | about $10 |
| 12 V car battery and charger | Power; also absorbs current when the motor slows | about $90 (estimate) |
| 20 A and 1 A fuses, 12 AWG and hook-up wire, connectors | | about $35 (estimate) |
| Two push buttons, small round magnet magnetised across its width | Start, stand-in brake pedal, angle sensor | about $13 (estimate) |
| | **Total** | **about $720, plus shipping and any import duty** |

## Ask the motor seller before paying

1. Is it the 12 V version with CAN? Listings with the same model number disagree on 12 V or 24 V.
2. Can they send the CAN manual (V2.4 or newer) and the cable pinout?
3. What shaft adapters are available? The Lexus needs its own hub.

## Why this motor

- Rated 7 N m, peak 13 N m: at the rim of the steering wheel that is about 70 N (7 kg of push) at most, so a person can overpower it.
- According to its manual, as quoted in open-source tractor code, it shuts off if commands stop for 1 second. That backs up our own 0.2 s limit.
- It reports its current, which can show that someone is holding the wheel.
- It reports only *relative* angle, which is why there is a separate angle sensor.

The stock power steering stays in the car and does the heavy work while the engine runs. I found no source saying whether the
2008 ES 350 uses hydraulic or electric assistance; a fluid reservoir under the bonnet means hydraulic. Whether 7 N m is enough
at walking pace has to be measured on the car.

## Rules while testing

- Clamp the motor. Keep hands, sleeves and hair away from the shaft.
- Nothing rigid on the shaft for the first runs.
- Test the emergency stop first, every session, before enabling the motor.
- Do not power the motor until both fuses are in.

## Test order

1. Emergency stop with no software running: the relay must click off, and also when either wire is pulled out.
2. Angle sensor: turn the shaft by hand, compare with a protractor.
3. Motor follows slow commands.
4. Every fault in `drive/tests`: unplug the laptop, unplug the sensor, hold the shaft, freeze the program.
5. Fifty takeovers by hand. All fifty must work.

## Still to write

The Teensy program that reads the pins and talks to the motor. It is best written against the manual for the exact
motor version that arrives. Pin numbers above are the Teensy 4.1 defaults for CAN1 (22, 23), CAN2 (0, 1) and I2C (18, 19).
