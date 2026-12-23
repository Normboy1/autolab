# MAVLink

AeroSim Lab speaks MAVLink v2 (it also reads v1), with its own small codec in
`core/src/mavlink.cpp`: no generated headers and no extra dependency. Every
message it sends or reads is checked byte for byte against pymavlink in
`core/tests/test_mavlink.cpp`.

There are two links. Use either or both.

| Link | Transport | Who connects | What it is for |
|------|-----------|--------------|----------------|
| PX4 SITL bridge | TCP, lab listens on 4560 | PX4 (`simulator_mavlink`) | PX4's real flight stack flies a lab vehicle in lockstep |
| Ground-station link | UDP, lab sends to 14550 | QGroundControl, MAVSDK, MAVProxy, pymavlink | Watch the vehicles on a map and command them |

## PX4 SITL: PX4 flies the lab's physics

The lab plays the part Gazebo or jMAVSim normally play. Each lockstep period
(250 Hz) it sends `HIL_SENSOR` (IMU, magnetometer, barometer, airspeed),
`HIL_GPS` (10 Hz) and `HIL_STATE_QUATERNION` (ground truth for PX4's logs),
waits for PX4's `HIL_ACTUATOR_CONTROLS`, applies them to the vehicle and
advances the physics by exactly one period. Simulated time only moves when PX4
answers, so a slow computer slows the run down instead of breaking the control
loop.

```bash
# terminal 1: the lab waits for PX4 (vehicle 1 in this scenario is the X500)
aerosim-headless --scenario scenarios/general_airfield.json --px4 --px4-vehicle 1

# terminal 2: PX4 with no built-in simulator, which connects to TCP 4560
cd PX4-Autopilot
make px4_sitl none_iris
```

Then open QGroundControl. It finds PX4 on UDP 14550 by itself, so you can arm,
take off and fly missions with PX4's own controllers.

- **Multirotor:** motors map one to one, in PX4's quad-X order (1 front right,
  2 back left, 3 front left, 4 back right), which is also the lab's order.
- **Fixed wing:** the default map is throttle, aileron, elevator, rudder from
  `controls[3, 0, 1, 2]`, PX4's classic layout. Newer PX4 versions let you
  assign outputs with the `HIL_ACT_FUNC*` parameters, so match them with
  `--px4-map`, for example `--px4-map 0,1,2,3`.
- The `none_iris` airframe is tuned for the Iris, not the X500. PX4's hover
  thrust estimator adapts, but you may want to load the X500 airframe's
  parameters for crisper flight.
- PX4 on another machine: set `PX4_SIM_HOSTNAME` on the PX4 side to the lab's
  address.

From Python:

```python
import aerosim
sim = aerosim.Simulation()
sim.load_scenario("scenarios/general_airfield.json")
px4 = aerosim.Px4Bridge(port=4560, vehicle=1)
px4.wait()                 # until PX4 connects
while px4.step(sim):       # one lockstep period per call
    pass
```

In the Unreal app, tick **PX4 Sitl** on the AeroSim World actor (MAVLink
section), press Play, then start PX4. The environment panel shows whether PX4
is connected and armed.

## Ground-station link: QGroundControl without PX4

The lab can also act as the autopilot itself. Each vehicle appears as its own
MAVLink system (system id = vehicle index + 1) with these messages:

- **Sent:** `HEARTBEAT`, `SYS_STATUS`, `SYSTEM_TIME` (1 Hz), `ATTITUDE`,
  `LOCAL_POSITION_NED`, `GLOBAL_POSITION_INT`, `VFR_HUD` (10 Hz), `GPS_RAW_INT` (5 Hz).
- **Accepted:** `MANUAL_CONTROL` (joystick sticks), `SET_POSITION_TARGET_LOCAL_NED`
  (position or velocity; fixed wing flies toward the point at its altitude),
  `COMMAND_LONG` arm/disarm (400), takeoff (22), land (21), return to launch (20),
  change speed (178) and set message interval (511, accepted, rates are fixed).
  Every command gets a `COMMAND_ACK`. Parameter and mission requests get small
  answers so QGroundControl finishes connecting.

```bash
aerosim-headless --scenario scenarios/general_airfield.json --gcs
# or another address: --gcs 192.168.1.20:14550
```

QGroundControl listens on UDP 14550 by default, so it shows both vehicles
straight away. The headless runner paces itself to real time when `--gcs` is on.

From Python, call `update` after stepping:

```python
gcs = aerosim.GcsLink(remote="127.0.0.1:14550")
while True:
    sim.advance(1 / 60)
    gcs.update(sim)
```

In the Unreal app, tick **Ground Station Link** on the AeroSim World actor.

## What was tested, and what was not

- Byte-exact encoding of all 18 messages the lab uses against pymavlink 2.4.50,
  plus the parser on split, noisy, truncated, corrupted and MAVLink v1 frames.
- The PX4 bridge in closed loop with a stand-in PX4 (C++ and pymavlink) that
  holds the X500 at a set altitude over TCP: thousands of lockstep periods with
  no timeouts.
- The ground-station link with a pymavlink ground station: telemetry, takeoff
  to 20 m, fly to a point, land, and the command acknowledgements.
- **Not yet run against real PX4 or a real QGroundControl.** The message set and
  timing follow PX4's `simulator_mavlink` module, but expect small fixes the
  first time you connect them (for example sensor noise levels or output
  mapping on your PX4 version).
