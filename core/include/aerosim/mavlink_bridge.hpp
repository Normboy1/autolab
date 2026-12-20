#pragma once
// MAVLink bridges between the simulation and the outside world.
//
//  Px4SitlBridge  - PX4 software-in-the-loop.  The lab is the simulator: it
//                   listens on TCP 4560, PX4 (`make px4_sitl none_iris` or any
//                   PX4 SITL target with an external simulator) connects, and in
//                   lockstep the lab sends HIL_SENSOR / HIL_GPS and applies
//                   PX4's HIL_ACTUATOR_CONTROLS to the vehicle's motors.
//                   QGroundControl then talks to PX4 as usual (UDP 14550).
//
//  GcsBridge      - ground-station link for vehicles flown by the lab's own
//                   controllers: telemetry to QGroundControl / MAVSDK / pymavlink
//                   over UDP, and commands back (joystick, position / velocity
//                   targets, arm, takeoff, land, return).
#include <string>
#include <vector>

#include "mavlink.hpp"
#include "net.hpp"
#include "simulation.hpp"

namespace aerosim {

struct Px4BridgeConfig {
  uint16_t port = 4560;
  size_t vehicle = 0;
  double sensor_rate_hz = 250.0;    // HIL_SENSOR rate = PX4 lockstep rate
  double gps_rate_hz = 10.0;
  double state_rate_hz = 50.0;      // HIL_STATE_QUATERNION (ground truth for PX4 logs)
  bool lockstep = true;
  int timeout_ms = 1000;            // wait for PX4's actuator outputs each lockstep period
  /// actuator i <- HIL_ACTUATOR_CONTROLS.controls[channel_map[i]].  Empty = default:
  /// multirotor motors 1..N in PX4 order (same as the lab's), fixed wing throttle 3,
  /// aileron 0, elevator 1, rudder 2.
  std::vector<int> channel_map;
};

class Px4SitlBridge {
 public:
  bool start(const Px4BridgeConfig& cfg);
  /// Wait for PX4 to connect (timeout_ms < 0: forever).
  bool wait_for_px4(int timeout_ms);
  bool connected() const { return tcp_.connected(); }
  /// One lockstep period: sensors out, actuator outputs in, physics advanced.
  /// Returns false when PX4 has disconnected.
  bool step(Simulation& sim);
  void stop() { tcp_.close(); }
  uint16_t port() const { return tcp_.port(); }

  bool armed = false;
  uint64_t sensors_sent = 0, controls_received = 0, lockstep_timeouts = 0;
  float last_controls[16] = {};

 private:
  void send(uint32_t msgid, const std::vector<uint8_t>& payload);
  Px4BridgeConfig cfg_;
  net::TcpServer tcp_;
  mavlink::Parser parser_;
  uint8_t seq_ = 0;
  double next_gps_ = 0.0, next_state_ = 0.0, next_hb_ = 0.0;
};

struct GcsConfig {
  std::string remote_host = "127.0.0.1";
  uint16_t remote_port = 14550;        // QGroundControl listens here by default
  uint16_t local_port = 14555;         // 0 = any free port
  double telemetry_rate_hz = 10.0;
};

class GcsBridge {
 public:
  bool start(const GcsConfig& cfg);
  /// Send telemetry that is due (by simulation time) and handle incoming commands.
  void update(Simulation& sim);
  void stop() { udp_.close(); }
  uint16_t local_port() const { return udp_.local_port(); }

  uint64_t messages_received = 0, messages_sent = 0;
  std::string last_command;
  std::vector<bool> armed;

 private:
  void send(uint8_t sysid, uint32_t msgid, const std::vector<uint8_t>& payload);
  void handle(Simulation& sim, const mavlink::Message& m);
  GcsConfig cfg_;
  net::UdpEndpoint udp_;
  mavlink::Parser parser_;
  uint8_t seq_ = 0;
  double next_fast_ = 0.0, next_gps_ = 0.0, next_slow_ = 0.0;
};

}  // namespace aerosim
