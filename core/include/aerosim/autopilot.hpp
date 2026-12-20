#pragma once
// Reference autonomy for demos, tests and as a baseline to beat:
//  * GatePilot   - multirotor gate-following guidance (velocity mode)
//  * WaypointPilot - waypoint missions: fixed-wing course/altitude/airspeed guidance,
//                   multirotor velocity guidance; optional terrain following
// These are deliberately simple (pure pursuit on the gate approach line); they
// are the "known gates" baseline, not a perception stack.
#include <vector>

#include "simulation.hpp"

namespace aerosim {

struct GatePilotParams {
  double cruise_speed = 6.0;      // m/s between gates
  double gate_speed = 4.0;        // m/s through gates
  double approach = 3.0;          // m: aim at a point this far in front of the gate
  double lookahead = 1.5;         // m: switch to the next gate this far past the plane
};

class GatePilot {
 public:
  explicit GatePilot(GatePilotParams p = {}) : p_(p) {}
  /// Sets slot.mode = Velocity and writes slot.setpoint for the next gate.
  void update(Simulation& sim, size_t vehicle);
  GatePilotParams& params() { return p_; }

 private:
  GatePilotParams p_;
};

class WaypointPilot {
 public:
  std::vector<Vec3> waypoints;       // NED; altitude from -z
  double airspeed = 25.0;            // fixed wing (m/s)
  double speed = 8.0;                // multirotor ground speed (m/s)
  double acceptance = 40.0;          // m, fixed wing
  double mr_acceptance = 3.0;        // m, multirotor
  size_t current = 0;
  bool loop = true;
  bool finished = false;             // last waypoint reached (loop = false)
  /// Terrain following: never command less than this height above the ground and
  /// trees under the next `lookahead_s` seconds of flight (0 = off).
  double min_agl = 0.0;
  double lookahead_s = 10.0;
  /// Altitude the pilot is commanding now (after terrain following), m above datum.
  double commanded_altitude = 0.0;
  double max_descent = 3.0;          // m/s: how fast the commanded altitude may come down
  void update(Simulation& sim, size_t vehicle);
  /// Load the vehicle's mission from its scenario (waypoints, speed, loop, min_agl).
  static WaypointPilot from_mission(const Simulation& sim, size_t vehicle);

 private:
  bool have_cmd_ = false;
  double last_t_ = 0.0;
};

}  // namespace aerosim
