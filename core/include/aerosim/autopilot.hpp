#pragma once
// Reference autonomy for demos, tests and as a baseline to beat:
//  * GatePilot   - multirotor gate-following guidance (velocity mode)
//  * WaypointPilot - fixed-wing course/altitude guidance through waypoints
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
  double airspeed = 25.0;
  double acceptance = 40.0;          // m
  size_t current = 0;
  bool loop = true;
  void update(Simulation& sim, size_t vehicle);
};

}  // namespace aerosim
