#include "aerosim/autopilot.hpp"

namespace aerosim {

void GatePilot::update(Simulation& sim, size_t i) {
  VehicleSlot& s = sim.slot(i);
  const auto& gates = sim.track.gates;
  if (gates.empty()) return;
  const RaceStats& r = s.race.stats();
  const GateSpec& g = gates[static_cast<size_t>(r.next_gate) % gates.size()];
  const Vec3 p = s.vehicle->state.pos;
  const Vec3 n = g.orientation() * Vec3::UnitX();
  const double along = (p - g.center).dot(n);          // < 0: in front of the gate
  Vec3 aim;
  double speed;
  if (along < -p_.approach * 0.5) {
    // approach: aim at a point on the gate's centre line, closer to the gate as we get closer
    const double back = std::min(p_.approach, -along * 0.5);
    aim = g.center - back * n;
    const double dist = (g.center - p).norm();
    speed = p_.gate_speed + (p_.cruise_speed - p_.gate_speed) * clamp((dist - 4.0) / 6.0, 0.0, 1.0);
  } else {
    aim = g.center + p_.lookahead * n;   // commit through the opening
    speed = p_.gate_speed;
  }
  Vec3 d = aim - p;
  const double dn = d.norm();
  if (dn > 1e-6) d /= dn;
  s.mode = FlightMode::Velocity;
  s.setpoint.velocity = d * speed;
  s.setpoint.yaw = std::atan2(d.y(), d.x());
}

void WaypointPilot::update(Simulation& sim, size_t i) {
  if (waypoints.empty()) return;
  VehicleSlot& s = sim.slot(i);
  const Vec3 p = s.vehicle->state.pos;
  Vec3 w = waypoints[current];
  if (Vec3(w.x() - p.x(), w.y() - p.y(), 0).norm() < acceptance) {
    current = loop ? (current + 1) % waypoints.size() : std::min(current + 1, waypoints.size() - 1);
    w = waypoints[current];
  }
  s.mode = FlightMode::Autopilot;
  s.setpoint.heading = std::atan2(w.y() - p.y(), w.x() - p.x());
  s.setpoint.altitude = -w.z();
  s.setpoint.airspeed = airspeed;
}

}  // namespace aerosim
