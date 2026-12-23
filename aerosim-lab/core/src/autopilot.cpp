#include "aerosim/autopilot.hpp"

#include <algorithm>
#include <cmath>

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

namespace {
/// Highest ground / tree top along a horizontal segment (start included).
double terrain_peak(const Terrain& t, const Vec3& from, const Vec3& dir_h, double dist) {
  double peak = t.surface_height(from.x(), from.y());
  const double step = std::max(5.0, t.resolution());
  for (double s = step; s <= dist; s += step) {
    const Vec3 q = from + s * dir_h;
    peak = std::max(peak, t.surface_height(q.x(), q.y()));
  }
  return peak;
}
}  // namespace

WaypointPilot WaypointPilot::from_mission(const Simulation& sim, size_t i) {
  const VehicleSpec& sp = sim.slot(i).spec;
  WaypointPilot w;
  w.waypoints = sp.mission;
  w.loop = sp.mission_loop;
  w.min_agl = sp.mission_min_agl;
  if (sp.mission_speed > 0.0) {
    w.speed = sp.mission_speed;
    w.airspeed = sp.mission_speed;
  } else {
    w.airspeed = sp.setpoint.airspeed;
  }
  return w;
}

void WaypointPilot::update(Simulation& sim, size_t i) {
  if (waypoints.empty()) return;
  VehicleSlot& s = sim.slot(i);
  const Vec3 p = s.vehicle->state.pos;
  const Terrain* ter = sim.terrain();
  const bool mr = s.vehicle->type() == VehicleType::Multirotor;
  Vec3 w = waypoints[current];
  const double horiz = Vec3(w.x() - p.x(), w.y() - p.y(), 0).norm();
  const double accept = mr ? mr_acceptance : acceptance;
  if (horiz < accept && (!mr || std::abs(w.z() - p.z()) < 3.0 || min_agl > 0.0)) {
    if (current + 1 < waypoints.size()) ++current;
    else if (loop) current = 0;
    else finished = true;
    w = waypoints[current];
  }
  Vec3 dh(w.x() - p.x(), w.y() - p.y(), 0.0);
  const double dist = dh.norm();
  if (dist > 1e-6) dh /= dist;
  double alt = -w.z();
  // terrain following, except right over a waypoint (so a mission can end with a landing)
  const bool over_wp = dist < (mr ? 12.0 : 0.5 * acceptance);
  if (ter && min_agl > 0.0 && !over_wp) {
    const double v = mr ? speed : airspeed;
    const double reach = std::min(dist + (mr ? 0.0 : 150.0), v * lookahead_s);
    alt = std::max(alt, terrain_peak(*ter, p, dh, reach) + min_agl);
  }
  // let the commanded altitude fall slowly (a fixed wing would otherwise dive into each valley)
  const double now = sim.time();
  if (have_cmd_ && alt < commanded_altitude && now > last_t_)
    alt = std::max(alt, commanded_altitude - max_descent * (now - last_t_));
  have_cmd_ = true;
  last_t_ = now;
  commanded_altitude = alt;
  if (!mr) {
    s.mode = FlightMode::Autopilot;
    s.setpoint.heading = std::atan2(w.y() - p.y(), w.x() - p.x());
    s.setpoint.altitude = alt;
    s.setpoint.airspeed = airspeed;
    return;
  }
  // multirotor: climb first if the terrain ahead demands it, then cruise; descend at most
  // 1.5 m/s so a mission that ends on the ground lands gently
  const double climb_err = alt + p.z();               // + = too low
  const double vh = std::min(finished ? 3.0 : speed, 0.6 * dist) * (climb_err > 8.0 ? 0.3 : 1.0);
  s.mode = FlightMode::Velocity;
  s.setpoint.velocity = Vec3(dh.x() * vh, dh.y() * vh, clamp(-0.8 * climb_err, -4.0, 1.5));
  if (dist > 2.0) s.setpoint.yaw = std::atan2(dh.y(), dh.x());
}

}  // namespace aerosim
