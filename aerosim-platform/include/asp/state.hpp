#pragma once
// The one definition of a vehicle's state. Units and frames: docs/icd.md, section 2.
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace asp {

enum class Status : std::uint32_t { Ok = 0, Ended = 1, Fault = 2 };

struct VehicleState {
  double t = 0, lat = 0, lon = 0, alt = 0;
  double rx = 0, ry = 0, rz = 0, vx = 0, vy = 0, vz = 0;
  double qw = 1, qx = 0, qy = 0, qz = 0;
  double roll = 0, pitch = 0, yaw = 0, p = 0, q = 0, r = 0;
  double tas = 0, mach = 0, alpha = 0, beta = 0;
  double rho = 0, pressure = 0, temperature = 0;
  double wind_n = 0, wind_e = 0, wind_d = 0;
  double elevator = 0, aileron = 0, rudder = 0, throttle = 0;
  double elevator_pos = 0, aileron_pos = 0, rudder_pos = 0;
  // What the flight computer last said about itself, if there is one.
  double fc_mode = 0, fc_waypoint = 0, fc_faults = 0;
  double fc_eas = 0, fc_alt = 0, fc_roll = 0, fc_pitch = 0, fc_heading = 0;
  double fc_eas_cmd = 0, fc_alt_cmd = 0, fc_roll_cmd = 0, fc_off_track = 0, fc_delay = 0;
};

struct Field {
  const char* name;
  const char* unit;
  double VehicleState::* value;
};

// The order here is the order in recordings.
inline constexpr std::array kFields{
    Field{"t", "s", &VehicleState::t},
    Field{"lat", "rad", &VehicleState::lat},
    Field{"lon", "rad", &VehicleState::lon},
    Field{"alt", "m", &VehicleState::alt},
    Field{"rx", "m", &VehicleState::rx},
    Field{"ry", "m", &VehicleState::ry},
    Field{"rz", "m", &VehicleState::rz},
    Field{"vx", "m/s", &VehicleState::vx},
    Field{"vy", "m/s", &VehicleState::vy},
    Field{"vz", "m/s", &VehicleState::vz},
    Field{"qw", "-", &VehicleState::qw},
    Field{"qx", "-", &VehicleState::qx},
    Field{"qy", "-", &VehicleState::qy},
    Field{"qz", "-", &VehicleState::qz},
    Field{"roll", "rad", &VehicleState::roll},
    Field{"pitch", "rad", &VehicleState::pitch},
    Field{"yaw", "rad", &VehicleState::yaw},
    Field{"p", "rad/s", &VehicleState::p},
    Field{"q", "rad/s", &VehicleState::q},
    Field{"r", "rad/s", &VehicleState::r},
    Field{"tas", "m/s", &VehicleState::tas},
    Field{"mach", "-", &VehicleState::mach},
    Field{"alpha", "rad", &VehicleState::alpha},
    Field{"beta", "rad", &VehicleState::beta},
    Field{"rho", "kg/m3", &VehicleState::rho},
    Field{"pressure", "Pa", &VehicleState::pressure},
    Field{"temperature", "K", &VehicleState::temperature},
    Field{"wind_n", "m/s", &VehicleState::wind_n},
    Field{"wind_e", "m/s", &VehicleState::wind_e},
    Field{"wind_d", "m/s", &VehicleState::wind_d},
    Field{"elevator", "-", &VehicleState::elevator},
    Field{"aileron", "-", &VehicleState::aileron},
    Field{"rudder", "-", &VehicleState::rudder},
    Field{"throttle", "-", &VehicleState::throttle},
    Field{"elevator_pos", "rad", &VehicleState::elevator_pos},
    Field{"aileron_pos", "rad", &VehicleState::aileron_pos},
    Field{"rudder_pos", "rad", &VehicleState::rudder_pos},
    Field{"fc_mode", "-", &VehicleState::fc_mode},
    Field{"fc_waypoint", "-", &VehicleState::fc_waypoint},
    Field{"fc_faults", "bits", &VehicleState::fc_faults},
    Field{"fc_eas", "m/s", &VehicleState::fc_eas},
    Field{"fc_alt", "m", &VehicleState::fc_alt},
    Field{"fc_roll", "rad", &VehicleState::fc_roll},
    Field{"fc_pitch", "rad", &VehicleState::fc_pitch},
    Field{"fc_heading", "rad", &VehicleState::fc_heading},
    Field{"fc_eas_cmd", "m/s", &VehicleState::fc_eas_cmd},
    Field{"fc_alt_cmd", "m", &VehicleState::fc_alt_cmd},
    Field{"fc_roll_cmd", "rad", &VehicleState::fc_roll_cmd},
    Field{"fc_off_track", "m", &VehicleState::fc_off_track},
    Field{"fc_delay", "s", &VehicleState::fc_delay},
};
static_assert(sizeof(VehicleState) == kFields.size() * sizeof(double), "a field is missing from kFields");

[[nodiscard]] inline bool finite(const VehicleState& s) {
  for (const Field& f : kFields) {
    if (!std::isfinite(s.*f.value)) return false;
  }
  return true;
}

}  // namespace asp
