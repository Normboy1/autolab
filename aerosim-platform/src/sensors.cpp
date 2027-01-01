#include "asp/sensors.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <utility>

#include "asp/orbit.hpp"

namespace asp {

namespace {
constexpr double kDeg = std::numbers::pi / 180.0;
constexpr double kSeaLevelDensity = 1.225;
constexpr double kMetresPerDegree = 111320.0;

struct Quality {
  double noise, offset;  // standard deviations; the offset is fixed for a flight
};
// Typical of light aircraft. The order is that of signal_names().
constexpr std::array<Quality, 3> kAir{{{0.3, 0.5}, {0.5, 3.0}, {0.15, 0.1}}};
constexpr std::array<Quality, 6> kInertial{{{0.1 * kDeg, 0.3 * kDeg}, {0.1 * kDeg, 0.3 * kDeg}, {0.2 * kDeg, 1.0 * kDeg},
                                            {0.1 * kDeg, 0.05 * kDeg}, {0.1 * kDeg, 0.05 * kDeg}, {0.1 * kDeg, 0.05 * kDeg}}};
constexpr std::array<Quality, 4> kGps{{{1.0, 1.5}, {1.0, 1.5}, {0.1, 0.0}, {0.1, 0.0}}};  // metres north and east, then m/s

Quality quality(std::size_t unit, std::size_t signal) { return unit < 3 ? kAir.at(signal) : unit < 6 ? kInertial.at(signal) : kGps.at(signal); }
std::size_t signals(std::size_t unit) { return unit < 3 ? 3 : unit < 6 ? 6 : 4; }
}  // namespace

const std::vector<std::string>& signal_names(std::size_t unit) {
  static const std::vector<std::string> air{"airspeed", "altitude", "climb"}, inertial{"roll", "pitch", "heading", "p", "q", "r"},
      gps{"north", "east", "north_speed", "east_speed"};
  return unit < 3 ? air : unit < 6 ? inertial : gps;
}

Velocity ground_velocity(const VehicleState& s) {
  // Take off the Earth's turning, then look along north, east and down. In ECI, east is where the turning goes.
  const double vx = s.vx + (earth::kOmega * s.ry), vy = s.vy - (earth::kOmega * s.rx);
  const double around = std::hypot(s.rx, s.ry);
  const double cr = s.rx / around, sr = s.ry / around, sl = std::sin(s.lat), cl = std::cos(s.lat);
  const double out = (cr * vx) + (sr * vy);
  return {(-sl * out) + (cl * s.vz), (-sr * vx) + (cr * vy), -((cl * out) + (sl * s.vz))};
}

Sensors::Sensors(std::vector<FaultSpec> faults, std::uint64_t seed) : faults_(std::move(faults)) {
  for (std::size_t i = 0; i < fsw::kUnits; ++i) {
    units_.push_back({Random((seed * 1000003U) + i), 0, {}, {}});
    for (std::size_t k = 0; k < signals(i); ++k) units_[i].offset.at(k) = quality(i, k).offset * units_[i].random.normal();
  }
}

double Sensors::error(std::size_t unit, std::size_t signal, double t) {
  Unit& u = units_[unit];
  double e = u.offset.at(signal) + (quality(unit, signal).noise * u.random.normal());
  const double extra = u.random.normal();
  for (const FaultSpec& f : faults_) {
    if (f.unit != static_cast<int>(unit) || (f.signal >= 0 && f.signal != static_cast<int>(signal)) || t < f.t || t >= f.until) continue;
    if (f.kind == FaultKind::Bias) e += f.value;
    if (f.kind == FaultKind::Drift) e += f.value * (t - f.t);
    if (f.kind == FaultKind::Noise) e += f.value * extra;
  }
  return e;
}

std::size_t Sensors::measure(fsw::Port unit, const VehicleState& truth, fsw::Buffer& into) {
  const auto i = static_cast<std::size_t>(unit);
  Unit& u = units_.at(i);
  std::array<double, 6> v{};
  if (i < 3) {
    v = {truth.tas * std::sqrt(truth.rho / kSeaLevelDensity), truth.alt, -ground_velocity(truth).d};
  } else if (i < 6) {
    v = {truth.roll, truth.pitch, truth.yaw, truth.p, truth.q, truth.r};
  } else {
    const Velocity g = ground_velocity(truth);
    v = {0.0, 0.0, g.n, g.e};  // of the position, only the error in metres
  }
  bool silent = false;
  for (std::size_t k = 0; k < signals(i); ++k) v.at(k) += error(i, k, truth.t);
  if (i >= 3 && i < 6) {
    const double turn = 2.0 * std::numbers::pi;
    v[0] = std::remainder(v[0], turn);
    v[2] = v[2] - (turn * std::floor(v[2] / turn));
  }
  if (i == 6) {
    v[0] = (truth.lat / kDeg) + (v[0] / kMetresPerDegree);
    v[1] = std::remainder((truth.lon / kDeg) + (v[1] / kMetresPerDegree / std::cos(truth.lat)), 360.0);
  }
  for (const FaultSpec& f : faults_) {
    if (f.unit != static_cast<int>(i) || truth.t < f.t || truth.t >= f.until) continue;
    silent = silent || f.kind == FaultKind::Silent;
    for (std::size_t k = 0; k < signals(i); ++k) {
      if (f.signal >= 0 && f.signal != static_cast<int>(k)) continue;
      if (f.kind == FaultKind::Frozen) v.at(k) = u.last.at(k);
      if (f.kind == FaultKind::Invalid) v.at(k) = std::numeric_limits<double>::quiet_NaN();
    }
  }
  u.last = v;

  fsw::Packet p;
  p.port = unit;
  p.seq = ++u.seq;
  p.time_us = static_cast<std::uint32_t>(std::llround(truth.t * 1e6) & 0xFFFFFFFFLL);
  for (std::size_t k = 0; k < signals(i); ++k) {
    if (i == 6 && k < 2) {
      // Not a number has no whole-number form: such receivers send the most negative one.
      p.add(std::isfinite(v.at(k)) ? static_cast<std::int32_t>(std::llround(v.at(k) * 1e7)) : std::numeric_limits<std::int32_t>::min());
    } else {
      p.add(static_cast<float>(v.at(k)));
    }
  }
  return silent ? 0 : fsw::encode(p, into);
}

}  // namespace asp
