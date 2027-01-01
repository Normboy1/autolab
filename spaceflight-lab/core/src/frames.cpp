#include "spacelab/frames.hpp"

#include <cmath>
#include <numbers>
#include <sstream>
#include <stdexcept>
#include <string>

#include "tables.inc"

namespace spacelab {
namespace {

constexpr double kPi = std::numbers::pi;
constexpr double kArcsec = kPi / 648000.0;
constexpr std::int64_t kDay = 86'400'000'000;

Mat3 rot(int axis, double a) {  // turns the axes, not the vector
  return Eigen::AngleAxisd(-a, Vec3::Unit(axis)).toRotationMatrix();
}

double wrap(double a) {
  a = std::fmod(a, 2.0 * kPi);
  return a < 0.0 ? a + 2.0 * kPi : a;
}

std::int64_t day_of(Time t) { return t.us >= 0 ? t.us / kDay : (t.us - kDay + 1) / kDay; }

}  // namespace

EarthRotationTable EarthRotationTable::read(std::istream& in) {
  EarthRotationTable table;
  std::string line;
  while (std::getline(in, line)) {
    if (line.size() < 11 || line[0] < '0' || line[0] > '9') continue;  // the heading
    std::istringstream row(line);
    std::string date, cell;
    std::getline(row, date, ',');
    double v[4] = {};  // MJD, X, Y, UT1-UTC
    for (double& x : v) {
      if (!std::getline(row, cell, ',') || cell.empty()) throw std::runtime_error("Earth rotation table: short line for " + date);
      std::size_t used = 0;
      try {
        x = std::stod(cell, &used);
      } catch (const std::logic_error&) {
        used = 0;
      }
      if (used == 0) throw std::runtime_error("Earth rotation table: not a number on " + date);
    }
    const std::int64_t day = day_of(parse_time(date + "T00:00:00"));
    if (!table.rows_.empty() && day != table.rows_.back().day + 1) throw std::runtime_error("Earth rotation table: a day is missing before " + date);
    table.rows_.push_back({day, {v[3], v[1] * kArcsec, v[2] * kArcsec}});
  }
  if (table.rows_.size() < 2) throw std::runtime_error("Earth rotation table: no data");
  return table;
}

bool EarthRotationTable::covers(Time t) const { return !rows_.empty() && day_of(t) >= rows_.front().day && day_of(t) < rows_.back().day; }

EarthRotation EarthRotationTable::at(Time t) const {
  if (!covers(t)) return {};
  const std::int64_t day = day_of(t);
  const auto i = static_cast<std::size_t>(day - rows_.front().day);
  const EarthRotation &a = rows_[i].e, &b = rows_[i + 1].e;
  const double f = static_cast<double>(t.us - day * kDay) / static_cast<double>(kDay);
  double step = b.dut1 - a.dut1;
  step -= std::round(step);  // a leap second between the two days is a jump, not a slope
  return {a.dut1 + f * step, a.xp + f * (b.xp - a.xp), a.yp + f * (b.yp - a.yp)};
}

Nutation nutation(Time time) {
  const double t = centuries_tt(time);
  const auto angle = [t](double c0, double c1, double c2, double c3, double turns) {
    return (c0 + (c1 + (c2 + c3 * t) * t) * t) * kArcsec + std::fmod(turns * t, 1.0) * 2.0 * kPi;
  };
  const double l = angle(485866.733, 715922.633, 31.310, 0.064, 1325.0);
  const double lp = angle(1287099.804, 1292581.224, -0.577, -0.012, 99.0);
  const double f = angle(335778.877, 295263.137, -13.257, 0.011, 1342.0);
  const double d = angle(1072261.307, 1105601.328, -6.891, 0.019, 1236.0);
  const double om = angle(450160.280, -482890.539, 7.455, 0.008, -5.0);
  double psi = 0.0, eps = 0.0;
  for (const NutationTerm& n : kNutation) {
    const double a = n.l * l + n.lp * lp + n.f * f + n.d * d + n.om * om;
    psi += (n.s + n.st * t) * std::sin(a);
    eps += (n.c + n.ct * t) * std::cos(a);
  }
  return {psi * 1e-4 * kArcsec, eps * 1e-4 * kArcsec, (84381.448 + (-46.8150 + (-0.00059 + 0.001813 * t) * t) * t) * kArcsec};
}

double gmst(Time t, double dut1) {
  const double u = centuries_ut1(t, dut1);
  // 876600 h x u is a whole number of turns plus the time of day from noon; only the time of day matters.
  const double from_noon = static_cast<double>(((t.us % kDay) + kDay) % kDay) * 1e-6 - 43200.0 + dut1;
  const double s = 67310.54841 + from_noon + (8640184.812866 + (0.093104 - 6.2e-6 * u) * u) * u;
  return wrap(s * 2.0 * kPi / 86400.0);
}

Mat3 precession(Time time) {
  const double t = centuries_tt(time);
  const double zeta = (2306.2181 + (0.30188 + 0.017998 * t) * t) * t * kArcsec;
  const double z = (2306.2181 + (1.09468 + 0.018203 * t) * t) * t * kArcsec;
  const double theta = (2004.3109 + (-0.42665 - 0.041833 * t) * t) * t * kArcsec;
  return rot(2, -z) * rot(1, theta) * rot(2, -zeta);
}

Mat3 j2000_to_teme(Time t) {
  const Nutation n = nutation(t);
  const Mat3 to_true = rot(0, -(n.eps + n.deps)) * rot(2, -n.dpsi) * rot(0, n.eps);
  return rot(2, n.dpsi * std::cos(n.eps)) * to_true * precession(t);
}

Mat3 teme_to_ecef(Time t, const EarthRotation& e) { return rot(1, -e.xp) * rot(0, -e.yp) * rot(2, gmst(t, e.dut1)); }

Mat3 j2000_to_ecef(Time t, const EarthRotation& e) { return teme_to_ecef(t, e) * j2000_to_teme(t); }

State rotate(const Mat3& m, const State& s) { return {m * s.r, m * s.v}; }

Geodetic to_geodetic(const Vec3& ecef) {
  constexpr double e2 = earth::kF * (2.0 - earth::kF);
  constexpr double b = earth::kA * (1.0 - earth::kF);
  const double p = std::hypot(ecef.x(), ecef.y());
  double u = std::atan2(ecef.z(), p * (1.0 - earth::kF)), lat = 0.0;  // Bowring's method
  for (int i = 0; i < 3; ++i) {
    const double su = std::sin(u), cu = std::cos(u);
    lat = std::atan2(ecef.z() + e2 / (1.0 - e2) * b * su * su * su, p - e2 * earth::kA * cu * cu * cu);
    u = std::atan2((1.0 - earth::kF) * std::sin(lat), std::cos(lat));
  }
  const double sl = std::sin(lat);
  return {lat, std::atan2(ecef.y(), ecef.x()), p * std::cos(lat) + ecef.z() * sl - earth::kA * std::sqrt(1.0 - e2 * sl * sl)};
}

Vec3 to_ecef(const Geodetic& g) {
  constexpr double e2 = earth::kF * (2.0 - earth::kF);
  const double sl = std::sin(g.lat), cl = std::cos(g.lat);
  const double n = earth::kA / std::sqrt(1.0 - e2 * sl * sl);
  return {(n + g.alt) * cl * std::cos(g.lon), (n + g.alt) * cl * std::sin(g.lon), (n * (1.0 - e2) + g.alt) * sl};
}

}  // namespace spacelab
