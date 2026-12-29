#include "asp/orbit.hpp"

#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <numbers>

namespace asp {

namespace {
constexpr double kPi = std::numbers::pi;
constexpr double rad(double deg) { return deg * kPi / 180.0; }

double wrap(double a) {  // 0 to 2 pi
  a = std::fmod(a, 2.0 * kPi);
  return a < 0.0 ? a + 2.0 * kPi : a;
}

// Angle from a to b, seen against the axis n.
double angle(const Vec3& a, const Vec3& b, const Vec3& n) { return wrap(std::atan2(a.cross(b).dot(n), a.dot(b))); }
}  // namespace

OrbitState to_state(const Elements& el) {
  const double p = el.a * (1.0 - el.e * el.e);
  const double r = p / (1.0 + el.e * std::cos(el.nu));
  const double k = std::sqrt(earth::kMu / p);
  const Eigen::Matrix3d turn = (Eigen::AngleAxisd(el.raan, Vec3::UnitZ()) * Eigen::AngleAxisd(el.i, Vec3::UnitX()) *
                                Eigen::AngleAxisd(el.argp, Vec3::UnitZ())).toRotationMatrix();
  return {turn * Vec3(r * std::cos(el.nu), r * std::sin(el.nu), 0.0),
          turn * Vec3(-k * std::sin(el.nu), k * (el.e + std::cos(el.nu)), 0.0)};
}

Elements to_elements(const OrbitState& s) {
  constexpr double kTiny = 1e-11;  // below this a direction means nothing: use the reference direction instead
  const Vec3 h = s.r.cross(s.v);
  const Vec3 n = h.normalized();
  const Vec3 ecc = s.v.cross(h) / earth::kMu - s.r.normalized();
  Elements el;
  el.a = -earth::kMu / (2.0 * energy(s, false));
  el.e = ecc.norm();
  el.i = std::atan2(std::hypot(h.x(), h.y()), h.z());
  Vec3 node = Vec3::UnitZ().cross(n);
  node = node.norm() < kTiny ? Vec3(Vec3::UnitX()) : Vec3(node.normalized());
  const Vec3 low = el.e < kTiny ? node : Vec3(ecc / el.e);
  el.raan = wrap(std::atan2(node.y(), node.x()));
  el.argp = angle(node, low, n);
  el.nu = angle(low, s.r, n);
  return el;
}

OrbitState kepler(const OrbitState& s, double dt) {
  Elements el = to_elements(s);
  const double root = std::sqrt(1.0 - el.e * el.e);
  const double E0 = std::atan2(root * std::sin(el.nu), el.e + std::cos(el.nu));
  const double M = wrap(E0 - el.e * std::sin(E0) + std::sqrt(earth::kMu / (el.a * el.a * el.a)) * dt);
  double E = el.e < 0.8 ? M : kPi;
  for (int i = 0; i < 30; ++i) {  // Newton's method; settles in about five rounds
    const double d = (E - el.e * std::sin(E) - M) / (1.0 - el.e * std::cos(E));
    E -= d;
    if (std::abs(d) < 1e-15) break;
  }
  el.nu = std::atan2(root * std::sin(E), std::cos(E) - el.e);
  return to_state(el);
}

Vec3 gravity(const Vec3& r, bool j2) {
  const double r2 = r.squaredNorm();
  const double d = std::sqrt(r2);
  Vec3 g = -earth::kMu / (r2 * d) * r;
  if (j2) {
    const double k = 1.5 * earth::kJ2 * earth::kMu * earth::kA * earth::kA / (r2 * r2 * d);
    const double z2 = 5.0 * r.z() * r.z() / r2;
    g += k * Vec3(r.x() * (z2 - 1.0), r.y() * (z2 - 1.0), r.z() * (z2 - 3.0));
  }
  return g;
}

OrbitState rk4(const OrbitState& s, double dt, bool j2) {
  const Vec3 v1 = s.v, a1 = gravity(s.r, j2);
  const Vec3 v2 = s.v + 0.5 * dt * a1, a2 = gravity(s.r + 0.5 * dt * v1, j2);
  const Vec3 v3 = s.v + 0.5 * dt * a2, a3 = gravity(s.r + 0.5 * dt * v2, j2);
  const Vec3 v4 = s.v + dt * a3, a4 = gravity(s.r + dt * v3, j2);
  return {s.r + dt / 6.0 * (v1 + 2.0 * v2 + 2.0 * v3 + v4), s.v + dt / 6.0 * (a1 + 2.0 * a2 + 2.0 * a3 + a4)};
}

double energy(const OrbitState& s, bool j2) {
  const double d = s.r.norm();
  double e = 0.5 * s.v.squaredNorm() - earth::kMu / d;
  if (j2) {
    const double sine = s.r.z() / d;
    e += earth::kMu * earth::kJ2 * earth::kA * earth::kA / (2.0 * d * d * d) * (3.0 * sine * sine - 1.0);
  }
  return e;
}

Vec3 eci_to_ecef(const Vec3& r, double t) {
  const double a = earth::kOmega * t;
  const double c = std::cos(a), s = std::sin(a);
  return {c * r.x() + s * r.y(), -s * r.x() + c * r.y(), r.z()};
}

Geodetic to_geodetic(const Vec3& ecef) {
  constexpr double e2 = earth::kF * (2.0 - earth::kF);
  constexpr double b = earth::kA * (1.0 - earth::kF);
  const double p = std::hypot(ecef.x(), ecef.y());
  // Bowring's method, on the reduced latitude u. Two rounds are exact to well under a millimetre here.
  double u = std::atan2(ecef.z(), p * (1.0 - earth::kF));
  double lat = 0.0;
  for (int i = 0; i < 3; ++i) {
    const double su = std::sin(u), cu = std::cos(u);
    lat = std::atan2(ecef.z() + e2 / (1.0 - e2) * b * su * su * su, p - e2 * earth::kA * cu * cu * cu);
    u = std::atan2((1.0 - earth::kF) * std::sin(lat), std::cos(lat));
  }
  const double sl = std::sin(lat);
  const double alt = p * std::cos(lat) + ecef.z() * sl - earth::kA * std::sqrt(1.0 - e2 * sl * sl);  // good at the poles too
  return {lat, std::atan2(ecef.y(), ecef.x()), alt};
}

Vec3 to_ecef(const Geodetic& g) {
  constexpr double e2 = earth::kF * (2.0 - earth::kF);
  const double sl = std::sin(g.lat), cl = std::cos(g.lat);
  const double n = earth::kA / std::sqrt(1.0 - e2 * sl * sl);
  return {(n + g.alt) * cl * std::cos(g.lon), (n + g.alt) * cl * std::sin(g.lon), (n * (1.0 - e2) + g.alt) * sl};
}

Spacecraft::Spacecraft(const SpacecraftSpec& spec)
    : rate_hz_(spec.rate_hz), j2_(spec.j2),
      s_(to_state({spec.a_km * 1000.0, spec.e, rad(spec.i_deg), rad(spec.raan_deg), rad(spec.argp_deg), rad(spec.nu_deg)})) {}

void Spacecraft::step() {
  s_ = rk4(s_, 1.0 / rate_hz_, j2_);
  ++steps_;
}

VehicleState Spacecraft::state() const {
  VehicleState o;
  o.t = static_cast<double>(steps_) / rate_hz_;
  const Geodetic g = to_geodetic(eci_to_ecef(s_.r, o.t));
  o.lat = g.lat;
  o.lon = g.lon;
  o.alt = g.alt;
  o.rx = s_.r.x();
  o.ry = s_.r.y();
  o.rz = s_.r.z();
  o.vx = s_.v.x();
  o.vy = s_.v.y();
  o.vz = s_.v.z();
  const Vec3 h = s_.r.cross(s_.v);
  Eigen::Matrix3d eci_to_body;
  const Vec3 z = -s_.r.normalized(), y = -h.normalized();
  eci_to_body << y.cross(z).transpose(), y.transpose(), z.transpose();
  // A frame rotation, so the quaternion is the inverse of the one that turns vectors.
  Eigen::Quaterniond q(Eigen::Matrix3d(eci_to_body.transpose()));
  if (q.w() < 0.0) q.coeffs() *= -1.0;
  o.qw = q.w();
  o.qx = q.x();
  o.qy = q.y();
  o.qz = q.z();
  o.q = -h.norm() / s_.r.squaredNorm();
  return o;
}

}  // namespace asp
