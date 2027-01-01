#include <array>
#include <cmath>
#include <stdexcept>
#include <utility>

#include "spacelab/orbit.hpp"
#include "spacelab/sky.hpp"
#include "tables.inc"

namespace spacelab {
namespace {

constexpr double kMuSun = 1.32712440018e20, kMuMoon = 4.9048695e12;

struct Coefficients {
  std::array<std::array<double, kDegree + 1>, kDegree + 1> c{}, s{};
  Coefficients() {
    c[0][0] = 1.0;
    for (const GravityTerm& t : kEgm96) {
      double ratio = 1.0;  // (n - m)! / (n + m)!
      for (int k = t.n - t.m + 1; k <= t.n + t.m; ++k) ratio /= k;
      const double norm = std::sqrt((t.m == 0 ? 1.0 : 2.0) * (2.0 * t.n + 1.0) * ratio);
      c[static_cast<std::size_t>(t.n)][static_cast<std::size_t>(t.m)] = t.c * norm;
      s[static_cast<std::size_t>(t.n)][static_cast<std::size_t>(t.m)] = t.s * norm;
    }
  }
};

// The pull of a distant body on the satellite, less its pull on the Earth.
Vec3 tide(const Vec3& r, const Vec3& body, double mu) {
  const Vec3 d = body - r;
  return mu * (d / std::pow(d.squaredNorm(), 1.5) - body / std::pow(body.squaredNorm(), 1.5));
}

}  // namespace

// Cunningham's recursion (Montenbruck and Gill, 3.2.4 and 3.2.5).
Vec3 gravity(const Vec3& r, int degree) {
  static const Coefficients k;
  if (degree < 0 || degree > kDegree) throw std::invalid_argument("the gravity field has degrees 0 to 20");
  constexpr std::size_t N = kDegree + 2;
  std::array<std::array<double, N>, N> V{}, W{};
  const auto top = static_cast<std::size_t>(degree) + 1;
  const double r2 = r.squaredNorm(), rho = earth::kRe * earth::kRe / r2;
  const double x = earth::kRe * r.x() / r2, y = earth::kRe * r.y() / r2, z = earth::kRe * r.z() / r2;
  V[0][0] = earth::kRe / std::sqrt(r2);
  for (std::size_t m = 0; m <= top; ++m) {
    const auto dm = static_cast<double>(m);
    if (m > 0) {
      V[m][m] = (2.0 * dm - 1.0) * (x * V[m - 1][m - 1] - y * W[m - 1][m - 1]);
      W[m][m] = (2.0 * dm - 1.0) * (x * W[m - 1][m - 1] + y * V[m - 1][m - 1]);
    }
    for (std::size_t n = m + 1; n <= top; ++n) {
      const auto dn = static_cast<double>(n);
      const double a = (2.0 * dn - 1.0) / (dn - dm) * z, b = (dn + dm - 1.0) / (dn - dm) * rho;
      V[n][m] = a * V[n - 1][m] - (n >= m + 2 ? b * V[n - 2][m] : 0.0);
      W[n][m] = a * W[n - 1][m] - (n >= m + 2 ? b * W[n - 2][m] : 0.0);
    }
  }
  Vec3 g = Vec3::Zero();
  for (std::size_t n = 0; n < top; ++n) {
    for (std::size_t m = 0; m <= n; ++m) {
      const double C = k.c[n][m], S = k.s[n][m];
      const auto dn = static_cast<double>(n), dm = static_cast<double>(m);
      if (m == 0) {
        g -= Vec3(C * V[n + 1][1], C * W[n + 1][1], (dn + 1.0) * C * V[n + 1][0]);
      } else {
        const double f = 0.5 * (dn - dm + 1.0) * (dn - dm + 2.0);
        g.x() += 0.5 * (-C * V[n + 1][m + 1] - S * W[n + 1][m + 1]) + f * (C * V[n + 1][m - 1] + S * W[n + 1][m - 1]);
        g.y() += 0.5 * (-C * W[n + 1][m + 1] + S * V[n + 1][m + 1]) + f * (-C * W[n + 1][m - 1] + S * V[n + 1][m - 1]);
        g.z() += (dn - dm + 1.0) * (-C * V[n + 1][m] - S * W[n + 1][m]);
      }
    }
  }
  return g * earth::kMu / (earth::kRe * earth::kRe);
}

Propagator::Propagator(const Forces& forces, EarthRotationTable rotation) : forces_(forces), rotation_(std::move(rotation)) {
  if (forces.degree < 0 || forces.degree > kDegree) throw std::invalid_argument("the gravity field has degrees 0 to 20");
  if (!(forces.drag >= 0.0) || !(forces.density_scale >= 0.0)) throw std::invalid_argument("drag must not be negative");
}

Vec3 Propagator::acceleration(Time t, const State& s) const {
  const Mat3 to_ecef = j2000_to_ecef(t, rotation_.at(t));
  const Vec3 fixed = to_ecef * s.r;
  Vec3 a = to_ecef.transpose() * gravity(fixed, forces_.degree);
  if (forces_.sun_and_moon) a += tide(s.r, sun_position(t), kMuSun) + tide(s.r, moon_position(t), kMuMoon);
  if (forces_.drag > 0.0) {
    const Vec3 spin = to_ecef.transpose() * Vec3(0.0, 0.0, earth::kOmega);
    const Vec3 wind = s.v - spin.cross(s.r);  // the air turns with the Earth
    a -= 0.5 * forces_.density_scale * air_density(to_geodetic(fixed).alt) * forces_.drag * wind.norm() * wind;
  }
  return a;
}

State Propagator::step(Time t, const State& s, double dt) const {
  const auto slope = [&](double f, const State& at) { return State{at.v, acceleration(t + f * dt, at)}; };
  const auto along = [&](const State& k, double h) { return State{s.r + h * k.r, s.v + h * k.v}; };
  const State k1 = slope(0.0, s), k2 = slope(0.5, along(k1, 0.5 * dt)), k3 = slope(0.5, along(k2, 0.5 * dt)), k4 = slope(1.0, along(k3, dt));
  return {s.r + dt / 6.0 * (k1.r + 2.0 * (k2.r + k3.r) + k4.r), s.v + dt / 6.0 * (k1.v + 2.0 * (k2.v + k3.v) + k4.v)};
}

State Propagator::advance(Time from, const State& s0, Time to, double max_step) const {
  if (!(max_step > 0.0)) throw std::invalid_argument("the step must be positive");
  const double span = to - from;
  const auto steps = static_cast<std::int64_t>(std::ceil(std::abs(span) / max_step));
  State s = s0;
  for (std::int64_t i = 0; i < steps; ++i) {
    const double dt = span / static_cast<double>(steps);
    s = step(from + dt * static_cast<double>(i), s, dt);
  }
  return s;
}

State to_state(const Orbit& o) {
  if (!(o.a > 0.0) || !(o.e >= 0.0 && o.e < 1.0)) throw std::invalid_argument("not a closed orbit");
  const double p = o.a * (1.0 - o.e * o.e), r = p / (1.0 + o.e * std::cos(o.anomaly)), k = std::sqrt(earth::kMu / p);
  const Mat3 turn = (Eigen::AngleAxisd(o.raan, Vec3::UnitZ()) * Eigen::AngleAxisd(o.i, Vec3::UnitX()) * Eigen::AngleAxisd(o.argp, Vec3::UnitZ()))
                        .toRotationMatrix();
  return {turn * Vec3(r * std::cos(o.anomaly), r * std::sin(o.anomaly), 0.0),
          turn * Vec3(-k * std::sin(o.anomaly), k * (o.e + std::cos(o.anomaly)), 0.0)};
}

}  // namespace spacelab
