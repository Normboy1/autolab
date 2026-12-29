#pragma once
#include <Eigen/Dense>
#include <cstdint>

#include "asp/model.hpp"
#include "asp/scenario.hpp"

namespace asp {

using Vec3 = Eigen::Vector3d;

namespace earth {  // WGS 84; the same values as JSBSim
inline constexpr double kMu = 3.986004418e14;       // m3/s2
inline constexpr double kA = 6378137.0;             // equatorial radius, m
inline constexpr double kF = 1.0 / 298.257223563;   // flattening
inline constexpr double kJ2 = 1.08262982e-3;
inline constexpr double kOmega = 7.292115e-5;       // rad/s
}  // namespace earth

struct Elements {
  double a = 0, e = 0, i = 0, raan = 0, argp = 0, nu = 0;  // m and rad; nu is the true anomaly
};

struct OrbitState {
  Vec3 r = Vec3::Zero(), v = Vec3::Zero();  // ECI, m and m/s
};

struct Geodetic {
  double lat = 0, lon = 0, alt = 0;
};

[[nodiscard]] OrbitState to_state(const Elements& el);
[[nodiscard]] Elements to_elements(const OrbitState& s);
// The two-body orbit after dt, from Kepler's equation.
[[nodiscard]] OrbitState kepler(const OrbitState& s, double dt);
[[nodiscard]] Vec3 gravity(const Vec3& r, bool j2);
[[nodiscard]] OrbitState rk4(const OrbitState& s, double dt, bool j2);
// Energy per kilogram, J2 included on request.
[[nodiscard]] double energy(const OrbitState& s, bool j2);
[[nodiscard]] Vec3 eci_to_ecef(const Vec3& r, double t);
[[nodiscard]] Geodetic to_geodetic(const Vec3& ecef);
[[nodiscard]] Vec3 to_ecef(const Geodetic& g);

// A point mass in orbit. Its attitude is prescribed, not simulated: it always faces the Earth.
class Spacecraft final : public Model {
 public:
  explicit Spacecraft(const SpacecraftSpec& spec);
  void step() override;
  [[nodiscard]] VehicleState state() const override;
  [[nodiscard]] std::uint32_t rate_hz() const override { return rate_hz_; }
  [[nodiscard]] const OrbitState& orbit() const { return s_; }

 private:
  std::uint32_t rate_hz_;
  bool j2_;
  OrbitState s_;
  std::uint64_t steps_ = 0;
};

}  // namespace asp
