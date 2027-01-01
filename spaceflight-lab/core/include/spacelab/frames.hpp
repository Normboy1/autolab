#pragma once
#include <Eigen/Dense>
#include <istream>
#include <vector>

#include "spacelab/time.hpp"

namespace spacelab {

using Vec3 = Eigen::Vector3d;
using Mat3 = Eigen::Matrix3d;

// Metres, seconds, radians and kilograms everywhere. Three frames:
//   J2000 (EME2000)  fixed in space; forces are integrated here, and NASA publishes the station's trajectory in it
//   TEME             the frame of the SGP4 model: true equator and mean equinox of date
//   ECEF (ITRF)      turns with the Earth
struct State {
  Vec3 r = Vec3::Zero(), v = Vec3::Zero();
};

struct Geodetic {
  double lat = 0, lon = 0, alt = 0;  // WGS 84
};

namespace earth {
inline constexpr double kMu = 3.986004415e14;     // EGM96, m3/s2
inline constexpr double kRe = 6378136.3;          // EGM96 reference radius, m
inline constexpr double kA = 6378137.0;           // WGS 84 equatorial radius, m
inline constexpr double kF = 1.0 / 298.257223563;
inline constexpr double kOmega = 7.292115146706979e-5;  // rad/s
}  // namespace earth

// Measured irregularities of the Earth's rotation, from the International Earth Rotation Service.
struct EarthRotation {
  double dut1 = 0;        // UT1 - UTC, s
  double xp = 0, yp = 0;  // position of the pole, rad
};

class EarthRotationTable {
 public:
  EarthRotationTable() = default;
  // Reads CelesTrak's EOP CSV. Throws std::runtime_error if no line can be used.
  static EarthRotationTable read(std::istream& in);
  // Interpolated by day. Outside the table, and with no table, all zero: up to 420 m of error along the equator.
  [[nodiscard]] EarthRotation at(Time t) const;
  [[nodiscard]] bool covers(Time t) const;

 private:
  struct Row {
    std::int64_t day;
    EarthRotation e;
  };
  std::vector<Row> rows_;  // consecutive days
};

struct Nutation {
  double dpsi, deps, eps;  // in longitude, in obliquity, mean obliquity
};
[[nodiscard]] Nutation nutation(Time t);
[[nodiscard]] double gmst(Time t, double dut1);              // Greenwich mean sidereal time, IAU 1982, 0 to 2 pi
[[nodiscard]] Mat3 precession(Time t);                       // J2000 to mean of date, IAU 1976
[[nodiscard]] Mat3 j2000_to_teme(Time t);                    // turns coordinates from one frame into the other
[[nodiscard]] Mat3 teme_to_ecef(Time t, const EarthRotation& e);
[[nodiscard]] Mat3 j2000_to_ecef(Time t, const EarthRotation& e);

[[nodiscard]] State rotate(const Mat3& m, const State& s);
[[nodiscard]] Geodetic to_geodetic(const Vec3& ecef);
[[nodiscard]] Vec3 to_ecef(const Geodetic& g);

}  // namespace spacelab
