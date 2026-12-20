#pragma once
#include <string>

#include "math.hpp"

namespace aerosim {

/// International Standard Atmosphere (troposphere).
struct Atmosphere {
  static double temperature(double alt_m, double offset_k = 0.0) { return 288.15 - 0.0065 * alt_m + offset_k; }
  static double pressure(double alt_m) { return 101325.0 * std::pow(1.0 - 2.25577e-5 * alt_m, 5.25588); }
  static double density(double alt_m, double offset_k = 0.0) {
    return pressure(alt_m) / (287.05 * temperature(alt_m, offset_k));
  }
  static double altitude_from_pressure(double p) { return (1.0 - std::pow(p / 101325.0, 1.0 / 5.25588)) / 2.25577e-5; }
};

/// Weather: physics (wind, turbulence, temperature) plus rendering hints that the
/// renderers (Unreal, headless camera) read.
struct Weather {
  std::string name = "clear";
  Vec3 wind = Vec3::Zero();          // mean wind, NED m/s (direction the air moves to)
  double turbulence = 0.0;           // gust sigma, m/s
  double turbulence_tau = 2.0;       // correlation time, s
  double temperature_offset = 0.0;   // K relative to ISA
  double visibility_m = 20000.0;     // fog
  double precipitation = 0.0;        // 0..1 rain intensity (visual + optional sensor noise)
  double cloud_cover = 0.1;          // 0..1
  double time_of_day_h = 12.0;       // local solar time, drives sun direction and light level
  bool indoor = false;               // indoor arena: no wind, artificial lighting

  static Weather preset(const std::string& name);
  /// Unit vector towards the sun in NED from time of day (simple, lat ~35 deg).
  Vec3 sun_direction() const;
  double sun_intensity() const;
};

/// Mean wind + first-order Gauss-Markov turbulence + transient gusts.
class WindField {
 public:
  WindField() = default;
  WindField(const Weather& w, uint64_t seed) { configure(w, seed); }
  void configure(const Weather& w, uint64_t seed);
  void update(double dt);
  Vec3 velocity() const { return mean_ + turb_ + gust_; }
  void set_gust(const Vec3& g) { gust_ = g; }
  void set_mean(const Vec3& m) { mean_ = m; }
  const Vec3& mean() const { return mean_; }

 private:
  Vec3 mean_ = Vec3::Zero(), turb_ = Vec3::Zero(), gust_ = Vec3::Zero();
  double sigma_ = 0.0, tau_ = 2.0;
  Rng rng_{1};
};

/// Geodetic reference for GPS simulation (flat-Earth tangent plane).
struct GeoReference {
  double lat_deg = 40.0012;     // default origin: a field near Columbus, Ohio
  double lon_deg = -83.0157;
  double alt_m = 230.0;
  void ned_to_geodetic(const Vec3& ned, double& lat, double& lon, double& alt) const {
    constexpr double R = 6378137.0;
    lat = lat_deg + rad2deg(ned.x() / R);
    lon = lon_deg + rad2deg(ned.y() / (R * std::cos(deg2rad(lat_deg))));
    alt = alt_m - ned.z();
  }
};

}  // namespace aerosim
