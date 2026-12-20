#include "aerosim/environment.hpp"

namespace aerosim {

Weather Weather::preset(const std::string& name) {
  Weather w;
  w.name = name;
  if (name == "clear") {
  } else if (name == "breezy") {
    w.wind = {2.0, 3.0, 0.0}; w.turbulence = 0.6; w.cloud_cover = 0.3;
  } else if (name == "windy") {
    w.wind = {5.0, 4.0, 0.0}; w.turbulence = 1.5; w.cloud_cover = 0.5;
  } else if (name == "fog") {
    w.wind = {0.5, 0.5, 0.0}; w.visibility_m = 120.0; w.cloud_cover = 1.0; w.time_of_day_h = 8.0;
  } else if (name == "rain") {
    w.wind = {3.0, -2.0, 0.5}; w.turbulence = 1.0; w.precipitation = 0.7; w.visibility_m = 800.0; w.cloud_cover = 0.95;
  } else if (name == "dusk") {
    w.time_of_day_h = 19.3; w.wind = {1.0, 0.0, 0.0}; w.cloud_cover = 0.2;
  } else if (name == "indoor") {
    w.indoor = true; w.cloud_cover = 0.0;
  } else {
    w.name = "clear";
  }
  return w;
}

Vec3 Weather::sun_direction() const {
  // Sun rises in the east at 6 h, sets in the west at 18 h, peaks at 55 deg elevation to the south.
  const double h = (time_of_day_h - 6.0) / 12.0 * kPi;           // 0..pi over the day
  const double elev = std::sin(h) * deg2rad(55.0);
  const double az = deg2rad(90.0) + h;                           // east -> south -> west
  return Vec3(std::cos(elev) * std::cos(az), std::cos(elev) * std::sin(az), -std::sin(elev)).normalized();
}

double Weather::sun_intensity() const {
  if (indoor) return 0.0;
  const double elev = -sun_direction().z();
  return clamp(elev * 3.0, 0.0, 1.0) * (1.0 - 0.6 * cloud_cover);
}

void WindField::configure(const Weather& w, uint64_t seed) {
  mean_ = w.indoor ? Vec3::Zero() : w.wind;
  sigma_ = w.indoor ? 0.0 : w.turbulence;
  tau_ = w.turbulence_tau;
  turb_.setZero();
  gust_.setZero();
  rng_ = Rng::derive(seed, "wind");
}

void WindField::update(double dt) {
  if (sigma_ <= 0.0) return;
  const double k = std::sqrt(2.0 * dt / tau_) * sigma_;
  for (int i = 0; i < 3; ++i) {
    const double scale = i == 2 ? 0.5 : 1.0;
    turb_[i] += -turb_[i] / tau_ * dt + k * scale * rng_.normal();
  }
}

}  // namespace aerosim
