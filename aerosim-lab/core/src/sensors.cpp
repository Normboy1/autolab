#include "aerosim/sensors.hpp"

namespace aerosim {

void SensorSuite::configure(const SensorParams& p, uint64_t seed, const GeoReference& geo) {
  params = p;
  geo_ = geo;
  rng_imu_ = Rng::derive(seed, "imu");
  rng_gps_ = Rng::derive(seed, "gps");
  rng_baro_ = Rng::derive(seed, "baro");
  rng_mag_ = Rng::derive(seed, "mag");
  for (int i = 0; i < 3; ++i) {
    accel_bias_[i] = rng_imu_.normal(0, p.imu.accel_bias);
    gyro_bias_[i] = rng_imu_.normal(0, p.imu.gyro_bias);
  }
  gps_drift_.setZero();
  next_imu_ = next_gps_ = next_baro_ = next_mag_ = 0.0;
  gps_queue_.clear();
  imu = {};
  gps = {};
  baro = {};
  mag = {};
}

void SensorSuite::update(double t, double dt, const RigidBodyState& s, const Vec3& accel_world) {
  imu_new = gps_new = baro_new = mag_new = false;
  const auto& P = params;
  const double eps = 1e-9;
  // biases wander every step
  for (int i = 0; i < 3; ++i) {
    accel_bias_[i] += rng_imu_.normal(0, P.imu.accel_walk * std::sqrt(dt));
    gyro_bias_[i] += rng_imu_.normal(0, P.imu.gyro_walk * std::sqrt(dt));
  }
  if (t + eps >= next_imu_) {
    next_imu_ += 1.0 / P.imu.rate_hz;
    const Vec3 f = s.q.conjugate() * (accel_world - Vec3(0, 0, kGravity));   // specific force, body
    for (int i = 0; i < 3; ++i) {
      imu.accel[i] = clamp(f[i] + accel_bias_[i] + rng_imu_.normal(0, P.imu.accel_noise), -P.imu.accel_range,
                           P.imu.accel_range);
      imu.gyro[i] = clamp(s.omega[i] + gyro_bias_[i] + rng_imu_.normal(0, P.imu.gyro_noise), -P.imu.gyro_range,
                          P.imu.gyro_range);
    }
    imu.t = t;
    imu_new = true;
  }
  if (P.gps_enabled) {
    const double a = std::exp(-dt / P.gps.drift_tau);
    const double k = P.gps.drift_sigma * std::sqrt(1 - a * a);
    for (int i = 0; i < 3; ++i) gps_drift_[i] = a * gps_drift_[i] + k * rng_gps_.normal() * (i == 2 ? 1.5 : 1.0);
    gps_queue_.push_back({t, s});
    if (t + eps >= next_gps_) {
      next_gps_ += 1.0 / P.gps.rate_hz;
      // report the state from latency_s ago
      size_t k0 = 0;
      while (k0 + 1 < gps_queue_.size() && gps_queue_[k0 + 1].t <= t - P.gps.latency_s) ++k0;
      const RigidBodyState& d = gps_queue_[k0].s;
      gps.ned = d.pos + gps_drift_ +
                Vec3(rng_gps_.normal(0, P.gps.horiz_noise), rng_gps_.normal(0, P.gps.horiz_noise),
                     rng_gps_.normal(0, P.gps.vert_noise));
      geo_.ned_to_geodetic(gps.ned, gps.lat, gps.lon, gps.alt);
      gps.vel = d.vel + Vec3(rng_gps_.normal(0, P.gps.vel_noise), rng_gps_.normal(0, P.gps.vel_noise),
                             rng_gps_.normal(0, P.gps.vel_noise));
      gps.fix = true;
      gps.t = t;
      gps_new = true;
      gps_queue_.erase(gps_queue_.begin(), gps_queue_.begin() + static_cast<long>(k0));
    }
  }
  if (t + eps >= next_baro_) {
    next_baro_ += 1.0 / P.baro.rate_hz;
    const double alt = geo_.alt_m - s.pos.z() + rng_baro_.normal(0, P.baro.noise);
    baro.pressure = Atmosphere::pressure(alt);
    baro.altitude = alt - geo_.alt_m;
    baro.t = t;
    baro_new = true;
  }
  if (t + eps >= next_mag_) {
    next_mag_ += 1.0 / P.mag.rate_hz;
    mag.field = s.q.conjugate() * P.mag.field +
                Vec3(rng_mag_.normal(0, P.mag.noise), rng_mag_.normal(0, P.mag.noise), rng_mag_.normal(0, P.mag.noise));
    mag.t = t;
    mag_new = true;
  }
}

}  // namespace aerosim
