#pragma once
// Onboard sensors with noise, bias, bias random walk, update rates and latency.
#include "environment.hpp"
#include "rigid_body.hpp"
#include "scene.hpp"

namespace aerosim {

struct ImuParams {
  double rate_hz = 250.0;
  double accel_noise = 0.05;          // m/s^2 (1 sigma per sample)
  double gyro_noise = 0.004;          // rad/s
  double accel_bias = 0.05;           // turn-on bias sigma
  double gyro_bias = 0.003;
  double accel_walk = 0.002;          // bias random walk, per sqrt(s)
  double gyro_walk = 0.0003;
  double accel_range = 16 * kGravity; // saturation
  double gyro_range = deg2rad(2000.0);
};
struct GpsParams {
  double rate_hz = 10.0;
  double horiz_noise = 0.6, vert_noise = 1.0;   // m
  double vel_noise = 0.08;                      // m/s
  double drift_sigma = 0.8, drift_tau = 60.0;   // correlated error
  double latency_s = 0.1;
};
struct BaroParams { double rate_hz = 50.0; double noise = 0.25; };   // m
struct MagParams {
  double rate_hz = 50.0;
  double noise = 0.004;                                              // gauss
  Vec3 field = Vec3(0.20, -0.02, 0.45);                              // Earth field NED, gauss (Ohio)
};

struct ImuSample { double t = 0; Vec3 accel = Vec3::Zero(), gyro = Vec3::Zero(); };
struct GpsSample { double t = 0; double lat = 0, lon = 0, alt = 0; Vec3 vel = Vec3::Zero(); Vec3 ned = Vec3::Zero(); bool fix = false; };
struct BaroSample { double t = 0; double pressure = 101325.0, altitude = 0; };
struct MagSample { double t = 0; Vec3 field = Vec3::Zero(); };

struct SensorParams {
  ImuParams imu;
  GpsParams gps;
  BaroParams baro;
  MagParams mag;
  CameraSpec camera;
  bool gps_enabled = true;      // indoor arenas usually have no GNSS
};

/// The vehicle's sensor suite.  update() is called every physics step and
/// produces new samples at each sensor's own rate.
class SensorSuite {
 public:
  void configure(const SensorParams& p, uint64_t seed, const GeoReference& geo);
  void update(double t, double dt, const RigidBodyState& s, const Vec3& accel_world);
  SensorParams params;
  ImuSample imu;
  GpsSample gps;
  BaroSample baro;
  MagSample mag;
  bool imu_new = false, gps_new = false, baro_new = false, mag_new = false;

 private:
  struct Delayed { double t; RigidBodyState s; };
  GeoReference geo_;
  Rng rng_imu_{1}, rng_gps_{2}, rng_baro_{3}, rng_mag_{4};
  Vec3 accel_bias_ = Vec3::Zero(), gyro_bias_ = Vec3::Zero(), gps_drift_ = Vec3::Zero();
  double next_imu_ = 0, next_gps_ = 0, next_baro_ = 0, next_mag_ = 0;
  std::vector<Delayed> gps_queue_;
};

}  // namespace aerosim
