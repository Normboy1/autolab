#pragma once
// Telemetry: one frame per vehicle per log tick, recorded in memory and written
// as JSON Lines or CSV; the same file replays on the timeline.
#include <string>
#include <vector>

#include "math.hpp"

namespace aerosim {

struct TelemetryFrame {
  double t = 0.0;
  int vehicle = 0;
  Vec3 pos = Vec3::Zero(), vel = Vec3::Zero(), acc = Vec3::Zero();
  Quat q = Quat::Identity();
  Vec3 euler = Vec3::Zero();          // roll, pitch, yaw (rad)
  Vec3 omega = Vec3::Zero();
  double airspeed = 0.0, alpha = 0.0, beta = 0.0;
  std::vector<double> rotor_rpm;
  std::vector<double> actuators;
  double battery_v = 0.0, battery_soc = 0.0, battery_a = 0.0;
  Vec3 wind = Vec3::Zero();
  Vec3 imu_accel = Vec3::Zero(), imu_gyro = Vec3::Zero();
  double gps_lat = 0.0, gps_lon = 0.0, gps_alt = 0.0, baro_alt = 0.0;
  double agl = 0.0;                   // height above ground / trees / water (m)
  int lap = 0, next_gate = 0, gates_passed = 0;
  double lap_time = 0.0, race_time = 0.0;
  bool crashed = false, on_ground = false;
  std::string mode;
  double altitude() const { return -pos.z(); }
  double heading_deg() const { double h = rad2deg(euler.z()); return h < 0 ? h + 360.0 : h; }
};

class TelemetryRecorder {
 public:
  void clear() { frames_.clear(); }
  void record(const TelemetryFrame& f) { frames_.push_back(f); }
  const std::vector<TelemetryFrame>& frames() const { return frames_; }
  size_t size() const { return frames_.size(); }
  double duration() const { return frames_.empty() ? 0.0 : frames_.back().t - frames_.front().t; }
  /// Frames of one vehicle.
  std::vector<TelemetryFrame> vehicle(int id) const;
  /// State at time t for replay (linear interpolation, quaternion slerp).
  TelemetryFrame sample(int vehicle, double t) const;
  bool write_jsonl(const std::string& path) const;
  bool write_csv(const std::string& path) const;
  bool load_jsonl(const std::string& path);
  static std::string to_json(const TelemetryFrame& f);

 private:
  std::vector<TelemetryFrame> frames_;
};

}  // namespace aerosim
