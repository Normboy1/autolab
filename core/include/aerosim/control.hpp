#pragma once
// Flight control shared by manual flight, autopilots and Python experiments.
#include <string>
#include <vector>

#include "vehicle.hpp"

namespace aerosim {

/// Pilot sticks (keyboard, gamepad, FPV radio, Python).  Mode-2 layout.
struct PilotInput {
  double throttle = 0.0;   // 0..1 (rate/angle modes); climb command -1..1 maps from it in alt-hold
  double roll = 0.0;       // -1..1, right positive
  double pitch = 0.0;      // -1..1, nose up positive (stick back)
  double yaw = 0.0;        // -1..1, nose right positive
};

/// Autonomous setpoints (velocity / position modes, fixed-wing autopilot).
struct Setpoint {
  Vec3 position = Vec3::Zero();   // NED
  Vec3 velocity = Vec3::Zero();   // NED
  double yaw = 0.0;               // rad
  double airspeed = 25.0;         // fixed-wing, m/s
  double altitude = 50.0;         // fixed-wing, m above origin
  double heading = 0.0;           // fixed-wing course, rad
  // direct inner-loop commands (MAVLink SET_ATTITUDE_TARGET, RL policies)
  Vec3 body_rates = Vec3::Zero();      // rad/s, FRD (ctbr mode)
  Quat attitude = Quat::Identity();    // body -> NED (attitude_thrust mode)
  double thrust = 0.0;                 // collective thrust, 0..1 of the maximum (ctbr, attitude_thrust)
};

enum class FlightMode { Rate, Angle, AltHold, Velocity, Position, Manual, Stabilized, Autopilot,
                        Ctbr,              // collective thrust + body rates (setpoint.thrust, setpoint.body_rates)
                        AttitudeThrust };  // attitude quaternion + collective thrust (setpoint.attitude, setpoint.thrust)
const char* to_string(FlightMode m);
FlightMode flight_mode_from_string(const std::string& s);

struct MultirotorGains {
  Vec3 rate_kp = Vec3(18.0, 18.0, 8.0);     // 1/s, multiplied by inertia (scale-free)
  Vec3 rate_ki = Vec3(4.0, 4.0, 1.0);
  double att_kp = 7.0;                      // 1/s
  double vel_kp = 2.2, vel_ki = 0.4;        // velocity loop
  double pos_kp = 1.0;
  double max_tilt_deg = 40.0;               // angle / velocity modes
  double max_rate_deg = 540.0;              // rate mode full stick (roll, pitch)
  double max_yaw_rate_deg = 200.0;
  double rate_expo = 0.4;
  double max_climb = 3.0;                   // alt-hold full stick, m/s
  double max_speed = 12.0;                  // position mode, m/s
};

/// Cascaded multirotor controller: position -> velocity -> attitude -> rate ->
/// control allocation (pseudo-inverse of the rotor geometry, any rotor count).
class MultirotorController {
 public:
  MultirotorController() = default;
  explicit MultirotorController(const Multirotor& v);
  void configure(const Multirotor& v);
  void reset();
  std::vector<double> update(const Multirotor& v, FlightMode mode, const PilotInput& in, const Setpoint& sp, double dt);
  /// Last internal setpoints (telemetry overlays).
  Vec3 rate_sp = Vec3::Zero();
  Quat att_sp = Quat::Identity();
  Vec3 vel_sp = Vec3::Zero();
  double thrust_sp = 0.0;
  MultirotorGains gains;

 private:
  std::vector<double> allocate(const Multirotor& v, double thrust, const Vec3& torque) const;
  Vec3 rate_loop(const Multirotor& v, const Vec3& rate_cmd, double dt);
  Vec3 attitude_to_rates(const Quat& q, const Quat& q_sp) const;
  void accel_to_attitude(const Multirotor& v, const Vec3& acc_sp, double yaw, Quat& q_sp, double& thrust) const;
  Eigen::MatrixXd alloc_pinv_;
  double tmax_ = 1.0;
  double hover_thrust_ = 1.0;
  Vec3 rate_int_ = Vec3::Zero(), vel_int_ = Vec3::Zero();
  double alt_sp_ = 0.0;
  bool alt_valid_ = false;
};

struct FixedWingGains {
  double roll_kp = 1.2, roll_kd = 0.15;
  double pitch_kp = 2.0, pitch_kd = 0.3;
  double yaw_damper = 0.6;
  double alt_kp = 0.05, alt_ki = 0.006;      // rad of pitch per m
  double turn_pitch = 0.6;                   // extra pitch (rad) per (1/cos(bank) - 1) in turns
  double course_kp = 1.2;                    // rad of roll per rad of course error
  double speed_kp = 0.12, speed_ki = 0.04;   // throttle per m/s
  double max_roll_deg = 35.0, max_pitch_deg = 25.0;
  double trim_throttle = 0.6, trim_elevator = 0.0;
};

/// Successive-loop-closure fixed-wing autopilot (Beard & McLain ch. 6):
/// manual (direct surfaces), stabilized (sticks command bank/pitch) and autopilot
/// (airspeed, altitude and course hold).
class FixedWingController {
 public:
  void reset();
  std::vector<double> update(const FixedWing& v, FlightMode mode, const PilotInput& in, const Setpoint& sp,
                             const Vec3& wind, double dt);
  FixedWingGains gains;
  double roll_sp = 0.0, pitch_sp = 0.0;

 private:
  double alt_int_ = 0.0, speed_int_ = 0.0;
};

}  // namespace aerosim
