#include "aerosim/control.hpp"

#include <algorithm>

namespace aerosim {

const char* to_string(FlightMode m) {
  switch (m) {
    case FlightMode::Rate: return "rate";
    case FlightMode::Angle: return "angle";
    case FlightMode::AltHold: return "althold";
    case FlightMode::Velocity: return "velocity";
    case FlightMode::Position: return "position";
    case FlightMode::Manual: return "manual";
    case FlightMode::Stabilized: return "stabilized";
    case FlightMode::Autopilot: return "autopilot";
    case FlightMode::Ctbr: return "ctbr";
    case FlightMode::AttitudeThrust: return "attitude_thrust";
  }
  return "?";
}

FlightMode flight_mode_from_string(const std::string& s) {
  for (FlightMode m : {FlightMode::Rate, FlightMode::Angle, FlightMode::AltHold, FlightMode::Velocity,
                       FlightMode::Position, FlightMode::Manual, FlightMode::Stabilized, FlightMode::Autopilot,
                       FlightMode::Ctbr, FlightMode::AttitudeThrust})
    if (s == to_string(m)) return m;
  return FlightMode::Angle;
}

// ============================================================================ multirotor
MultirotorController::MultirotorController(const Multirotor& v) { configure(v); }

void MultirotorController::configure(const Multirotor& v) {
  const auto& p = v.params();
  const size_t n = p.rotors.size();
  Eigen::MatrixXd A(4, static_cast<Eigen::Index>(n));
  for (size_t i = 0; i < n; ++i) {
    const auto& r = p.rotors[i];
    const auto c = static_cast<Eigen::Index>(i);
    A(0, c) = 1.0;
    A(1, c) = -r.position.y();
    A(2, c) = r.position.x();
    A(3, c) = r.spin * p.torque_ratio;
  }
  alloc_pinv_ = A.completeOrthogonalDecomposition().pseudoInverse();
  tmax_ = v.max_rotor_thrust();
  hover_thrust_ = p.mass * kGravity;
  reset();
}

void MultirotorController::reset() {
  rate_int_.setZero();
  vel_int_.setZero();
  alt_valid_ = false;
}

std::vector<double> MultirotorController::allocate(const Multirotor& v, double thrust, const Vec3& torque) const {
  // Priority (as in PX4 / flightsim's reference mixer): roll/pitch > collective thrust > yaw.
  const Eigen::VectorXd col = alloc_pinv_.col(0) * thrust;
  Eigen::VectorXd rp = alloc_pinv_.col(1) * torque.x() + alloc_pinv_.col(2) * torque.y();
  const Eigen::VectorXd yw = alloc_pinv_.col(3) * torque.z();
  const double span = rp.maxCoeff() - rp.minCoeff();
  if (span > tmax_) rp *= tmax_ / span;
  // shift the collective so roll/pitch fit in [0, tmax]
  Eigen::VectorXd t = col + rp;
  double shift = 0.0;
  if (t.maxCoeff() > tmax_) shift = tmax_ - t.maxCoeff();
  if (t.minCoeff() + shift < 0.0) shift = -t.minCoeff();
  t.array() += shift;
  // largest yaw fraction that keeps every rotor in range
  double k = 1.0;
  for (Eigen::Index i = 0; i < t.size(); ++i) {
    if (yw[i] > 1e-12) k = std::min(k, (tmax_ - t[i]) / yw[i]);
    else if (yw[i] < -1e-12) k = std::min(k, (0.0 - t[i]) / yw[i]);
  }
  t += clamp(k, 0.0, 1.0) * yw;
  const double vf = v.use_battery ? std::max(0.3, v.battery.voltage_factor()) : 1.0;
  std::vector<double> u(static_cast<size_t>(t.size()));
  for (Eigen::Index i = 0; i < t.size(); ++i)
    u[static_cast<size_t>(i)] = clamp(std::sqrt(clamp(t[i], 0.0, tmax_) / tmax_) / vf, 0.0, 1.0);
  return u;
}

Vec3 MultirotorController::rate_loop(const Multirotor& v, const Vec3& rate_cmd, double dt) {
  const Mat3& I = v.params().inertia;
  const Vec3 w = v.state.omega;
  const Vec3 err = rate_cmd - w;
  if (v.on_ground) rate_int_.setZero();      // no integrator wind-up while sitting on the skids
  else rate_int_ += err * dt;
  rate_int_ = rate_int_.cwiseMax(Vec3::Constant(-0.5)).cwiseMin(Vec3::Constant(0.5));
  rate_sp = rate_cmd;
  return I * (gains.rate_kp.cwiseProduct(err) + gains.rate_ki.cwiseProduct(rate_int_)) + w.cross(I * w);
}

Vec3 MultirotorController::attitude_to_rates(const Quat& q, const Quat& q_sp) const {
  Quat e = q.conjugate() * q_sp;
  if (e.w() < 0) e.coeffs() *= -1.0;
  return 2.0 * gains.att_kp * e.vec();
}

void MultirotorController::accel_to_attitude(const Multirotor& v, const Vec3& acc_sp, double yaw, Quat& q_sp,
                                             double& thrust) const {
  const double m = v.params().mass;
  Vec3 f = m * acc_sp - Vec3(0, 0, m * kGravity);     // required thrust force, NED
  if (f.z() > -0.1 * m * kGravity) f.z() = -0.1 * m * kGravity;
  const double max_tan = std::tan(deg2rad(gains.max_tilt_deg));
  const double horiz = std::hypot(f.x(), f.y());
  if (horiz > -f.z() * max_tan) {
    const double s = -f.z() * max_tan / horiz;
    f.x() *= s;
    f.y() *= s;
  }
  const Vec3 zb = -f.normalized();
  const Vec3 xc(std::cos(yaw), std::sin(yaw), 0.0);
  const Vec3 yb = zb.cross(xc).normalized();
  const Vec3 xb = yb.cross(zb);
  Mat3 R;
  R.col(0) = xb;
  R.col(1) = yb;
  R.col(2) = zb;
  q_sp = Quat(R);
  const Vec3 body_up = -(v.state.q * Vec3::UnitZ());   // current thrust direction
  thrust = f.norm() * std::max(0.2, body_up.dot(-zb));
}

std::vector<double> MultirotorController::update(const Multirotor& v, FlightMode mode, const PilotInput& in,
                                                 const Setpoint& sp, double dt) {
  const auto& g = gains;
  const RigidBodyState& s = v.state;
  const Vec3 eul = euler_from_quat(s.q);
  Vec3 rates = Vec3::Zero();
  double thrust = 0.0;
  const double total_max = tmax_ * static_cast<double>(v.params().rotors.size());

  auto expo = [&](double x) { return (1.0 - g.rate_expo) * x + g.rate_expo * x * x * x; };
  if (mode != FlightMode::AltHold) alt_valid_ = false;

  switch (mode) {
    case FlightMode::Rate: {
      rates = Vec3(expo(in.roll) * deg2rad(g.max_rate_deg), expo(in.pitch) * deg2rad(g.max_rate_deg),
                   expo(in.yaw) * deg2rad(g.max_yaw_rate_deg));
      thrust = clamp(in.throttle, 0.0, 1.0) * total_max;
      break;
    }
    case FlightMode::Ctbr: {
      const double mr = deg2rad(g.max_rate_deg), my = deg2rad(g.max_yaw_rate_deg);
      rates = Vec3(clamp(sp.body_rates.x(), -mr, mr), clamp(sp.body_rates.y(), -mr, mr), clamp(sp.body_rates.z(), -my, my));
      thrust = clamp(sp.thrust, 0.0, 1.0) * total_max;
      break;
    }
    case FlightMode::AttitudeThrust: {
      att_sp = sp.attitude.normalized();
      rates = attitude_to_rates(s.q, att_sp);
      thrust = clamp(sp.thrust, 0.0, 1.0) * total_max;
      break;
    }
    case FlightMode::Angle:
    case FlightMode::AltHold: {
      const double t = deg2rad(g.max_tilt_deg);
      att_sp = quat_from_euler(in.roll * t, in.pitch * t, eul.z());
      rates = attitude_to_rates(s.q, att_sp);
      rates.z() = in.yaw * deg2rad(g.max_yaw_rate_deg);
      if (mode == FlightMode::Angle) {
        thrust = clamp(in.throttle, 0.0, 1.0) * total_max;
      } else {
        if (!alt_valid_) { alt_sp_ = -s.pos.z(); alt_valid_ = true; vel_int_.setZero(); }
        double stick = (clamp(in.throttle, 0.0, 1.0) - 0.5) * 2.0;
        if (std::abs(stick) < 0.1) stick = 0.0;
        const double climb = stick * g.max_climb;
        alt_sp_ += climb * dt;
        const double vz_sp = -climb - 1.5 * (alt_sp_ - (-s.pos.z()));
        const double ez = vz_sp - s.vel.z();
        vel_int_.z() = clamp(vel_int_.z() + ez * dt, -3.0, 3.0);
        const double az = g.vel_kp * ez + g.vel_ki * vel_int_.z();
        const double tilt_c = std::max(0.5, std::cos(eul.x()) * std::cos(eul.y()));
        thrust = clamp(v.params().mass * (kGravity - az) / tilt_c, 0.0, total_max);
      }
      break;
    }
    case FlightMode::Velocity:
    case FlightMode::Position: {
      Vec3 vsp = sp.velocity;
      if (mode == FlightMode::Position) {
        vsp += g.pos_kp * (sp.position - s.pos);
        const double n = vsp.norm();
        if (n > g.max_speed) vsp *= g.max_speed / n;
      }
      vel_sp = vsp;
      const Vec3 err = vsp - s.vel;
      if (v.on_ground) vel_int_.setZero();
      vel_int_ = (vel_int_ + err * dt).cwiseMax(Vec3::Constant(-3.0)).cwiseMin(Vec3::Constant(3.0));
      const Vec3 acc = g.vel_kp * err + g.vel_ki * vel_int_;
      accel_to_attitude(v, acc, sp.yaw, att_sp, thrust);
      thrust = clamp(thrust, 0.0, total_max);
      rates = attitude_to_rates(s.q, att_sp);
      break;
    }
    default:
      break;
  }
  thrust_sp = thrust;
  if (v.on_ground) rates = Vec3::Zero();      // take off level; attitude control starts once airborne
  const Vec3 tau = rate_loop(v, rates, dt);
  return allocate(v, thrust, tau);
}

// ============================================================================ fixed wing
void FixedWingController::reset() {
  alt_int_ = 0.0;
  speed_int_ = 0.0;
}

std::vector<double> FixedWingController::update(const FixedWing& v, FlightMode mode, const PilotInput& in,
                                                const Setpoint& sp, const Vec3& wind, double dt) {
  const auto& g = gains;
  const RigidBodyState& s = v.state;
  const Vec3 e = euler_from_quat(s.q);
  const double p = s.omega.x(), q = s.omega.y(), r = s.omega.z();
  double throttle = in.throttle;
  if (mode == FlightMode::Manual) {
    return {clamp(in.throttle, 0, 1), clamp(in.roll, -1, 1), clamp(-in.pitch, -1, 1), clamp(-in.yaw, -1, 1)};
  }
  if (mode == FlightMode::Autopilot) {
    const double course = std::atan2(s.vel.y(), s.vel.x());
    roll_sp = clamp(g.course_kp * wrap_pi(sp.heading - course), -deg2rad(g.max_roll_deg), deg2rad(g.max_roll_deg));
    const double alt_err = sp.altitude - (-s.pos.z());
    alt_int_ = clamp(alt_int_ + alt_err * dt, -50.0, 50.0);
    const double turn = g.turn_pitch * (1.0 / std::max(0.5, std::cos(e.x())) - 1.0);   // hold altitude in banks
    pitch_sp = clamp(g.alt_kp * alt_err + g.alt_ki * alt_int_ + turn, -deg2rad(g.max_pitch_deg),
                     deg2rad(g.max_pitch_deg));
    const double va = air_data(s, wind).airspeed;
    const double sp_err = sp.airspeed - va;
    speed_int_ = clamp(speed_int_ + sp_err * dt, -20.0, 20.0);
    throttle = clamp(g.trim_throttle + g.speed_kp * sp_err + g.speed_ki * speed_int_, 0.0, 1.0);
  } else {   // stabilized
    roll_sp = in.roll * deg2rad(g.max_roll_deg);
    pitch_sp = in.pitch * deg2rad(g.max_pitch_deg);
  }
  const double rad_to_cmd = 1.0 / v.params().max_deflection;
  const double aileron = clamp((g.roll_kp * (roll_sp - e.x()) - g.roll_kd * p) * rad_to_cmd * 0.25, -1, 1);
  const double elevator =
      clamp(-(g.pitch_kp * (pitch_sp - e.y()) - g.pitch_kd * q) * rad_to_cmd * 0.25 + g.trim_elevator, -1, 1);
  const double rudder = clamp(g.yaw_damper * r - (mode == FlightMode::Stabilized ? in.yaw : 0.0), -1, 1);
  return {throttle, aileron, elevator, rudder};
}

}  // namespace aerosim
