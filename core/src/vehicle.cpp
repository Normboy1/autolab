#include "aerosim/vehicle.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace aerosim {

const char* to_string(VehicleType t) { return t == VehicleType::Multirotor ? "multirotor" : "fixed_wing"; }

AirData air_data(const RigidBodyState& s, const Vec3& wind) {
  AirData a;
  a.v_body = s.q.conjugate() * (s.vel - wind);
  a.airspeed = a.v_body.norm();
  if (a.airspeed > 1e-3) {
    a.alpha = std::atan2(a.v_body.z(), a.v_body.x());
    a.beta = std::asin(clamp(a.v_body.y() / a.airspeed, -1.0, 1.0));
  }
  return a;
}

// ============================================================================ Vehicle
void Vehicle::reset(const RigidBodyState& s, bool airborne) {
  state = s;
  crashed = false;
  crash_reason.clear();
  on_ground = !airborne && s.pos.z() >= ground_z - 1e-6;
  accel_world.setZero();
  max_impact_speed = 0.0;
  mass_delta_ = 0.0;
  reset_actuator_state(airborne);
}

void Vehicle::crash(const std::string& reason) {
  if (crashed) return;
  crashed = true;
  crash_reason = reason;
}

void Vehicle::step(double dt, const Vec3& wind, double rho, const Vec3& extra_force_world) {
  update_actuators(dt, use_battery ? battery.voltage_factor() : 1.0, wind, rho);
  battery.update(shaft_power(), dt);
  if (crashed) {
    state.vel.setZero();
    state.omega.setZero();
    accel_world.setZero();
    return;
  }
  if (on_ground && !can_lift_off()) {      // resting on the ground without enough lift
    state.vel.setZero();
    state.omega.setZero();
    accel_world.setZero();
    return;
  }
  const Vec3 v0 = state.vel;
  const bool was_on_ground = on_ground;
  MassProperties m = mass_;
  m.mass = mass();
  auto fn = [&](const RigidBodyState& x) {
    Wrench w = loads(x, wind, rho);
    w.force_world += extra_force_world;
    return w;
  };
  rk4_step(state, m, fn, dt);
  ground_contact(was_on_ground, dt);
  accel_world = (state.vel - v0) / dt;
}

void Vehicle::ground_contact(bool was_on_ground, double dt) {
  if (state.pos.z() < ground_z) {
    on_ground = false;
    return;
  }
  if (ground_is_water) {
    state.pos.z() = ground_z;
    crash("ditched in water");
    state.vel.setZero();
    state.omega.setZero();
    on_ground = true;
    return;
  }
  const double impact = state.vel.z();
  const Vec3 e = euler_from_quat(state.q);
  const double tilt = rad2deg(tilt_of(state.q));
  if (!was_on_ground || contact.ground_friction >= 1.0) {
    max_impact_speed = std::max(max_impact_speed, impact);
    if (impact > contact.crash_vertical_speed) {
      crash("ground impact at " + std::to_string(impact).substr(0, 4) + " m/s");
    } else if (tilt > contact.crash_tilt_deg) {
      crash("rolled over on ground contact (tilt " + std::to_string(static_cast<int>(tilt)) + " deg)");
    }
  }
  state.pos.z() = ground_z;
  if (contact.ground_friction >= 1.0) {
    // skids: the airframe settles level and stops (same as flightsim)
    state.q = quat_from_euler(0.0, 0.0, e.z());
    state.vel.setZero();
    state.omega.setZero();
  } else {
    // wheels: rolling friction, no sink, nose may rotate up to the tail-strike limit
    state.vel.z() = std::min(state.vel.z(), 0.0);
    Vec3 vh(state.vel.x(), state.vel.y(), 0.0);
    const double sp = vh.norm();
    const double dv = contact.ground_friction * kGravity * dt;
    if (sp > 1e-9) {
      const Vec3 fwd = state.q * Vec3::UnitX();
      Vec3 dir(fwd.x(), fwd.y(), 0.0);
      dir.normalize();
      const double along = std::max(0.0, vh.dot(dir) - dv);     // wheels: no side slip
      state.vel.x() = dir.x() * along;
      state.vel.y() = dir.y() * along;
    }
    const double pitch = clamp(e.y(), 0.0, deg2rad(contact.max_ground_pitch_deg));
    state.q = quat_from_euler(0.0, pitch, e.z());
    state.omega.x() = 0.0;
    state.omega.z() = 0.0;
    if ((e.y() <= 0.0 && state.omega.y() < 0.0) || (e.y() >= deg2rad(contact.max_ground_pitch_deg) && state.omega.y() > 0.0))
      state.omega.y() = 0.0;
  }
  on_ground = true;
}

// ============================================================================ Multirotor
std::vector<RotorSpec> MultirotorParams::quad_x(double arm_length, double rotor_z) {
  const double d = arm_length / std::sqrt(2.0);
  const int X[4] = {1, -1, 1, -1}, Y[4] = {1, -1, -1, 1}, S[4] = {1, 1, -1, -1};
  std::vector<RotorSpec> r(4);
  for (int i = 0; i < 4; ++i) r[i] = {Vec3(X[i] * d, Y[i] * d, rotor_z), S[i]};
  return r;
}

double GroundEffectParams::ratio(double z, double R, const std::vector<RotorSpec>& rotors, size_t i) const {
  if (!enabled || !(z < std::numeric_limits<double>::infinity()) || R <= 0.0) return 1.0;
  z = std::max(z, min_height_ratio * R);
  double denom = 1.0 - (R / (4.0 * z)) * (R / (4.0 * z));
  if (model == "sanchez_cuevas") {
    // each other rotor j at hub distance d_ij adds R^2 z / (d^2 + 4 z^2)^1.5 / 2 (their quadrotor
    // equation has two neighbours at d with weight 1/2 each and the opposite rotor at sqrt(2) d
    // with 1/2); the body adds 2 K_b R^2 z / (b^2 + 4 z^2)^1.5 with b the rotor-to-opposite-rotor span
    const Vec3 pi(rotors[i].position.x(), rotors[i].position.y(), 0.0);
    const double R2 = R * R, z4 = 4.0 * z * z;
    for (size_t j = 0; j < rotors.size(); ++j) {
      if (j == i) continue;
      const Vec3 pj(rotors[j].position.x(), rotors[j].position.y(), 0.0);
      const double d2 = (pi - pj).squaredNorm();
      denom -= 0.5 * R2 * z / std::pow(d2 + z4, 1.5);
    }
    const double b = 2.0 * pi.norm();
    denom -= 2.0 * body_coeff * R2 * z / std::pow(b * b + z4, 1.5);
  } else if (model != "cheeseman_bennett") {
    throw std::invalid_argument("unknown ground_effect model '" + model + "'");
  }
  return std::min(max_ratio, 1.0 / std::max(denom, 1.0 / max_ratio));
}

double MultirotorParams::arm_length() const {
  double a = 0.0;
  for (const auto& r : rotors) a = std::max(a, Vec3(r.position.x(), r.position.y(), 0.0).norm());
  return a;
}

Multirotor::Multirotor(const MultirotorParams& p) : p_(p) {
  if (p_.rotors.empty()) p_.rotors = MultirotorParams::quad_x(0.225);
  name = p_.name;
  config = p_.name;
  mass_.mass = p_.mass;
  mass_.inertia = p_.inertia;
  contact = p_.contact;
  battery.reset(p_.battery);
  if (p_.prop_model == "table") {
    prop_ = TableProp::load(p_.prop_table);
  } else if (p_.prop_model == "ideal") {
    prop_ = std::make_shared<IdealProp>(p_.max_thrust_per_rotor, p_.motor.max_speed, p_.torque_ratio, p_.prop_diameter);
  } else {
    throw std::invalid_argument("unknown prop_model '" + p_.prop_model + "'");
  }
  motors_.assign(p_.rotors.size(), Motor{p_.motor});
  thrust_.assign(p_.rotors.size(), 0.0);
  torque_.assign(p_.rotors.size(), 0.0);
  actuators_.assign(p_.rotors.size(), 0.0);
  clearance_.assign(p_.rotors.size(), std::numeric_limits<double>::infinity());
  ge_ratio_.assign(p_.rotors.size(), 1.0);
  p_.ground_effect.ratio(1.0, 0.1, p_.rotors, 0);      // reject an unknown model name at construction
}

void Multirotor::set_rotor_clearance(const std::vector<double>& z) {
  for (size_t i = 0; i < clearance_.size(); ++i)
    clearance_[i] = i < z.size() ? z[i] : std::numeric_limits<double>::infinity();
}

double Multirotor::max_rotor_thrust() const { return prop_->evaluate(p_.motor.max_speed, 0.0, 1.225).thrust; }

std::vector<double> Multirotor::rotor_speeds() const {
  std::vector<double> w;
  for (const auto& m : motors_) w.push_back(m.speed);
  return w;
}

void Multirotor::reset_actuator_state(bool hover) {
  double w = 0.0;
  if (hover) {
    const double t = mass() * kGravity / static_cast<double>(motors_.size());
    double lo = 0.0, hi = p_.motor.max_speed;            // bisection on static thrust
    for (int i = 0; i < 60; ++i) {
      const double mid = 0.5 * (lo + hi);
      (prop_->evaluate(mid, 0.0, 1.225).thrust < t ? lo : hi) = mid;
    }
    w = 0.5 * (lo + hi);
  }
  for (auto& m : motors_) m.speed = w;
}

bool Multirotor::can_lift_off() const {
  double t = 0.0;
  for (double x : thrust_) t += x;
  return t >= mass() * kGravity * 0.98;
}

void Multirotor::update_actuators(double dt, double voltage_factor, const Vec3& wind, double rho) {
  const Vec3 va = state.q.conjugate() * (wind - state.vel);   // air velocity relative to body
  shaft_power_ = 0.0;
  for (size_t i = 0; i < motors_.size(); ++i) {
    motors_[i].update(actuators_[i], voltage_factor, dt);
    const PropOutput o = prop_->evaluate(motors_[i].speed, va.z(), rho);
    // ground effect: same rotor speed, more thrust (induced velocity is lower near a surface);
    // torque and power are left as they are, so the motor model is unchanged
    const double R = 0.5 * p_.prop_diameter;
    const double gear = p_.ground_effect.gear_height >= 0.0 ? p_.ground_effect.gear_height : R;
    ge_ratio_[i] = p_.ground_effect.ratio(clearance_[i] + gear, R, p_.rotors, i);
    thrust_[i] = motors_[i].efficiency * o.thrust * ge_ratio_[i];
    torque_[i] = motors_[i].efficiency * o.torque;
    shaft_power_ += motors_[i].efficiency * o.power;
  }
}

Wrench Multirotor::loads(const RigidBodyState& s, const Vec3& wind, double) const {
  Wrench w;
  for (size_t i = 0; i < thrust_.size(); ++i) {
    const Vec3 f(0.0, 0.0, -thrust_[i]);
    w.force_body += f;
    w.torque_body += p_.rotors[i].position.cross(f);
    w.torque_body.z() += p_.rotors[i].spin * torque_[i];
  }
  // generic drag relative to the air mass (world axes, flightsim convention)
  const Vec3 rel = s.vel - wind;
  w.force_world += -p_.drag_linear.cwiseProduct(rel) - p_.drag_quadratic * rel.norm() * rel;
  if (p_.rotor_drag_coeff > 0.0) {
    const Vec3 va = s.q.conjugate() * (wind - s.vel);
    for (size_t i = 0; i < motors_.size(); ++i) {
      const double k = p_.rotor_drag_coeff * motors_[i].speed;
      const Vec3 h(k * va.x(), k * va.y(), 0.0);
      w.force_body += h;
      w.torque_body += p_.rotors[i].position.cross(h);
    }
  }
  w.torque_body -= p_.angular_damping * s.omega;
  return w;
}

// ============================================================================ FixedWing
FixedWingParams::FixedWingParams() {
  inertia << 0.8244, 0.0, -0.1204, 0.0, 1.135, 0.0, -0.1204, 0.0, 1.759;
}

FixedWing::FixedWing(const FixedWingParams& p)
    : p_(p), prop_(p.S_prop, p.C_prop, p.k_motor, p.motor.max_speed), motor_{p.motor} {
  name = p_.name;
  config = p_.name;
  mass_.mass = p_.mass;
  mass_.inertia = p_.inertia;
  contact = p_.contact;
  battery.reset(p_.battery);
  actuators_.assign(4, 0.0);
}

void FixedWing::reset_actuator_state(bool) {
  motor_.speed = 0.0;
  prop_out_ = PropOutput{};
}

void FixedWing::update_actuators(double dt, double voltage_factor, const Vec3& wind, double rho) {
  motor_.update(actuators_[0], voltage_factor, dt);
  const AirData a = air_data(state, wind);
  prop_out_ = prop_.evaluate(motor_.speed, a.v_body.x(), rho);
  prop_out_.thrust *= motor_.efficiency;
}

void FixedWing::lift_drag(double alpha, double& CL, double& CD) const {
  const double M = p_.stall_M, a0 = p_.stall_alpha0;
  const double e1 = std::exp(-M * (alpha - a0)), e2 = std::exp(M * (alpha + a0));
  const double sigma = (1.0 + e1 + e2) / ((1.0 + e1) * (1.0 + e2));
  const double lin = p_.CL0 + p_.CLa * alpha;
  const double sa = std::sin(alpha);
  CL = (1.0 - sigma) * lin + sigma * (2.0 * (alpha >= 0 ? 1.0 : -1.0) * sa * sa * std::cos(alpha));
  const double AR = p_.b * p_.b / p_.S;
  CD = p_.CDp + lin * lin / (kPi * p_.e * AR);
}

Wrench FixedWing::loads(const RigidBodyState& s, const Vec3& wind, double rho) const {
  Wrench w;
  w.force_body.x() += prop_out_.thrust;
  const AirData a = air_data(s, wind);
  const double Va = a.airspeed;
  if (Va > 0.5) {
    const double de = clamp(actuators_[2], -1, 1) * p_.max_deflection;
    const double da = clamp(actuators_[1], -1, 1) * p_.max_deflection;
    const double dr = clamp(actuators_[3], -1, 1) * p_.max_deflection;
    const double qbar = 0.5 * rho * Va * Va;
    const double p = s.omega.x(), q = s.omega.y(), r = s.omega.z();
    const double al = a.alpha, be = a.beta;
    double CL, CD;
    lift_drag(al, CL, CD);
    const double ca = std::cos(al), sa = std::sin(al);
    const double cq = p_.c / (2 * Va), bq = p_.b / (2 * Va);
    // longitudinal: stability-axis lift/drag rotated into body x/z
    const double lift = CL + p_.CLq * cq * q + p_.CLde * de;
    const double drag = CD + p_.CDq * cq * q + p_.CDde * de;
    w.force_body.x() += qbar * p_.S * (-drag * ca + lift * sa);
    w.force_body.z() += qbar * p_.S * (-drag * sa - lift * ca);
    w.force_body.y() += qbar * p_.S *
                        (p_.CY0 + p_.CYb * be + p_.CYp * bq * p + p_.CYr * bq * r + p_.CYda * da + p_.CYdr * dr);
    w.torque_body.x() += qbar * p_.S * p_.b *
                         (p_.Cl0 + p_.Clb * be + p_.Clp * bq * p + p_.Clr * bq * r + p_.Clda * da + p_.Cldr * dr);
    w.torque_body.y() += qbar * p_.S * p_.c * (p_.Cm0 + p_.Cma * al + p_.Cmq * cq * q + p_.Cmde * de);
    w.torque_body.z() += qbar * p_.S * p_.b *
                         (p_.Cn0 + p_.Cnb * be + p_.Cnp * bq * p + p_.Cnr * bq * r + p_.Cnda * da + p_.Cndr * dr);
  }
  return w;
}

}  // namespace aerosim
