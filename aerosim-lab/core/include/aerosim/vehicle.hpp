#pragma once
#include <memory>
#include <string>
#include <vector>

#include "propulsion.hpp"
#include "rigid_body.hpp"

namespace aerosim {

enum class VehicleType { Multirotor, FixedWing };
const char* to_string(VehicleType t);

struct ContactParams {
  double radius = 0.3;                 // collision sphere, m
  double crash_vertical_speed = 3.0;   // m/s touchdown that destroys the vehicle
  double crash_tilt_deg = 60.0;        // touching down beyond this tilt = rollover
  double ground_friction = 1.0;        // >= 1: sticks on contact (multirotor); < 1: rolling friction (wheels)
  double max_ground_pitch_deg = 15.0;  // tail-strike limit while rolling
};

/// Air data relative to the body (used by aero models, sensors and telemetry).
struct AirData {
  Vec3 v_body = Vec3::Zero();   // air-relative velocity of the vehicle, body axes (u, v, w)
  double airspeed = 0.0, alpha = 0.0, beta = 0.0;
};
AirData air_data(const RigidBodyState& s, const Vec3& wind);

/// Shared vehicle base: rigid body, battery, actuators, ground contact.
class Vehicle {
 public:
  virtual ~Vehicle() = default;
  virtual VehicleType type() const = 0;
  virtual size_t num_actuators() const = 0;
  /// Actuator commands: multirotor = motor commands [0,1]; fixed-wing =
  /// [throttle 0..1, aileron, elevator, rudder -1..1].
  void set_actuators(const std::vector<double>& u) { actuators_ = u; actuators_.resize(num_actuators(), 0.0); }
  const std::vector<double>& actuators() const { return actuators_; }

  /// One fixed physics step: actuators -> loads -> RK4 -> ground contact -> battery.
  void step(double dt, const Vec3& wind, double rho, const Vec3& extra_force_world = Vec3::Zero());
  /// Loads at an (intermediate) state with actuator outputs frozen for the step.
  virtual Wrench loads(const RigidBodyState& s, const Vec3& wind, double rho) const = 0;
  /// Motor dynamics and anything else held constant over one step.
  virtual void update_actuators(double dt, double voltage_factor, const Vec3& wind, double rho) = 0;
  virtual double shaft_power() const = 0;
  virtual std::vector<double> rotor_speeds() const = 0;
  virtual void reset_actuator_state(bool hover) = 0;

  void reset(const RigidBodyState& s, bool airborne);
  void crash(const std::string& reason);
  void set_mass_delta(double dm) { mass_delta_ = dm; }
  double mass() const { return mass_.mass + mass_delta_; }
  const MassProperties& mass_properties() const { return mass_; }
  void set_mass_properties(const MassProperties& m) { mass_ = m; }

  std::string name = "vehicle";
  std::string config = "";
  RigidBodyState state;
  ContactParams contact;
  Battery battery;
  bool use_battery = true;               // false: constant full voltage (validation, unit tests)
  bool crashed = false;
  bool on_ground = true;
  /// NED z of the ground under the vehicle (0 on flat worlds; the simulation sets it from the terrain).
  double ground_z = 0.0;
  /// The ground under the vehicle is water: touching it is a crash.
  bool ground_is_water = false;
  std::string crash_reason;
  Vec3 accel_world = Vec3::Zero();      // last step's mean acceleration (incl. gravity effect)
  double max_impact_speed = 0.0;

 protected:
  MassProperties mass_;
  double mass_delta_ = 0.0;
  std::vector<double> actuators_;
  void ground_contact(bool was_on_ground, double dt);
  virtual bool can_lift_off() const = 0;
};

// ----------------------------------------------------------------------------- multirotor
struct RotorSpec {
  Vec3 position = Vec3::Zero();   // hub position, body FRD, m
  int spin = 1;                   // +1 = CCW (seen from above) -> +yaw reaction torque
};

/// Rotor ground effect: more thrust at the same rotor speed when a surface is close below.
///   cheeseman_bennett  T_IGE/T_OGE = 1 / (1 - (R / 4z)^2), per rotor (Cheeseman & Bennett, ARC R&M 3021, 1955)
///   sanchez_cuevas     adds the neighbouring rotors' and the body's terms of Sanchez-Cuevas, Heredia
///                      & Ollero, "Characterization of the Aerodynamic Ground Effect and Its Influence
///                      in Multirotor Control", Int. J. Aerospace Eng. 2017, generalised to any layout
/// z is each rotor hub's clear height above whatever is below it (terrain, water, pads, boxes).
struct GroundEffectParams {
  bool enabled = true;
  std::string model = "cheeseman_bennett";   // or "sanchez_cuevas"
  double body_coeff = 2.0;                   // K_b in Sanchez-Cuevas (about 2 in their tests)
  double min_height_ratio = 0.5;             // z is floored at this many rotor radii (the models diverge at z -> R/4)
  double max_ratio = 1.6;                    // cap on T_IGE / T_OGE
  /// Landing-gear height (m): the lab rests a vehicle with its origin on the ground, so this
  /// is added to the measured clearance to put the rotors where the real gear holds them.
  /// Negative means "use the rotor radius" (the default for vehicles that do not give it).
  double gear_height = -1.0;
  /// T_IGE / T_OGE for rotor i of a vehicle with these rotors, hub height z (m) and rotor radius R (m).
  double ratio(double z, double R, const std::vector<RotorSpec>& rotors, size_t i) const;
};

struct MultirotorParams {
  std::string name = "generic_quad";
  double mass = 1.5;
  Mat3 inertia = Vec3(0.029, 0.029, 0.055).asDiagonal();
  std::vector<RotorSpec> rotors;
  MotorParams motor;
  std::string prop_model = "ideal";     // "ideal" | "table"
  std::string prop_table;               // path to UIUC-format JSON when prop_model = table
  double max_thrust_per_rotor = 8.0;    // N (ideal model; also the controller's nominal value)
  double torque_ratio = 0.016;          // Q/T, m
  double prop_diameter = 0.254;
  Vec3 drag_linear = Vec3(0.25, 0.25, 0.35);   // N/(m/s), world axes (flightsim convention)
  double drag_quadratic = 0.02;                // N/(m/s)^2
  double angular_damping = 0.004;              // N m/(rad/s)
  double rotor_drag_coeff = 0.0;               // in-plane H-force, N/((m/s)(rad/s))
  GroundEffectParams ground_effect;
  BatteryParams battery;
  ContactParams contact;
  double arm_length() const;
  /// PX4 quad-X layout (flightsim motor order FR, RL, FL, RR).
  static std::vector<RotorSpec> quad_x(double arm_length, double rotor_z = 0.0);
};

class Multirotor final : public Vehicle {
 public:
  explicit Multirotor(const MultirotorParams& p);
  VehicleType type() const override { return VehicleType::Multirotor; }
  size_t num_actuators() const override { return p_.rotors.size(); }
  Wrench loads(const RigidBodyState& s, const Vec3& wind, double rho) const override;
  void update_actuators(double dt, double voltage_factor, const Vec3& wind, double rho) override;
  double shaft_power() const override { return shaft_power_; }
  std::vector<double> rotor_speeds() const override;
  void reset_actuator_state(bool hover) override;
  const MultirotorParams& params() const { return p_; }
  const std::vector<double>& thrusts() const { return thrust_; }
  Motor& motor(size_t i) { return motors_[i]; }
  /// Static thrust of one rotor at full command (N), from the prop model.
  double max_rotor_thrust() const;
  /// Clear height below each rotor hub (m; infinity when nothing is within range). The simulation
  /// sets this every step from the scene; ground effect uses it.
  void set_rotor_clearance(const std::vector<double>& z);
  const std::vector<double>& rotor_clearance() const { return clearance_; }
  /// Current T_IGE / T_OGE of each rotor (1 = out of ground effect).
  const std::vector<double>& ground_effect_ratios() const { return ge_ratio_; }
  GroundEffectParams& ground_effect() { return p_.ground_effect; }
  /// Range below a rotor worth checking for ground effect (m): beyond this the effect is under 0.1 %.
  double ground_effect_range() const { return 4.0 * p_.prop_diameter; }

 private:
  bool can_lift_off() const override;
  MultirotorParams p_;
  std::shared_ptr<PropModel> prop_;
  std::vector<Motor> motors_;
  std::vector<double> thrust_, torque_;
  std::vector<double> clearance_, ge_ratio_;
  double shaft_power_ = 0.0;
};

// ----------------------------------------------------------------------------- fixed wing
/// Linear-coefficient fixed-wing aerodynamics with a flat-plate stall blend, the
/// model of Beard & McLain, "Small Unmanned Aircraft: Theory and Practice" (2012).
struct FixedWingParams {
  std::string name = "aerosonde";
  double mass = 13.5;
  Mat3 inertia;
  double S = 0.55, b = 2.8956, c = 0.18994, e = 0.9;
  double CL0 = 0.28, CLa = 3.45, CLq = 0.0, CLde = -0.36;
  double CD0 = 0.03, CDa = 0.30, CDq = 0.0, CDde = 0.0, CDp = 0.0437;
  double Cm0 = -0.02338, Cma = -0.38, Cmq = -3.6, Cmde = -0.5;
  double CY0 = 0.0, CYb = -0.98, CYp = 0.0, CYr = 0.0, CYda = 0.0, CYdr = -0.17;
  double Cl0 = 0.0, Clb = -0.12, Clp = -0.26, Clr = 0.14, Clda = 0.08, Cldr = 0.105;
  double Cn0 = 0.0, Cnb = 0.25, Cnp = 0.022, Cnr = -0.35, Cnda = 0.06, Cndr = -0.032;
  double stall_M = 50.0, stall_alpha0 = 0.4712;
  double max_deflection = deg2rad(25.0);   // aileron/elevator/rudder at command +-1
  // Propulsion (momentum model)
  double S_prop = 0.2027, C_prop = 1.0, k_motor = 40.0;
  MotorParams motor{1000.0, 0.15, 0.0};
  BatteryParams battery{6, 10000.0, 0.03, 1.0, 0.85, 8.0, 3.0};
  ContactParams contact{0.6, 2.5, 30.0, 0.05, 12.0};
  FixedWingParams();
};

class FixedWing final : public Vehicle {
 public:
  explicit FixedWing(const FixedWingParams& p);
  VehicleType type() const override { return VehicleType::FixedWing; }
  size_t num_actuators() const override { return 4; }
  Wrench loads(const RigidBodyState& s, const Vec3& wind, double rho) const override;
  void update_actuators(double dt, double voltage_factor, const Vec3& wind, double rho) override;
  double shaft_power() const override { return prop_out_.power; }
  std::vector<double> rotor_speeds() const override { return {motor_.speed}; }
  void reset_actuator_state(bool) override;
  const FixedWingParams& params() const { return p_; }
  double thrust() const { return prop_out_.thrust; }
  /// Lift and drag coefficients at angle of attack alpha (for tests and the inspector).
  void lift_drag(double alpha, double& CL, double& CD) const;

 private:
  bool can_lift_off() const override { return true; }
  FixedWingParams p_;
  MomentumProp prop_;
  Motor motor_;
  PropOutput prop_out_;
};

}  // namespace aerosim
