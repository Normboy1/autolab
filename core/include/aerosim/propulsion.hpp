#pragma once
#include <memory>
#include <string>
#include <vector>

#include "math.hpp"

namespace aerosim {

/// Brushless motor + ESC: first-order rotor-speed response with separate
/// spin-up / spin-down time constants; speed scales with supply voltage.
struct MotorParams {
  double max_speed = 1000.0;      // rad/s at full battery and command 1
  double tau_up = 0.03;           // s
  double tau_down = 0.0;          // s (0 = same as tau_up)
};

struct Motor {
  MotorParams p;
  double speed = 0.0;             // rad/s
  double efficiency = 1.0;        // fault hook: 1 = healthy
  void update(double cmd, double voltage_factor, double dt);
};

/// Propeller aerodynamic model: thrust (N), reaction torque (N m), shaft power (W).
struct PropOutput {
  double thrust = 0.0, torque = 0.0, power = 0.0;
};

class PropModel {
 public:
  virtual ~PropModel() = default;
  /// omega: rotor speed rad/s; v_axial: inflow through the disk from the front (m/s); rho: kg/m^3.
  virtual PropOutput evaluate(double omega, double v_axial, double rho) const = 0;
  virtual double diameter() const = 0;
  virtual std::string kind() const = 0;
};

/// T = kT w^2, Q = (Q/T ratio) * T.  kT from max thrust at max speed.
class IdealProp final : public PropModel {
 public:
  IdealProp(double max_thrust, double max_speed, double torque_ratio, double diameter)
      : kT_(max_thrust / (max_speed * max_speed)), cq_(torque_ratio), d_(diameter) {}
  PropOutput evaluate(double omega, double, double) const override {
    PropOutput o;
    o.thrust = kT_ * omega * omega;
    o.torque = cq_ * o.thrust;
    o.power = o.torque * omega;
    return o;
  }
  double diameter() const override { return d_; }
  std::string kind() const override { return "ideal"; }
  double kT() const { return kT_; }

 private:
  double kT_, cq_, d_;
};

/// Measured wind-tunnel propeller (UIUC Propeller Data Site format, as used by
/// flightsim): static CT/CP vs RPM plus CT/CP vs advance ratio sweeps.
class TableProp final : public PropModel {
 public:
  static std::shared_ptr<TableProp> load(const std::string& path);
  PropOutput evaluate(double omega, double v_axial, double rho) const override;
  double diameter() const override { return d_; }
  std::string kind() const override { return "table:" + name_; }
  void coeffs(double J, double rpm, double& ct, double& cp) const;

  std::string name_, source_;
  double d_ = 0.25;
  std::vector<double> s_rpm_, s_ct_, s_cp_;
  struct Sweep { double rpm; std::vector<double> J, dct, dcp; };
  std::vector<Sweep> sweeps_;
};

/// Momentum-style model used for small fixed-wing UAVs (Beard & McLain):
/// T = 0.5 rho S_prop C_prop ((k_motor u)^2 - Va^2), u = normalised motor speed.
class MomentumProp final : public PropModel {
 public:
  MomentumProp(double s_prop, double c_prop, double k_motor, double max_speed)
      : s_(s_prop), c_(c_prop), k_(k_motor), wmax_(max_speed) {}
  PropOutput evaluate(double omega, double v_axial, double rho) const override;
  double diameter() const override { return std::sqrt(4.0 * s_ / kPi); }
  std::string kind() const override { return "momentum"; }

 private:
  double s_, c_, k_, wmax_;
};

/// LiPo pack: OCV(SoC) curve, internal resistance, voltage sag under load.
struct BatteryParams {
  int cells = 4;
  double capacity_mah = 5000.0;
  double internal_resistance = 0.025;   // ohm
  double initial_soc = 1.0;
  double electrical_efficiency = 0.82;  // ESC + motor
  double avionics_power = 5.0;          // W
  double cutoff_cell_voltage = 3.0;
};

class Battery {
 public:
  explicit Battery(const BatteryParams& p = {}) { reset(p); }
  void reset(const BatteryParams& p);
  void update(double shaft_power, double dt);
  double voltage() const { return voltage_; }
  double current() const { return current_; }
  double soc() const { return soc_; }
  double consumed_mah() const { return consumed_mah_; }
  bool brownout() const { return brownout_; }
  /// Rotor speed scales with supply voltage.
  double voltage_factor() const { return brownout_ ? 0.0 : voltage_ / (4.2 * p_.cells); }
  static double ocv_per_cell(double soc);

 private:
  BatteryParams p_;
  double soc_ = 1.0, voltage_ = 16.8, current_ = 0.0, consumed_mah_ = 0.0;
  bool brownout_ = false;
};

}  // namespace aerosim
