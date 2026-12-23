#include "aerosim/propulsion.hpp"

#include <algorithm>
#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace aerosim {

void Motor::update(double cmd, double voltage_factor, double dt) {
  const double tau_dn = p.tau_down > 0.0 ? p.tau_down : p.tau_up;
  const double target = clamp(cmd, 0.0, 1.0) * p.max_speed * voltage_factor;
  const double err = target - speed;
  const double tau = err >= 0.0 ? p.tau_up : tau_dn;
  speed += err * (1.0 - std::exp(-dt / tau));
}

namespace {
double interp(const std::vector<double>& xs, const std::vector<double>& ys, double x) {
  if (x <= xs.front()) return ys.front();
  if (x >= xs.back()) return ys.back();
  const auto it = std::upper_bound(xs.begin(), xs.end(), x);
  const size_t i = static_cast<size_t>(it - xs.begin());
  return ys[i - 1] + (ys[i] - ys[i - 1]) * (x - xs[i - 1]) / (xs[i] - xs[i - 1]);
}
}  // namespace

std::shared_ptr<TableProp> TableProp::load(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot open propeller table " + path);
  const auto j = nlohmann::json::parse(f);
  auto t = std::make_shared<TableProp>();
  t->name_ = j.value("name", "prop");
  t->source_ = j.value("source", "");
  t->d_ = j.at("diameter_m").get<double>();
  t->s_rpm_ = j.at("static").at("rpm").get<std::vector<double>>();
  t->s_ct_ = j.at("static").at("CT").get<std::vector<double>>();
  t->s_cp_ = j.at("static").at("CP").get<std::vector<double>>();
  for (const auto& s : j.at("sweeps")) {
    Sweep sw;
    sw.rpm = s.at("rpm").get<double>();
    const double ct0 = interp(t->s_rpm_, t->s_ct_, sw.rpm), cp0 = interp(t->s_rpm_, t->s_cp_, sw.rpm);
    sw.J = {0.0};
    sw.dct = {0.0};
    sw.dcp = {0.0};
    const auto J = s.at("J").get<std::vector<double>>();
    const auto CT = s.at("CT").get<std::vector<double>>();
    const auto CP = s.at("CP").get<std::vector<double>>();
    for (size_t i = 0; i < J.size(); ++i) {
      sw.J.push_back(J[i]);
      sw.dct.push_back(CT[i] - ct0);
      sw.dcp.push_back(CP[i] - cp0);
    }
    t->sweeps_.push_back(std::move(sw));
  }
  std::sort(t->sweeps_.begin(), t->sweeps_.end(), [](const Sweep& a, const Sweep& b) { return a.rpm < b.rpm; });
  return t;
}

void TableProp::coeffs(double J, double rpm, double& ct, double& cp) const {
  ct = interp(s_rpm_, s_ct_, rpm);
  cp = interp(s_rpm_, s_cp_, rpm);
  if (J <= 0.0 || sweeps_.empty()) return;
  auto delta = [J](const Sweep& s, double& dct, double& dcp) {
    if (J <= s.J.back()) {
      dct = interp(s.J, s.dct, J);
      dcp = interp(s.J, s.dcp, J);
    } else {
      const size_t n = s.J.size();
      const double k = (J - s.J[n - 1]) / (s.J[n - 1] - s.J[n - 2]);
      dct = s.dct[n - 1] + k * (s.dct[n - 1] - s.dct[n - 2]);
      dcp = s.dcp[n - 1] + k * (s.dcp[n - 1] - s.dcp[n - 2]);
    }
  };
  double dct = 0, dcp = 0;
  if (rpm <= sweeps_.front().rpm || sweeps_.size() == 1) {
    delta(sweeps_.front(), dct, dcp);
  } else if (rpm >= sweeps_.back().rpm) {
    delta(sweeps_.back(), dct, dcp);
  } else {
    size_t i = 1;
    while (sweeps_[i].rpm < rpm) ++i;
    double a0, a1, b0, b1;
    delta(sweeps_[i - 1], a0, a1);
    delta(sweeps_[i], b0, b1);
    const double f = (rpm - sweeps_[i - 1].rpm) / (sweeps_[i].rpm - sweeps_[i - 1].rpm);
    dct = a0 + f * (b0 - a0);
    dcp = a1 + f * (b1 - a1);
  }
  ct = std::max(-0.1, ct + dct);
  cp = std::max(-0.05, cp + dcp);
}

PropOutput TableProp::evaluate(double omega, double v_axial, double rho) const {
  PropOutput o;
  if (omega <= 1e-6) return o;
  const double n = omega / (2.0 * kPi);
  double ct, cp;
  coeffs(v_axial / (n * d_), n * 60.0, ct, cp);
  const double rn2 = rho * n * n;
  o.thrust = ct * rn2 * std::pow(d_, 4);
  o.power = cp * rn2 * n * std::pow(d_, 5);
  o.torque = o.power / omega;
  return o;
}

PropOutput MomentumProp::evaluate(double omega, double v_axial, double rho) const {
  PropOutput o;
  const double u = omega / wmax_;
  const double va = std::max(0.0, v_axial);
  o.thrust = std::max(0.0, 0.5 * rho * s_ * c_ * ((k_ * u) * (k_ * u) - va * va));
  o.power = o.thrust * (va + 0.5 * std::sqrt(va * va + 2.0 * o.thrust / (rho * s_)));   // momentum theory
  o.torque = omega > 1e-6 ? o.power / omega : 0.0;
  return o;
}

double Battery::ocv_per_cell(double soc) {
  static const double S[] = {0.0, 0.05, 0.10, 0.20, 0.40, 0.60, 0.80, 0.95, 1.0};
  static const double V[] = {3.27, 3.50, 3.60, 3.70, 3.78, 3.87, 4.00, 4.13, 4.20};
  soc = clamp(soc, 0.0, 1.0);
  for (int i = 1; i < 9; ++i)
    if (soc <= S[i]) return V[i - 1] + (V[i] - V[i - 1]) * (soc - S[i - 1]) / (S[i] - S[i - 1]);
  return 4.2;
}

void Battery::reset(const BatteryParams& p) {
  p_ = p;
  soc_ = p.initial_soc;
  voltage_ = ocv_per_cell(soc_) * p.cells;
  current_ = 0.0;
  consumed_mah_ = 0.0;
  brownout_ = false;
}

void Battery::update(double shaft_power, double dt) {
  const double power = std::max(0.0, shaft_power) / p_.electrical_efficiency + p_.avionics_power;
  const double ocv = ocv_per_cell(soc_) * p_.cells;
  const double R = p_.internal_resistance;
  const double disc = ocv * ocv - 4.0 * R * power;
  current_ = disc <= 0.0 ? ocv / (2.0 * R) : (ocv - std::sqrt(disc)) / (2.0 * R);
  voltage_ = ocv - current_ * R;
  soc_ = std::max(0.0, soc_ - current_ * dt / (p_.capacity_mah * 3.6));
  consumed_mah_ += current_ * dt / 3.6;
  if (voltage_ < p_.cutoff_cell_voltage * p_.cells || soc_ <= 0.0) brownout_ = true;
}

}  // namespace aerosim
