#pragma once
#include <array>
#include <cstdint>
#include <optional>
#include <random>
#include <vector>

#include "spacelab/orbit.hpp"
#include "spacelab/telemetry_gen.hpp"

namespace spacelab {

// ---- Power and heat: the truth of the simulation -------------------------------------------------------------------------------

struct Surroundings {
  double sunlight = 0;   // 0 to 1
  double earth_view = 0; // (Earth radius / distance) squared
  double day_side = 0;   // cosine of the Sun's angle from straight up at the point below, not below 0
};

class PowerThermal {
 public:
  void step(double dt, const Surroundings& s);
  void set(tlm::Fault f, bool on);
  [[nodiscard]] bool has(tlm::Fault f) const { return (faults_ >> static_cast<unsigned>(f) & 1U) != 0; }

  bool payload = true, heater = false;  // commanded

  // Results of the last step.
  double bus_v = 30.0, battery_i = 0, array_w = 0, load_w = 0, heater_a = 0;  // V, A (+ charging), W, W, A
  std::array<double, 4> string_a{};
  double soc = 0.95;                                                        // 0 to 1
  double t_battery = 283, t_avionics = 290, t_structure = 280, t_array = 300;  // K
  // Totals, to prove that no energy appears or disappears, J.
  double heat_in = 0, heat_out = 0, electric_in = 0;
  [[nodiscard]] double stored_heat() const;
  [[nodiscard]] double stored_charge() const;  // energy in the battery cells

 private:
  unsigned faults_ = 0;
};

[[nodiscard]] double open_circuit_voltage(double soc);

// ---- On-board health monitor: sees only what the sensors say -------------------------------------------------------------------

struct Report {
  tlm::EventCode code;
  float value;
};

class HealthMonitor {
 public:
  // Once a second. Returns what is new.
  [[nodiscard]] std::vector<Report> check(const tlm::Power& p, float t_battery, float sunlight);
  [[nodiscard]] std::uint16_t findings() const { return findings_; }

 private:
  void judge(std::vector<Report>& out, tlm::Finding which, bool wrong, int seconds, tlm::EventCode code, float value);
  std::array<int, 4> bad_{}, good_{};
  std::uint16_t findings_ = 0;
  float last_t_ = 0;
  int same_ = 0;
};

// ---- The satellite: orbit, power, heat, health, and the telemetry it sends -----------------------------------------------------

class Spacecraft {
 public:
  Spacecraft(Time start, std::uint64_t seed, EarthRotationTable rotation);
  // One second further. Returns the bytes sent, as they arrive on the ground: damaged or missing if the link is noisy.
  [[nodiscard]] std::vector<std::uint8_t> step();
  void set(tlm::Fault f, bool on);
  [[nodiscard]] Time time() const { return t_; }
  [[nodiscard]] const State& orbit() const { return s_; }
  [[nodiscard]] const PowerThermal& truth() const { return pt_; }
  [[nodiscard]] const HealthMonitor& health() const { return health_; }

 private:
  template <class Packet>
  void send(const Packet& p, std::vector<std::uint8_t>& out);
  [[nodiscard]] double noise(double sigma);
  [[nodiscard]] double uniform();

  Time t_;
  State s_;
  Propagator orbit_;
  PowerThermal pt_;
  HealthMonitor health_;
  std::mt19937_64 rng_;
  std::array<std::uint16_t, 8> sequence_{};
  std::optional<float> frozen_;
  float measured_t_ = 10.0F;
  double last_sun_ = -1.0;
  std::uint32_t uptime_ = 0;
};

}  // namespace spacelab
