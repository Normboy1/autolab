#pragma once
#include <array>
#include <cstdint>
#include <vector>

#include "asp/random.hpp"
#include "asp/scenario.hpp"
#include "asp/state.hpp"
#include "fsw/packet.hpp"

namespace asp {

struct Velocity {
  double n = 0, e = 0, d = 0;
};
// Velocity over the ground, from the inertial velocity.
[[nodiscard]] Velocity ground_velocity(const VehicleState& s);

// Seven sensor units: three air data computers, three inertial units and a GPS receiver. Each has its own errors and its own random numbers,
// so a fault in one leaves the others exactly as they were.
class Sensors {
 public:
  Sensors(std::vector<FaultSpec> faults, std::uint64_t seed);
  static constexpr std::uint32_t kRate = 50, kGpsRate = 10;
  // The unit's packet for this state, or 0 bytes if it is silent. Call once per sample of the unit.
  std::size_t measure(fsw::Port unit, const VehicleState& truth, fsw::Buffer& into);

 private:
  struct Unit {
    Random random;
    std::uint32_t seq = 0;
    std::array<double, 6> offset{};
    std::array<double, 6> last{};  // what a frozen signal repeats
  };
  double error(std::size_t unit, std::size_t signal, double t);
  std::vector<FaultSpec> faults_;
  std::vector<Unit> units_;
};

}  // namespace asp
