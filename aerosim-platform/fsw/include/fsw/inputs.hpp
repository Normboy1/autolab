#pragma once
#include <array>
#include <cstdint>

#include "fsw/faults.hpp"
#include "fsw/os.hpp"
#include "fsw/packet.hpp"

namespace fsw {

// The vehicle as the sensors agree on it. SI units and radians.
struct Estimate {
  std::uint32_t time_us = 0;  // of the newest inertial data in it
  bool started = false;       // every group of sensors has been heard
  bool air = false, attitude = false;
  float eas = 0, alt = 0, vs = 0;
  float roll = 0, pitch = 0, heading = 0, p = 0, q = 0, r = 0;
};

struct GpsFix {
  bool good = false;
  std::uint32_t seq = 0, time_us = 0;
  std::int32_t lat = 0, lon = 0;  // 1e-7 degrees
  float vn = 0, ve = 0;
};

// Reads the sensors, throws out bad packets and bad units, and votes between the rest.
class Inputs {
 public:
  static constexpr std::uint32_t kPeriodUs = 20000;
  void step(Io& io, std::uint64_t now_us);
  void report(FaultLog& log, std::uint64_t now_us) const;
  [[nodiscard]] const Estimate& estimate() const { return estimate_; }
  [[nodiscard]] const GpsFix& gps() const { return gps_; }

 private:
  static constexpr std::size_t kSignals = 6;
  struct Unit {
    std::array<float, kSignals> value{};
    std::array<std::uint32_t, kSignals> raw{}, repeats{};
    std::uint32_t seq = 0, time_us = 0;
    std::uint64_t arrived = 0, steady_since = 0;
    std::uint32_t doubt = 0, damage = 0, out_of_range = 0;
    bool heard = false, usable = false;
    std::array<bool, kUnitFaults> fault{};
  };
  void receive(Io& io, std::size_t unit, std::uint64_t now_us);
  void take(std::size_t unit, const Packet& p, std::uint64_t now_us);
  // Votes on units first to first + 2. True if the result can be trusted.
  bool vote(std::size_t first, std::size_t signals, std::array<float, kSignals>& result, std::uint32_t& argument);

  std::array<Unit, kUnits> units_{};
  std::array<float, kSignals> air_{}, attitude_{};
  std::uint32_t air_argument_ = 0, attitude_argument_ = 0;
  std::uint64_t began_ = 0;
  bool begun_ = false;
  Estimate estimate_;
  GpsFix gps_;
};

}  // namespace fsw
