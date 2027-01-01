#pragma once
#include <array>
#include <cstdint>

#include "fsw/faults.hpp"
#include "fsw/inputs.hpp"

namespace fsw {

struct Waypoint {
  std::int32_t lat = 0, lon = 0;  // 1e-7 degrees
  float alt = 0, eas = 0;
};

// What the aircraft was told before the flight. After the last waypoint the route starts again.
struct Route {
  static constexpr std::size_t kMax = 32;
  std::array<Waypoint, kMax> points{};
  std::size_t count = 0;
};

struct Steering {
  bool ready = false;
  float course = 0;  // where to go over the ground
  float drift = 0;   // course over the ground minus heading, from the wind
  float alt = 0, eas = 0;
  float off_track = 0;  // metres to the right of the line
  std::uint8_t waypoint = 0;
};

// Knows where the aircraft is, and which way it should go.
class Guidance {
 public:
  static constexpr std::uint32_t kPeriodUs = 100000;
  explicit Guidance(const Route& route) : route_(route) {}
  void step(const Estimate& e, const GpsFix& gps);
  void report(FaultLog& log, std::uint64_t now_us) const;
  [[nodiscard]] const Steering& steering() const { return steering_; }

 private:
  struct Flat {
    float n = 0, e = 0;  // metres from the first position
  };
  struct Sum {
    Flat to;
    std::uint32_t age = 0;
  };
  [[nodiscard]] Flat flat(std::int32_t lat, std::int32_t lon) const;
  void navigate(const Estimate& e, const GpsFix& gps);
  void check(const GpsFix& gps, const Flat& fix);
  void follow(float speed);

  Route route_;
  Steering steering_;
  bool checking_ = false, located_ = false, lying_ = false, dead_reckoning_ = false;
  std::int32_t lat0_ = 0, lon0_ = 0;
  float north_ = 0, east_ = 0;  // metres per 1e-7 degree
  Flat at_, wind_, from_, ground_;
  std::array<Sum, 2> sums_{};
  std::uint32_t seen_ = 0, measured_ = 0, without_ = 0, doubt_ = 0;
  bool wind_known_ = false;
  std::size_t next_ = 0;
};

}  // namespace fsw
