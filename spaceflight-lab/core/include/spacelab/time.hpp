#pragma once
#include <compare>
#include <cstdint>
#include <string>
#include <string_view>

namespace spacelab {

// A moment in UTC, as whole microseconds since 1970-01-01, leap seconds not counted (POSIX time). At orbital speed one
// microsecond is 8 mm. An integer, so that adding steps never accumulates rounding.
struct Time {
  std::int64_t us = 0;
  auto operator<=>(const Time&) const = default;
};

[[nodiscard]] constexpr Time operator+(Time t, double seconds) {
  return {t.us + static_cast<std::int64_t>(seconds * 1e6 + (seconds < 0 ? -0.5 : 0.5))};
}
[[nodiscard]] constexpr double operator-(Time a, Time b) { return static_cast<double>(a.us - b.us) * 1e-6; }

// Reads YYYY-MM-DDThh:mm:ss[.ffffff][Z]. Throws std::invalid_argument for anything else, impossible dates included.
[[nodiscard]] Time parse_time(std::string_view text);
[[nodiscard]] std::string to_string(Time t);
[[nodiscard]] Time make_time(int year, int month, int day, int hour, int minute, double second);

// TAI - UTC, whole seconds. Known from 1999; earlier times get the 1999 value, which moves nothing here by more than 1 mm.
[[nodiscard]] int leap_seconds(Time t);
// Centuries since J2000, in UT1 (needs UT1 - UTC, seconds) and in terrestrial time.
[[nodiscard]] double centuries_ut1(Time t, double dut1);
[[nodiscard]] double centuries_tt(Time t);

}  // namespace spacelab
