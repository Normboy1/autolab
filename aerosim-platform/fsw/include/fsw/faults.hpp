#pragma once
#include <array>
#include <cstddef>
#include <cstdint>

#include "fsw/packet.hpp"

namespace fsw {

// What can be wrong with one sensor unit. Its code is 5 x unit + kind.
enum class UnitFault : std::uint8_t { Silent, Damaged, Range, Frozen, Disagrees };
inline constexpr std::size_t kUnitFaults = 5;

using Code = std::uint8_t;
[[nodiscard]] constexpr Code code(Port unit, UnitFault f) {
  return static_cast<Code>((static_cast<std::size_t>(unit) * kUnitFaults) + static_cast<std::size_t>(f));
}
inline constexpr Code kAirDataLost = 35;     // no air data can be trusted
inline constexpr Code kAttitudeLost = 36;    // no attitude can be trusted
inline constexpr Code kPositionLost = 37;    // no GPS: position is worked out from airspeed, heading and the last known wind, if it was ever known
inline constexpr Code kControlLate = 38;     // the control task missed a deadline
inline constexpr Code kControlStopped = 39;  // the control task stopped, and the monitor has taken over
inline constexpr Code kTaskLate = 40;        // another task missed a deadline
inline constexpr std::size_t kCodes = 41;

struct Report {
  std::uint32_t time_ms = 0;
  Code code = 0;
  bool active = false;  // false: the fault has gone
};

// Which faults there are now, and a journal of every change. Callers hold the Os lock.
class FaultLog {
 public:
  static constexpr std::size_t kJournal = 64;  // after that, changes are counted but not kept
  void set(Code c, bool active, std::uint64_t now_us) {
    const std::uint64_t bit = std::uint64_t{1} << c;
    if (((active_ & bit) != 0U) == active) return;
    active_ ^= bit;
    if (count_ < kJournal) journal_[count_] = {static_cast<std::uint32_t>(now_us / 1000U), c, active};
    ++count_;
  }
  [[nodiscard]] std::uint64_t active() const { return active_; }
  [[nodiscard]] std::size_t count() const { return count_; }
  [[nodiscard]] std::size_t kept() const { return count_ < kJournal ? count_ : kJournal; }
  [[nodiscard]] const Report& at(std::size_t i) const { return journal_[i % kJournal]; }

 private:
  std::uint64_t active_ = 0;
  std::array<Report, kJournal> journal_{};
  std::size_t count_ = 0;
};

}  // namespace fsw
