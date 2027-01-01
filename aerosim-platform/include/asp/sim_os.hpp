#pragma once
#include <array>
#include <cstdint>

#include "fsw/os.hpp"

namespace asp {

// A real-time operating system on simulated time: one processor, fixed priorities, and a job is interrupted as soon as a more important one
// is released. Jobs take as long as their budget says, so every run is the same. The scheduler itself takes no time.
class SimOs final : public fsw::Os {
 public:
  static constexpr std::size_t kTasks = 8;
  bool add(const fsw::Task& task) override;
  [[nodiscard]] std::uint64_t now_us() const override { return now_; }
  [[nodiscard]] fsw::TaskStats stats(std::size_t task) const override { return task < count_ ? tasks_[task].stats : fsw::TaskStats{}; }
  void lock() override {}  // begin and end are never interrupted
  void unlock() override {}

  void run_to(std::uint64_t time_us);
  // Jobs that begin from now on take this many times their budget. 0: they never finish.
  void slow_down(std::size_t task, double factor);
  [[nodiscard]] std::uint64_t busy_us() const { return busy_; }

 private:
  struct Entry {
    fsw::Task task;
    fsw::TaskStats stats;
    std::uint64_t next = 0, released = 0, left = 0;
    double factor = 1.0;
    bool ready = false, begun = false;
  };
  std::array<Entry, kTasks> tasks_{};
  std::size_t count_ = 0;
  std::uint64_t now_ = 0, busy_ = 0;
};

}  // namespace asp
