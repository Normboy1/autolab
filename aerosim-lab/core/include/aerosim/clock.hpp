#pragma once
#include <cstdint>

namespace aerosim {

/// Fixed-timestep simulation clock.  Rendering frames of any length feed wall
/// time in; the clock answers how many fixed physics steps to run, so the
/// simulation is identical whatever the frame rate (and runs headless as fast as
/// the CPU allows when driven by step() directly).
class SimClock {
 public:
  explicit SimClock(double dt = 0.002) : dt_(dt) {}
  double dt() const { return dt_; }
  double time() const { return static_cast<double>(steps_) * dt_; }
  uint64_t steps() const { return steps_; }
  bool paused() const { return paused_; }
  double time_scale() const { return time_scale_; }
  void set_time_scale(double s) { time_scale_ = s < 0.0 ? 0.0 : s; }
  void pause() { paused_ = true; }
  void resume() { paused_ = false; }
  void set_max_steps_per_frame(int n) { max_steps_per_frame_ = n; }
  void reset() { steps_ = 0; accumulator_ = 0.0; }

  /// Number of fixed steps to run for a frame of `wall_dt` seconds.
  int steps_for_frame(double wall_dt) {
    if (paused_) return 0;
    accumulator_ += wall_dt * time_scale_;
    int n = static_cast<int>(accumulator_ / dt_);
    if (n > max_steps_per_frame_) {      // spiral-of-death guard: drop the backlog
      n = max_steps_per_frame_;
      accumulator_ = 0.0;
    } else {
      accumulator_ -= n * dt_;
    }
    return n;
  }
  /// Fraction of a step left over, for render interpolation.
  double alpha() const { return accumulator_ / dt_; }
  void tick() { ++steps_; }

 private:
  double dt_;
  double time_scale_ = 1.0;
  double accumulator_ = 0.0;
  uint64_t steps_ = 0;
  bool paused_ = false;
  int max_steps_per_frame_ = 2000;
};

}  // namespace aerosim
