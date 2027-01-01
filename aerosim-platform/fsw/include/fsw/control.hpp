#pragma once
#include <cstdint>

#include "fsw/guidance.hpp"
#include "fsw/inputs.hpp"

namespace fsw {

enum class Mode : std::uint8_t {
  Waiting,  // nothing heard from the sensors yet: no commands
  Route,
  Hold,     // no air data: attitude and power
  Neutral,  // no attitude: controls where they were at engagement
  Backup    // the control task stopped: the monitor keeps the wings level
};

// Added to where the controls were at engagement. Positive: nose down, roll right, yaw left, more power.
struct Command {
  float elevator = 0, aileron = 0, rudder = 0, throttle = 0;
};

class Control {
 public:
  static constexpr std::uint32_t kPeriodUs = 20000;
  // throttle: the lever at engagement, 0 to 1.
  explicit Control(float throttle) : engaged_throttle_(throttle), usual_throttle_(throttle) {}
  void step(const Estimate& e, const Steering& s);
  [[nodiscard]] Mode mode() const { return mode_; }
  [[nodiscard]] const Command& command() const { return out_; }
  [[nodiscard]] float bank_command() const { return bank_command_; }
  // What it is steering to: the route, or the state at engagement until the first position is known.
  [[nodiscard]] const Steering& target() const { return target_; }
  [[nodiscard]] float usual_pitch() const { return usual_pitch_; }

 private:
  float power(const Estimate& e, float target);
  float climb(const Estimate& e, const Steering& s, float tas);
  void pitch(const Estimate& e, float target, float tas, float firm);
  void roll(const Estimate& e, float bank, float tas, float firm);

  float engaged_throttle_;
  Mode mode_ = Mode::Waiting;
  Command out_;
  Steering target_;
  float bank_command_ = 0;
  float usual_pitch_ = 0, usual_throttle_, aoa_ = 0;  // slow averages
  float eas_ = 0, accel_ = 0;
  float sum_pitch_ = 0, sum_climb_ = 0, sum_roll_ = 0, sum_power_ = 0;
};

// The least that keeps the aircraft upright: wings level and the usual pitch. No memory, so it can take over at any moment.
[[nodiscard]] Command backup(const Estimate& e, float pitch, const Command& last);

}  // namespace fsw
