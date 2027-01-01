#include "fsw/control.hpp"

#include <cmath>

#include "fsw/math.hpp"

// Gains are for the Cessna 172P, and were tuned in simulation. The pitch loop must stay stable with a quarter of a second between measuring and
// moving the elevator: twice the pitch rate gain does not.
namespace fsw {

namespace {
constexpr float kDt = static_cast<float>(Control::kPeriodUs) * 1e-6F;
constexpr float kEas = 53.0F;                 // speed the gains are for
constexpr float kMaxBank = radians(25.0F);
constexpr float kMaxClimb = 3.0F, kMaxSink = -4.0F;
constexpr float kSlow = 36.0F;                // about 1.4 times the stall speed
constexpr float kMaxPitch = radians(12.0F);
constexpr float kUsualTime = 20.0F;

float follow(float value, float target, float time) { return value + ((target - value) * kDt / time); }
}  // namespace

float Control::power(const Estimate& e, float target) {
  const float before = eas_;
  eas_ = follow(eas_, e.eas, 0.7F);
  accel_ = follow(accel_, (eas_ - before) / kDt, 1.0F);
  const float error = limit(target - eas_, -8.0F, 8.0F);
  const float lever = limit(engaged_throttle_ + (0.06F * error) - (0.15F * accel_) + sum_power_, 0.0F, 1.0F);
  const bool stuck = (lever >= 1.0F && error > 0.0F) || (lever <= 0.0F && error < 0.0F);
  if (!stuck) sum_power_ += 0.006F * error * kDt;  // no wind-up while the lever is at a stop
  return lever;
}

// Altitude to climb rate to pitch.
float Control::climb(const Estimate& e, const Steering& s, float tas) {
  float vs = limit(0.15F * (s.alt - e.alt), kMaxSink, kMaxClimb);
  // With no power left, speed comes before height.
  const float short_of = s.eas - eas_ - 2.0F;
  if (short_of > 0.0F && out_.throttle + engaged_throttle_ > 0.98F) vs = std::fmin(vs, limit(kMaxClimb - (0.8F * short_of), -2.0F, kMaxClimb));
  const float slope = limit(e.vs / tas, -0.5F, 0.5F);
  aoa_ = follow(aoa_, e.pitch - slope, 3.0F);
  sum_climb_ = limit(sum_climb_ + (0.002F * (vs - e.vs) * kDt), -0.1F, 0.1F);
  float target = limit((vs / tas) + aoa_ + sum_climb_, -kMaxPitch, kMaxPitch);
  if (eas_ < kSlow) target = std::fmin(target, e.pitch - (0.02F * (kSlow - eas_)));
  return target;
}

void Control::pitch(const Estimate& e, float target, float tas, float firm) {
  const float turn = kG / tas * std::sin(e.roll) * std::tan(limit(e.roll, -1.0F, 1.0F));  // the pitch rate of a level turn
  const float error = limit(target - e.pitch, -0.12F, 0.12F) + turn - e.q;
  sum_pitch_ = limit(sum_pitch_ + (0.6F * firm * error * kDt), -0.4F, 0.4F);
  out_.elevator = limit(-((0.3F * firm * error) + sum_pitch_), -0.7F, 0.7F);
}

void Control::roll(const Estimate& e, float bank, float tas, float firm) {
  bank_command_ = limit(bank, -kMaxBank, kMaxBank);
  const float rate = limit(0.8F * (bank_command_ - e.roll), -0.2F, 0.2F);
  sum_roll_ = limit(sum_roll_ + (0.15F * firm * (rate - e.p) * kDt), -0.3F, 0.3F);
  out_.aileron = limit((0.6F * firm * rate) + (0.4F * firm * (rate - e.p)) + sum_roll_, -0.8F, 0.8F);
  const float turn = kG / tas * std::sin(e.roll);
  out_.rudder = limit(-0.5F * firm * (turn - e.r), -0.4F, 0.4F);
}

void Control::step(const Estimate& e, const Steering& s) {
  if (!e.started) return;
  if (mode_ == Mode::Waiting) {  // take over from the present state without a jump
    eas_ = e.eas;
    usual_pitch_ = e.pitch;
    aoa_ = e.pitch - (e.vs / std::fmax(e.eas, 20.0F));
    target_ = {true, e.heading, 0.0F, e.alt, e.eas, 0.0F, 0};
  }
  mode_ = !e.attitude ? Mode::Neutral : e.air ? Mode::Route : Mode::Hold;
  if (mode_ == Mode::Neutral) {
    out_ = Command{};
    bank_command_ = 0.0F;
    return;
  }
  if (s.ready) target_ = s;
  const Steering& go = target_;
  const float tas = std::fmax(eas_, 25.0F) * tas_ratio(e.alt);
  const float ratio = kEas / std::fmax(eas_, 25.0F);
  const float firm = limit(ratio * ratio, 0.4F, 2.5F);  // controls bite harder at speed
  if (mode_ == Mode::Route) {
    out_.throttle = power(e, go.eas) - engaged_throttle_;
    pitch(e, climb(e, go, tas), tas, firm);
    if (std::fabs(e.vs) < 1.0F) {  // level flight: remember what it takes
      usual_pitch_ = follow(usual_pitch_, e.pitch, kUsualTime);
      usual_throttle_ = follow(usual_throttle_, out_.throttle + engaged_throttle_, kUsualTime);
    }
  } else {
    out_.throttle = usual_throttle_ - engaged_throttle_;
    pitch(e, usual_pitch_, tas, firm);
  }
  roll(e, std::atan(0.25F * tas / kG * wrap(go.course - go.drift - e.heading)), tas, firm);
}

Command backup(const Estimate& e, float pitch, const Command& last) {
  Command c;
  c.throttle = last.throttle;
  if (!e.attitude) return c;
  c.elevator = limit(last.elevator - (0.8F * limit(pitch - e.pitch, -0.2F, 0.2F)) + (0.4F * e.q), -0.7F, 0.7F);
  c.aileron = limit(-(0.6F * e.roll) - (0.4F * e.p), -0.8F, 0.8F);
  return c;
}

}  // namespace fsw
