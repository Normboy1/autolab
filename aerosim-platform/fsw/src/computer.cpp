#include "fsw/computer.hpp"

namespace fsw {

namespace {
constexpr std::uint64_t kStoppedUs = 60000;  // no new command for this long: the control task has stopped
constexpr std::uint64_t kQuietUs = 1000000;  // no deadline missed for this long: that fault has gone
constexpr std::uint32_t kMonitorUs = 10000;
}  // namespace

Computer::Computer(const Config& config, Os& os, Io& io) : os_(os), io_(io), guidance_(config.route), control_(config.throttle) {}

bool Computer::start() {
  // TELEMETRY is above CONTROL, though less important, because it is short and must be able to say that CONTROL is stuck.
  // The budgets are estimates for a small microcontroller. They will be measured in milestone 4.
  const std::array<Task, kJobs> tasks{{
      {kJobNames[0], 5, kMonitorUs, 0, 2000, 100, &call<&Computer::monitor>, &call<&Computer::monitor_end>, this},
      {kJobNames[1], 4, Inputs::kPeriodUs, 0, 5000, 1500, &call<&Computer::read>, &call<&Computer::read_end>, this},
      {kJobNames[2], 3, 50000, 3000, 10000, 500, &call<&Computer::tell>, &call<&Computer::tell_end>, this},
      {kJobNames[3], 2, Control::kPeriodUs, 0, 10000, 3000, &call<&Computer::control>, &call<&Computer::control_end>, this},
      {kJobNames[4], 1, Guidance::kPeriodUs, 0, 50000, 4000, &call<&Computer::guide>, &call<&Computer::guide_end>, this},
  }};
  for (const Task& t : tasks) {
    if (!os_.add(t)) return false;
  }
  return true;
}

void Computer::send(const Command& c, std::uint32_t time_us) {
  Packet p;
  p.port = Port::Command;
  p.seq = ++shared_.command_seq;
  p.time_us = time_us;  // of the sensor data it answers, so that the other side can measure the whole delay
  p.add(c.elevator);
  p.add(c.aileron);
  p.add(c.rudder);
  p.add(c.throttle);
  Buffer b{};
  io_.write(Port::Command, std::span<const std::uint8_t>(b).first(encode(p, b)));
}

// MONITOR: watches the other tasks, and flies the aircraft if CONTROL cannot.
void Computer::monitor() {
  const std::uint64_t now = os_.now_us();
  ++monitor_runs_;
  const TaskStats control = os_.stats(static_cast<std::size_t>(Job::Control));
  std::uint32_t other = 0;
  for (std::size_t i = 0; i < kJobs; ++i) {
    if (i != static_cast<std::size_t>(Job::Control)) other += os_.stats(i).missed;
  }
  const Guard guard(os_);
  if (shared_.frames != seen_frames_ || alive_ == 0) {
    seen_frames_ = shared_.frames;
    alive_ = now;
  }
  take_over_ = shared_.tripped || now - alive_ > kStoppedUs;
  if (control.missed != seen_missed_) {
    seen_missed_ = control.missed;
    late_ = now;
  }
  if (other != seen_other_) {
    seen_other_ = other;
    other_late_ = now;
  }
  shared_.faults.set(kControlLate, late_ != 0 && now - late_ < kQuietUs, now);
  shared_.faults.set(kTaskLate, other_late_ != 0 && now - other_late_ < kQuietUs, now);
  shared_.faults.set(kControlStopped, take_over_, now);
}

void Computer::monitor_end() {
  if (!take_over_ || monitor_runs_ % 2 != 0) return;  // 50 a second
  const Guard guard(os_);
  if (!shared_.tripped) {  // for the rest of the flight
    shared_.tripped = true;
    shared_.mode = Mode::Backup;
    shared_.bank_command = 0.0F;
  }
  send(backup(shared_.estimate, shared_.usual_pitch, shared_.command), shared_.estimate.time_us);
}

// INPUTS: sensors to one estimate.
void Computer::read() { inputs_.step(io_, os_.now_us()); }

void Computer::read_end() {
  const Guard guard(os_);
  shared_.estimate = inputs_.estimate();
  shared_.gps = inputs_.gps();
  inputs_.report(shared_.faults, os_.now_us());
}

// CONTROL: estimate and steering to commands.
void Computer::control() {
  Estimate e;
  Steering s;
  {
    const Guard guard(os_);
    e = shared_.estimate;
    s = shared_.steering;
  }
  answers_ = e.time_us;
  control_.step(e, s);
}

void Computer::control_end() {
  const Guard guard(os_);
  ++shared_.frames;
  if (shared_.tripped || control_.mode() == Mode::Waiting) return;
  shared_.command = control_.command();
  shared_.mode = control_.mode();
  shared_.target = control_.target();
  shared_.bank_command = control_.bank_command();
  shared_.usual_pitch = control_.usual_pitch();
  send(shared_.command, answers_);
}

// GUIDANCE: position to steering.
void Computer::guide() {
  Estimate e;
  GpsFix g;
  {
    const Guard guard(os_);
    e = shared_.estimate;
    g = shared_.gps;
  }
  guidance_.step(e, g);
}

void Computer::guide_end() {
  const Guard guard(os_);
  shared_.steering = guidance_.steering();
  guidance_.report(shared_.faults, os_.now_us());
}

// TELEMETRY: what is going on, for people and recordings.
void Computer::tell() {
  Packet& p = telemetry_;
  const Guard guard(os_);
  const Shared& s = shared_;
  p = Packet{};
  p.port = Port::Telemetry;
  p.seq = ++telemetry_seq_;
  p.time_us = static_cast<std::uint32_t>(os_.now_us());
  p.add(static_cast<std::uint32_t>(s.mode) | (static_cast<std::uint32_t>(s.target.waypoint) << 8U));
  p.add(static_cast<std::uint32_t>(s.faults.active() & 0xFFFFFFFFU));
  p.add(static_cast<std::uint32_t>(s.faults.active() >> 32U));
  p.add(s.estimate.eas);
  p.add(s.estimate.alt);
  p.add(s.estimate.roll);
  p.add(s.estimate.pitch);
  p.add(s.estimate.heading);
  p.add(s.target.eas);
  p.add(s.target.alt);
  p.add(s.bank_command);
  p.add(s.target.off_track);
  // One line of the journal each time, over and over, so that a lost packet costs a delay and not a report.
  const std::size_t kept = s.faults.kept();
  p.add(static_cast<std::uint32_t>(kept));
  if (kept > 0) {
    if (next_report_ >= kept) next_report_ = 0;
    const Report& r = s.faults.at(next_report_);
    p.add(static_cast<std::uint32_t>(next_report_));
    p.add(r.time_ms);
    p.add(static_cast<std::uint32_t>(r.code) | (r.active ? 0x100U : 0U));
    ++next_report_;
  }
}

void Computer::tell_end() {
  Buffer b{};
  const std::size_t n = encode(telemetry_, b);
  const Guard guard(os_);
  io_.write(Port::Telemetry, std::span<const std::uint8_t>(b).first(n));
}

}  // namespace fsw
