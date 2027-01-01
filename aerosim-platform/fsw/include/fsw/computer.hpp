#pragma once
#include <array>
#include <cstdint>

#include "fsw/control.hpp"
#include "fsw/faults.hpp"
#include "fsw/guidance.hpp"
#include "fsw/inputs.hpp"
#include "fsw/os.hpp"

namespace fsw {

struct Config {
  Route route;
  float throttle = 0.0F;  // the lever at engagement, 0 to 1
};

enum class Job : std::uint8_t { Monitor, Inputs, Telemetry, Control, Guidance };
inline constexpr std::size_t kJobs = 5;
inline constexpr std::array<const char*, kJobs> kJobNames{"MONITOR", "INPUTS", "TELEMETRY", "CONTROL", "GUIDANCE"};

// The flight computer: five tasks, and the data they share. Nothing here uses the heap, and one object is one independent computer.
class Computer {
 public:
  Computer(const Config& config, Os& os, Io& io);
  // Gives the tasks to the operating system, in the order of Job. False if it has no room.
  [[nodiscard]] bool start();

 private:
  template <void (Computer::*F)()>
  static void call(void* self) {
    (static_cast<Computer*>(self)->*F)();
  }
  void monitor();
  void monitor_end();
  void read();
  void read_end();
  void tell();
  void tell_end();
  void control();
  void control_end();
  void guide();
  void guide_end();
  void send(const Command& c, std::uint32_t time_us);

  Os& os_;
  Io& io_;
  // Each belongs to one task.
  Inputs inputs_;
  Guidance guidance_;
  Control control_;
  std::uint32_t seen_frames_ = 0, seen_missed_ = 0, seen_other_ = 0, monitor_runs_ = 0, telemetry_seq_ = 0, answers_ = 0;
  std::uint64_t alive_ = 0, late_ = 0, other_late_ = 0;
  std::size_t next_report_ = 0;
  Packet telemetry_;
  bool take_over_ = false;
  // Shared: only under the lock.
  struct Shared {
    Estimate estimate;
    GpsFix gps;
    Steering steering;
    Command command;
    Steering target;
    Mode mode = Mode::Waiting;
    float bank_command = 0, usual_pitch = 0;
    std::uint32_t frames = 0, command_seq = 0;
    bool tripped = false;
    FaultLog faults;
  } shared_;
};

}  // namespace fsw
