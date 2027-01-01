#pragma once
// What the flight software needs from an operating system and a board. The simulation provides both (asp/sim_os.hpp, src/flight.cpp);
// FreeRTOS and a serial link provide them in milestone 4.
#include <cstddef>
#include <cstdint>
#include <span>

#include "fsw/packet.hpp"

namespace fsw {

// A job that runs once per period and never blocks. begin takes its inputs and calculates; end gives out the results. On a real processor one
// follows the other at once, and the time between them is the calculation. The simulation puts budget_us, and any preemption, between them.
struct Task {
  const char* name = "";
  std::uint8_t priority = 0;  // higher runs first
  std::uint32_t period_us = 0, offset_us = 0, deadline_us = 0, budget_us = 0;
  void (*begin)(void*) = nullptr;
  void (*end)(void*) = nullptr;
  void* arg = nullptr;
};

struct TaskStats {
  std::uint32_t finished = 0;
  std::uint32_t missed = 0;    // finished after the deadline, or a release skipped because the job before was still running
  std::uint32_t worst_us = 0;  // longest time from release to finish
};

class Os {
 public:
  Os() = default;
  Os(const Os&) = delete;
  Os& operator=(const Os&) = delete;
  Os(Os&&) = delete;
  Os& operator=(Os&&) = delete;
  virtual bool add(const Task& task) = 0;
  [[nodiscard]] virtual std::uint64_t now_us() const = 0;
  [[nodiscard]] virtual TaskStats stats(std::size_t task) const = 0;
  // Around data shared by tasks. Short: nothing else runs.
  virtual void lock() = 0;
  virtual void unlock() = 0;

 protected:
  ~Os() = default;
};

class Guard {
 public:
  explicit Guard(Os& os) : os_(os) { os_.lock(); }
  ~Guard() { os_.unlock(); }
  Guard(const Guard&) = delete;
  Guard& operator=(const Guard&) = delete;
  Guard(Guard&&) = delete;
  Guard& operator=(Guard&&) = delete;

 private:
  Os& os_;
};

class Io {
 public:
  Io() = default;
  Io(const Io&) = delete;
  Io& operator=(const Io&) = delete;
  Io(Io&&) = delete;
  Io& operator=(Io&&) = delete;
  // The next packet that has arrived from a sensor, or 0 bytes.
  virtual std::size_t read(Port port, Buffer& into) = 0;
  virtual void write(Port port, std::span<const std::uint8_t> bytes) = 0;

 protected:
  ~Io() = default;
};

}  // namespace fsw
