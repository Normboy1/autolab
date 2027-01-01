#pragma once
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "asp/model.hpp"
#include "asp/scenario.hpp"
#include "asp/thread_pool.hpp"

namespace asp {

struct Sample {
  std::uint32_t vehicle = 0;
  std::uint64_t moment = 0;
  Status status = Status::Ok;
  VehicleState state;
};

class Engine {
 public:
  using Observer = std::function<void(const Sample&)>;

  // threads: 1 to 64, or 0 for one per processor. data: JSBSim's folder.
  Engine(const Scenario& scenario, const std::string& data, unsigned threads);
  // For tests and other programs: ready-made models.
  Engine(std::vector<std::unique_ptr<Model>> models, std::uint32_t record_hz, unsigned threads);

  // Run to a recorded moment. The observer is called on this thread, ordered by moment and then vehicle.
  void run_to(std::uint64_t moment, const Observer& observe);
  [[nodiscard]] std::uint64_t moment() const { return moment_; }
  [[nodiscard]] Status status(std::size_t vehicle) const { return slots_.at(vehicle).status; }
  // Why a vehicle is marked FAULT.
  [[nodiscard]] const std::string& reason(std::size_t vehicle) const { return slots_.at(vehicle).reason; }
  [[nodiscard]] std::vector<Event> events(std::size_t vehicle) const { return slots_.at(vehicle).model->events(); }
  [[nodiscard]] unsigned threads() const { return pool_.size(); }

  static constexpr std::uint64_t kAhead = 64;  // recorded moments a vehicle may run before waiting for the others

 private:
  struct Slot {
    std::unique_ptr<Model> model;
    std::uint32_t steps_per_moment = 1;
    Status status = Status::Ok;
    std::string reason;
    VehicleState last;
    std::vector<Sample> ready;
  };
  void check(std::uint32_t record_hz);
  static void advance(Slot& slot, std::uint32_t vehicle, std::uint64_t from, std::uint64_t to);

  std::vector<Slot> slots_;
  ThreadPool pool_;
  std::uint64_t moment_ = 0;
  bool started_ = false;
};

[[nodiscard]] const char* to_string(Status s);

}  // namespace asp
