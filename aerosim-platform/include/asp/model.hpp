#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "asp/state.hpp"

namespace asp {

// Something worth telling people, such as a fault that the flight computer found.
struct Event {
  double t = 0;
  std::string text;
};

// Anything the engine can simulate. One thread at a time calls into a model, and models share nothing with each other.
class Model {
 public:
  Model() = default;
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;
  Model(Model&&) = delete;
  Model& operator=(Model&&) = delete;
  virtual ~Model() = default;

  // Advance by exactly one step of 1 / rate_hz(). May throw: the engine then freezes this vehicle and marks it FAULT.
  virtual void step() = 0;
  [[nodiscard]] virtual VehicleState state() const = 0;
  [[nodiscard]] virtual std::uint32_t rate_hz() const = 0;
  // True when the vehicle has reached a normal end, such as the ground.
  [[nodiscard]] virtual bool ended() const { return false; }
  // In order of time.
  [[nodiscard]] virtual std::vector<Event> events() const { return {}; }
};

}  // namespace asp
