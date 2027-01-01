#include "asp/engine.hpp"

#include <algorithm>
#include <utility>

#include "asp/aircraft.hpp"
#include "asp/flight.hpp"
#include "asp/orbit.hpp"

namespace asp {

namespace {

std::vector<std::unique_ptr<Model>> build(const Scenario& scenario, const std::string& data) {
  std::vector<std::unique_ptr<Model>> models;
  for (const VehicleSpec& v : scenario.vehicles) {
    try {
      if (const auto* a = std::get_if<AircraftSpec>(&v.spec)) {
        if (a->flight) {
          models.push_back(std::make_unique<PilotedAircraft>(*a, data));
        } else {
          models.push_back(std::make_unique<Aircraft>(*a, data));
        }
      } else {
        models.push_back(std::make_unique<Spacecraft>(std::get<SpacecraftSpec>(v.spec)));
      }
    } catch (const std::exception& e) {
      throw Error("vehicle \"" + v.name + "\": " + e.what());
    }
  }
  return models;
}

}  // namespace

const char* to_string(Status s) {
  switch (s) {
    case Status::Ok: return "OK";
    case Status::Ended: return "ENDED";
    case Status::Fault: return "FAULT";
  }
  return "?";
}

Engine::Engine(const Scenario& scenario, const std::string& data, unsigned threads)
    : Engine(build(scenario, data), scenario.record_hz, threads) {}

Engine::Engine(std::vector<std::unique_ptr<Model>> models, std::uint32_t record_hz, unsigned threads) : pool_(threads) {
  for (auto& m : models) {
    if (!m) throw Error("a vehicle has no model");
    slots_.emplace_back().model = std::move(m);
  }
  check(record_hz);
}

void Engine::check(std::uint32_t record_hz) {
  if (record_hz == 0) throw Error("record_hz must be at least 1");
  for (Slot& s : slots_) {
    const std::uint32_t rate = s.model->rate_hz();
    if (rate == 0 || rate % record_hz != 0) throw Error("a vehicle's rate_hz must be a multiple of record_hz");
    s.steps_per_moment = rate / record_hz;
    s.last = s.model->state();
  }
}

// Runs on a worker thread. Touches nothing but its own slot, and lets no exception out.
void Engine::advance(Slot& slot, std::uint32_t vehicle, std::uint64_t from, std::uint64_t to) {
  slot.ready.clear();
  for (std::uint64_t moment = from; moment <= to; ++moment) {
    if (slot.status == Status::Ok && moment > 0) {
      try {
        for (std::uint32_t i = 0; i < slot.steps_per_moment && !slot.model->ended(); ++i) slot.model->step();
        const VehicleState now = slot.model->state();
        if (finite(now)) {
          slot.last = now;
          if (slot.model->ended()) slot.status = Status::Ended;
        } else {
          slot.status = Status::Fault;
          slot.reason = "the state is not a finite number";
        }
      } catch (const std::exception& e) {
        slot.status = Status::Fault;
        slot.reason = e.what();
      } catch (...) {
        slot.status = Status::Fault;
        slot.reason = "unknown error in the model";
      }
    }
    slot.ready.push_back({vehicle, moment, slot.status, slot.last});
  }
}

void Engine::run_to(std::uint64_t moment, const Observer& observe) {
  while (!started_ || moment_ < moment) {
    const std::uint64_t from = started_ ? moment_ + 1 : 0;
    const std::uint64_t to = std::min(moment, from + kAhead - 1);
    pool_.for_each(slots_.size(), [&](std::size_t i) { advance(slots_[i], static_cast<std::uint32_t>(i), from, to); });
    started_ = true;
    moment_ = to;
    if (!observe) continue;
    for (std::size_t k = 0; k <= to - from; ++k) {
      for (const Slot& s : slots_) observe(s.ready[k]);
    }
  }
}

}  // namespace asp
