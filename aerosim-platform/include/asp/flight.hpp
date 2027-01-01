#pragma once
#include <memory>
#include <string>
#include <vector>

#include "asp/model.hpp"
#include "asp/scenario.hpp"

namespace asp {

// An aircraft flown by the flight computer. The two are joined only by packets, over links that can fail:
// JSBSim -> sensors -> links -> flight computer (its own tasks and clock) -> command link -> JSBSim.
class PilotedAircraft final : public Model {
 public:
  PilotedAircraft(const AircraftSpec& spec, const std::string& data);
  ~PilotedAircraft() override;
  PilotedAircraft(const PilotedAircraft&) = delete;
  PilotedAircraft& operator=(const PilotedAircraft&) = delete;
  PilotedAircraft(PilotedAircraft&&) = delete;
  PilotedAircraft& operator=(PilotedAircraft&&) = delete;

  void step() override;
  [[nodiscard]] VehicleState state() const override;
  [[nodiscard]] std::uint32_t rate_hz() const override;
  [[nodiscard]] bool ended() const override;
  [[nodiscard]] std::vector<Event> events() const override;

 private:
  struct Impl;  // NOLINT(cppcoreguidelines-virtual-class-destructor): final, and never deleted as an fsw::Io
  std::unique_ptr<Impl> impl_;
};

}  // namespace asp
