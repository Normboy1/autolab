#pragma once
#include <cstdint>
#include <memory>
#include <string>

#include "asp/model.hpp"
#include "asp/scenario.hpp"

namespace asp {

// A six-degree-of-freedom aircraft computed by JSBSim, trimmed for level flight at the start.
class Aircraft final : public Model {
 public:
  // data: the folder with JSBSim's aircraft/, engine/ and systems/.
  Aircraft(const AircraftSpec& spec, const std::string& data);
  ~Aircraft() override;
  Aircraft(const Aircraft&) = delete;
  Aircraft& operator=(const Aircraft&) = delete;
  Aircraft(Aircraft&&) = delete;
  Aircraft& operator=(Aircraft&&) = delete;

  void step() override;
  [[nodiscard]] VehicleState state() const override;
  [[nodiscard]] std::uint32_t rate_hz() const override { return spec_.rate_hz; }
  [[nodiscard]] bool ended() const override;

  void set_controls(const Controls& offsets);

 private:
  struct Impl;
  AircraftSpec spec_;
  std::unique_ptr<Impl> impl_;
  std::uint64_t steps_ = 0;
  std::size_t next_input_ = 0;
};

// FNV-1a over every file of an aircraft, so that a recording can tell whether the aircraft has changed since.
[[nodiscard]] std::uint64_t aircraft_hash(const std::string& data, const std::string& model);

}  // namespace asp
