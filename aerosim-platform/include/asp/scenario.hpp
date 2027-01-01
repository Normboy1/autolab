#pragma once
// Scenario files: docs/icd.md, section 4.
#include <array>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

namespace asp {

// A scenario, recording or aircraft file that cannot be used. The message is meant for the person who wrote the file.
class Error : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

// Offsets from the trimmed position, held until the next one.
struct Controls {
  double elevator = 0, aileron = 0, rudder = 0, throttle = 0;
};

struct TimedInput {
  double t = 0;
  Controls controls;
};

struct WaypointSpec {
  double lat_deg = 0, lon_deg = 0, alt_m = 0, airspeed_mps = 0;  // equivalent airspeed
};

enum class FaultKind { Bias, Drift, Noise, Frozen, Silent, Invalid, Hang, Slow };

// Something to break on purpose.
struct FaultSpec {
  double t = 0, until = 1e300;
  int unit = -1;    // sensor unit, in the order of fsw::Port
  int task = -1;    // or a task of the flight computer, in the order of fsw::Job
  int signal = -1;  // of the unit; -1: all
  FaultKind kind = FaultKind::Bias;
  double value = 0;
};

struct LinkSpec {
  double delay_ms = 0, jitter_ms = 0;  // the jitter is spread evenly from 0 to this
  double loss = 0, damage = 0;         // share of the packets
};

struct FlightSpec {
  std::vector<WaypointSpec> route;
  std::vector<FaultSpec> faults;
  std::array<LinkSpec, 9> links{};  // in the order of fsw::Port
};

// The signals of a sensor unit, in the order in its packets.
[[nodiscard]] const std::vector<std::string>& signal_names(std::size_t unit);

struct AircraftSpec {
  std::string model;
  std::uint32_t rate_hz = 120;
  double lat_deg = 0, lon_deg = 0, alt_m = 0, airspeed_mps = 0, heading_deg = 0;
  std::array<double, 3> wind_mps{};
  int turbulence = 0;
  int seed = 0;
  std::vector<TimedInput> inputs;
  std::optional<FlightSpec> flight;  // flown by the flight computer
};

struct SpacecraftSpec {
  std::uint32_t rate_hz = 20;
  bool j2 = true;
  double a_km = 0, e = 0, i_deg = 0, raan_deg = 0, argp_deg = 0, nu_deg = 0;
};

struct VehicleSpec {
  std::string name;
  std::variant<AircraftSpec, SpacecraftSpec> spec;
};

struct Scenario {
  std::string name;
  double duration_s = 0;
  std::uint32_t record_hz = 20;
  std::vector<VehicleSpec> vehicles;
  std::string json;  // the text it came from, in one fixed form, for the recording

  // Recorded moments after the one at time 0.
  [[nodiscard]] std::uint64_t moments() const;
};

[[nodiscard]] Scenario parse_scenario(const std::string& text);
[[nodiscard]] Scenario load_scenario(const std::string& path);

}  // namespace asp
