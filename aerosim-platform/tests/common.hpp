#pragma once
#include <gtest/gtest.h>

#include <filesystem>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "asp/engine.hpp"
#include "asp/log.hpp"
#include "asp/scenario.hpp"

// Names the requirements a test verifies. tools/trace.py reads them from the test report.
#define VERIFIES(ids) ::testing::Test::RecordProperty("verifies", ids)

inline const std::string kData = ASP_JSBSIM_DATA;

inline asp::Scenario mixed(double seconds = 10.0) {
  return asp::parse_scenario(R"({"name": "mixed", "duration_s": )" + std::to_string(seconds) + R"(, "record_hz": 20, "vehicles": [
    {"type": "aircraft", "name": "a", "model": "c172x", "lat_deg": 40, "alt_m": 1500, "airspeed_mps": 55, "heading_deg": 90,
     "inputs": [{"t": 1, "elevator": -0.2}, {"t": 2, "elevator": 0.1, "aileron": 0.1}]},
    {"type": "aircraft", "name": "b", "model": "c172x", "lat_deg": 40, "alt_m": 1500, "airspeed_mps": 55, "wind_mps": [5, -3, 0], "turbulence": 4, "seed": 3},
    {"type": "aircraft", "name": "c", "model": "c172p", "lat_deg": -20, "alt_m": 800, "airspeed_mps": 50, "turbulence": 2, "seed": 4},
    {"type": "aircraft", "name": "f", "model": "c172p", "rate_hz": 200, "lat_deg": 40, "alt_m": 1000, "airspeed_mps": 55, "turbulence": 3, "seed": 5,
     "flight_computer": {"route": [{"lat_deg": 40.05, "lon_deg": 0.02, "alt_m": 1050, "airspeed_mps": 52}],
       "faults": [{"t": 3, "where": "air2", "kind": "bias", "signal": "airspeed", "value": 20}],
       "links": [{"where": "all", "delay_ms": 30, "jitter_ms": 40, "loss": 0.1, "damage": 0.05}]}},
    {"type": "spacecraft", "name": "s", "a_km": 6778.137, "e": 0.001, "i_deg": 51.6}]})");
}

inline asp::AircraftSpec cessna() {
  asp::AircraftSpec a;
  a.model = "c172x";
  a.lat_deg = 40.0;
  a.alt_m = 1500.0;
  a.airspeed_mps = 55.0;
  a.heading_deg = 90.0;
  return a;
}

// Its name is new each time: ctest runs the same test in several processes at once.
class TempFile {
 public:
  TempFile() {
    const auto* t = ::testing::UnitTest::GetInstance()->current_test_info();
    path_ = (std::filesystem::temp_directory_path() / (std::string("asp_") + t->test_suite_name() + "_" + t->name() + "_" + std::to_string(std::random_device{}()) + ".asp")).string();
  }
  ~TempFile() {
    std::error_code ec;
    std::filesystem::remove(path_, ec);
  }
  TempFile(const TempFile&) = delete;
  TempFile& operator=(const TempFile&) = delete;
  [[nodiscard]] const std::string& path() const { return path_; }

 private:
  std::string path_;
};
