#pragma once
#include <gtest/gtest.h>

#include <cmath>
#include <fstream>
#include <numbers>
#include <sstream>
#include <stdexcept>
#include <string>

#include "spacelab/orbit.hpp"

namespace spacelab::test {

inline constexpr double kPi = std::numbers::pi;
inline constexpr double kDeg = kPi / 180.0;

inline std::ifstream open(const std::string& name) {
  std::ifstream f(std::string(SPACELAB_ROOT "/data/") + name, std::ios::binary);
  if (!f) throw std::runtime_error("missing test data: " + name);
  return f;
}
inline std::string read_all(const std::string& name) {
  std::ostringstream s;
  s << open(name).rdbuf();
  return s.str();
}
inline EarthRotationTable rotation() {
  auto f = open("snapshot/earth_rotation.csv");
  return EarthRotationTable::read(f);
}
inline Ephemeris nasa() {
  auto f = open("snapshot/iss_nasa.oem");
  return Ephemeris::read(f);
}
// Names the requirement that the running test proves; tools/trace.py reads it from the report.
inline void verifies(const std::string& ids) { ::testing::Test::RecordProperty("verifies", ids); }
inline void measured(const std::string& what, double value) {
  std::ostringstream s;
  s.precision(4);
  s << value;
  ::testing::Test::RecordProperty(what, s.str());
}

}  // namespace spacelab::test
