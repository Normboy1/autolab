#include "common.hpp"

namespace {
using asp::parse_scenario;

std::string with(const std::string& vehicle, const std::string& top = R"("duration_s": 10)") {
  return R"({"name": "x", )" + top + R"(, "vehicles": [)" + vehicle + "]}";
}
const std::string kSat = R"({"type": "spacecraft", "name": "s", "a_km": 7000, "e": 0, "i_deg": 10})";
const std::string kPlane = R"("type": "aircraft", "name": "p", "model": "c172x", "alt_m": 1000, "airspeed_mps": 50)";

// The message must name the key, so that a person can find the mistake.
void rejects(const std::string& text, const std::string& key) {
  try {
    (void)parse_scenario(text);
    ADD_FAILURE() << "accepted: " << text;
  } catch (const asp::Error& e) {
    EXPECT_NE(std::string(e.what()).find(key), std::string::npos) << e.what();
  }
}
}  // namespace

TEST(Scenario, ReadsAGoodOne) {
  VERIFIES("CFG-001");
  const asp::Scenario s = mixed();
  EXPECT_EQ(s.vehicles.size(), 4U);
  EXPECT_EQ(s.moments(), 200U);
  const auto& a = std::get<asp::AircraftSpec>(s.vehicles[0].spec);
  EXPECT_EQ(a.rate_hz, 120U);
  ASSERT_EQ(a.inputs.size(), 2U);
  EXPECT_EQ(a.inputs[1].controls.elevator, 0.1);
  EXPECT_EQ(asp::parse_scenario(s.json).json, s.json);
}

TEST(Scenario, RejectsMistakesByName) {
  VERIFIES("CFG-001");
  rejects("{", "JSON");
  rejects("[]", "scenario");
  rejects(R"({"name": "x", "duration_s": 10, "vehicles": []})", "vehicles");
  rejects(with(kSat, R"("durations": 10)"), "duration_s");
  rejects(with(kSat, R"("duration_s": 10, "colour": 1)"), "colour");
  rejects(with(kSat, R"("duration_s": "10")"), "duration_s");
  rejects(with(kSat, R"("duration_s": 0)"), "duration_s");
  rejects(with(kSat, R"("duration_s": 0.123)"), "duration_s");
  rejects(with(kSat, R"("duration_s": 10, "record_hz": 7)"), "rate_hz");
  rejects(with(kSat, R"("duration_s": 10, "record_hz": 2.5)"), "record_hz");
  rejects(with(kSat + "," + kSat), "name");
  rejects(with(R"({"type": "submarine", "name": "s"})"), "type");
  rejects(with(R"({"type": "spacecraft", "name": "s", "a_km": 6400, "e": 0, "i_deg": 10})"), "a_km");
  rejects(with(R"({"type": "spacecraft", "name": "s", "a_km": 9000, "e": 0.5, "i_deg": 10})"), "a_km");
  rejects(with(R"({"type": "spacecraft", "name": "s", "a_km": 9000, "e": 0, "i_deg": 10, "alt_m": 5})"), "alt_m");
  rejects(with("{" + kPlane + R"(, "rate_hz": 0})"), "rate_hz");
  rejects(with("{" + kPlane + R"(, "rate_hz": 130})"), "rate_hz");
  rejects(with("{" + kPlane + R"(, "rate_hz": 99999999999})"), "rate_hz");
  rejects(with("{" + kPlane + R"(, "lat_deg": 91})"), "lat_deg");
  rejects(with("{" + kPlane + R"(, "lat_deg": 1e999})"), "");
  rejects(with("{" + kPlane + R"(, "wind_mps": [1, 2]})"), "wind_mps");
  rejects(with("{" + kPlane + R"(, "wind_mps": [1, 2, "3"]})"), "wind_mps");
  rejects(with("{" + kPlane + R"(, "inputs": [{"t": 2}, {"t": 1}]})"), "inputs[1].t");
  rejects(with("{" + kPlane + R"(, "inputs": [{"t": 2, "flaps": 1}]})"), "flaps");
  rejects(with(R"({"type": "aircraft", "name": "p", "model": "../../x", "alt_m": 1000, "airspeed_mps": 50})"), "model");
}
