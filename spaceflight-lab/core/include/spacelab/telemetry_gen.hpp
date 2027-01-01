// Generated from interfaces/telemetry.toml by tools/make_telemetry.py. Do not edit.
#pragma once
#include <array>
#include <cstdint>
#include <string_view>

namespace spacelab::tlm {

struct Orbit {
  static constexpr std::uint16_t kApid = 100;
  static constexpr int kPeriod = 1;  // s
  double pos_x = 0;
  double pos_y = 0;
  double pos_z = 0;
  double vel_x = 0;
  double vel_y = 0;
  double vel_z = 0;
  double lat = 0;
  double lon = 0;
  double alt = 0;
  float sunlight = 0;
  template <class Writer>
  void write(Writer& w) const {
    w.f64(pos_x);
    w.f64(pos_y);
    w.f64(pos_z);
    w.f64(vel_x);
    w.f64(vel_y);
    w.f64(vel_z);
    w.f64(lat);
    w.f64(lon);
    w.f64(alt);
    w.f32(sunlight);
  }
};

struct Power {
  static constexpr std::uint16_t kApid = 101;
  static constexpr int kPeriod = 1;  // s
  float bus_v = 0;
  float battery_i = 0;
  float battery_soc = 0;
  float array_w = 0;
  float load_w = 0;
  float string1_a = 0;
  float string2_a = 0;
  float string3_a = 0;
  float string4_a = 0;
  float heater_a = 0;
  std::uint8_t heater_cmd = 0;
  std::uint8_t payload_on = 0;
  template <class Writer>
  void write(Writer& w) const {
    w.f32(bus_v);
    w.f32(battery_i);
    w.f32(battery_soc);
    w.f32(array_w);
    w.f32(load_w);
    w.f32(string1_a);
    w.f32(string2_a);
    w.f32(string3_a);
    w.f32(string4_a);
    w.f32(heater_a);
    w.u8(heater_cmd);
    w.u8(payload_on);
  }
};

struct Thermal {
  static constexpr std::uint16_t kApid = 102;
  static constexpr int kPeriod = 5;  // s
  float t_battery = 0;
  float t_avionics = 0;
  float t_structure = 0;
  float t_array = 0;
  template <class Writer>
  void write(Writer& w) const {
    w.f32(t_battery);
    w.f32(t_avionics);
    w.f32(t_structure);
    w.f32(t_array);
  }
};

struct Status {
  static constexpr std::uint16_t kApid = 103;
  static constexpr int kPeriod = 5;  // s
  std::uint8_t mode = 0;
  std::uint32_t uptime = 0;
  std::uint16_t findings = 0;
  template <class Writer>
  void write(Writer& w) const {
    w.u8(mode);
    w.u32(uptime);
    w.u16(findings);
  }
};

struct Event {
  static constexpr std::uint16_t kApid = 104;
  static constexpr int kPeriod = 0;  // s
  std::uint8_t code = 0;
  float value = 0;
  template <class Writer>
  void write(Writer& w) const {
    w.u8(code);
    w.f32(value);
  }
};

enum class EventCode : std::uint8_t {
  kSunrise = 1,
  kSunset = 2,
  kPayloadOff = 10,
  kPayloadOn = 11,
  kStringLost = 20,
  kHeaterStuck = 21,
  kHeaterDead = 22,
  kSensorFrozen = 23,
  kFoundClear = 30,
};
// Places in Status::findings.
enum class Finding : std::uint8_t {
  kStringLost = 0,
  kHeaterStuck = 1,
  kHeaterDead = 2,
  kSensorFrozen = 3,
};

enum class Fault : std::uint8_t {
  kArrayString = 0,
  kArrayHalf = 1,
  kHeaterStuck = 2,
  kHeaterDead = 3,
  kSensorFrozen = 4,
  kRadiatorCovered = 5,
  kLinkNoise = 6,
};
inline constexpr std::array<std::string_view, 7> kFaultNames = {"array_string", "array_half", "heater_stuck", "heater_dead", "sensor_frozen", "radiator_covered", "link_noise"};

}  // namespace spacelab::tm
