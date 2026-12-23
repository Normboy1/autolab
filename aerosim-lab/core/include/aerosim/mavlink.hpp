#pragma once
// Minimal, dependency-free MAVLink v2 implementation for the messages the lab
// uses: the PX4 simulator interface (HIL_*) and a ground-control-station link
// (QGroundControl, MAVSDK, pymavlink).  Wire format and CRC follow the MAVLink
// specification (common.xml); tests check every message byte-for-byte against
// pymavlink.  MAVLink v1 frames are accepted on input.
#include <array>
#include <cstring>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace aerosim::mavlink {

enum MsgId : uint32_t {
  HEARTBEAT = 0, SYS_STATUS = 1, SYSTEM_TIME = 2, PARAM_REQUEST_READ = 20, PARAM_REQUEST_LIST = 21, PARAM_VALUE = 22,
  GPS_RAW_INT = 24, ATTITUDE = 30, LOCAL_POSITION_NED = 32, GLOBAL_POSITION_INT = 33, MISSION_REQUEST_LIST = 43,
  MISSION_COUNT = 44, MANUAL_CONTROL = 69, VFR_HUD = 74, COMMAND_LONG = 76, COMMAND_ACK = 77,
  SET_POSITION_TARGET_LOCAL_NED = 84, HIL_ACTUATOR_CONTROLS = 93, HIL_SENSOR = 107, HIL_GPS = 113,
  HIL_STATE_QUATERNION = 115
};

/// CRC_EXTRA and full payload length of a supported message; false if unknown.
bool message_info(uint32_t msgid, uint8_t& crc_extra, uint8_t& length);
uint16_t crc_x25(const uint8_t* data, size_t n, uint16_t crc = 0xFFFF);

struct Message {
  uint32_t msgid = 0;
  uint8_t sysid = 0, compid = 0, seq = 0;
  std::vector<uint8_t> payload;   // always padded to the full length on receive
};

/// Frame a payload as MAVLink v2 (trailing zero bytes trimmed, as the spec requires).
std::vector<uint8_t> encode(uint32_t msgid, const std::vector<uint8_t>& payload, uint8_t sysid, uint8_t compid,
                            uint8_t seq);

/// Incremental byte-stream parser (TCP or UDP), v1 and v2, CRC-checked.
class Parser {
 public:
  void feed(const uint8_t* data, size_t n, std::vector<Message>& out);
  uint64_t bad_crc = 0, unknown = 0;

 private:
  std::vector<uint8_t> buf_;
};

// --------------------------------------------------------------------------- payloads
/// Little-endian packer that follows the MAVLink wire order of each message.
struct Writer {
  std::vector<uint8_t> b;
  template <typename T> Writer& put(T v) {
    const auto* p = reinterpret_cast<const uint8_t*>(&v);
    b.insert(b.end(), p, p + sizeof(T));
    return *this;
  }
  Writer& chars(const std::string& s, size_t n) {
    for (size_t i = 0; i < n; ++i) b.push_back(i < s.size() ? static_cast<uint8_t>(s[i]) : 0);
    return *this;
  }
};
struct Reader {
  const std::vector<uint8_t>& b;
  size_t i = 0;
  template <typename T> T get() {
    T v{};
    if (i + sizeof(T) <= b.size()) std::memcpy(&v, b.data() + i, sizeof(T));
    i += sizeof(T);
    return v;
  }
};

struct Heartbeat { uint32_t custom_mode = 0; uint8_t type = 2, autopilot = 0, base_mode = 0, system_status = 4, version = 3; };
struct HilSensor {
  uint64_t time_usec = 0;
  float xacc = 0, yacc = 0, zacc = 0, xgyro = 0, ygyro = 0, zgyro = 0, xmag = 0, ymag = 0, zmag = 0;
  float abs_pressure = 0, diff_pressure = 0, pressure_alt = 0, temperature = 0;
  uint32_t fields_updated = 0;
  uint8_t id = 0;
};
struct HilGps {
  uint64_t time_usec = 0;
  int32_t lat = 0, lon = 0, alt = 0;
  uint16_t eph = 100, epv = 100, vel = 0;
  int16_t vn = 0, ve = 0, vd = 0;
  uint16_t cog = 0;
  uint8_t fix_type = 3, satellites_visible = 12, id = 0;
  uint16_t yaw = 0;
};
struct HilStateQuaternion {
  uint64_t time_usec = 0;
  float q[4] = {1, 0, 0, 0};
  float rollspeed = 0, pitchspeed = 0, yawspeed = 0;
  int32_t lat = 0, lon = 0, alt = 0;
  int16_t vx = 0, vy = 0, vz = 0;
  uint16_t ind_airspeed = 0, true_airspeed = 0;
  int16_t xacc = 0, yacc = 0, zacc = 0;
};
struct HilActuatorControls { uint64_t time_usec = 0, flags = 0; float controls[16] = {}; uint8_t mode = 0; };
struct ManualControl { int16_t x = 0, y = 0, z = 0, r = 0; uint16_t buttons = 0; uint8_t target = 0; };
struct SetPositionTargetLocalNed {
  uint32_t time_boot_ms = 0;
  float x = 0, y = 0, z = 0, vx = 0, vy = 0, vz = 0, afx = 0, afy = 0, afz = 0, yaw = 0, yaw_rate = 0;
  uint16_t type_mask = 0;
  uint8_t target_system = 0, target_component = 0, coordinate_frame = 1;
};
struct CommandLong {
  float param[7] = {};
  uint16_t command = 0;
  uint8_t target_system = 0, target_component = 0, confirmation = 0;
};

std::vector<uint8_t> pack(const Heartbeat& m);
std::vector<uint8_t> pack(const HilSensor& m);
std::vector<uint8_t> pack(const HilGps& m);
std::vector<uint8_t> pack(const HilStateQuaternion& m);
std::vector<uint8_t> pack(const HilActuatorControls& m);
std::vector<uint8_t> pack(const ManualControl& m);
std::vector<uint8_t> pack(const SetPositionTargetLocalNed& m);
std::vector<uint8_t> pack(const CommandLong& m);
std::vector<uint8_t> pack_command_ack(uint16_t command, uint8_t result, uint8_t target_system, uint8_t target_component);
std::vector<uint8_t> pack_attitude(uint32_t t_ms, float roll, float pitch, float yaw, float p, float q, float r);
std::vector<uint8_t> pack_local_position_ned(uint32_t t_ms, float x, float y, float z, float vx, float vy, float vz);
std::vector<uint8_t> pack_global_position_int(uint32_t t_ms, int32_t lat, int32_t lon, int32_t alt_mm, int32_t rel_alt_mm,
                                              int16_t vx, int16_t vy, int16_t vz, uint16_t hdg_cdeg);
std::vector<uint8_t> pack_gps_raw_int(uint64_t t_us, int32_t lat, int32_t lon, int32_t alt_mm, uint16_t vel_cms,
                                      uint16_t cog_cdeg, uint8_t fix, uint8_t sats);
std::vector<uint8_t> pack_vfr_hud(float airspeed, float groundspeed, float alt, float climb, int16_t heading, uint16_t throttle);
std::vector<uint8_t> pack_sys_status(uint16_t voltage_mv, int16_t current_ca, int8_t remaining_pct);
std::vector<uint8_t> pack_param_value(const std::string& id, float value, uint8_t type, uint16_t count, uint16_t index);
std::vector<uint8_t> pack_mission_count(uint16_t count, uint8_t target_system, uint8_t target_component);
std::vector<uint8_t> pack_system_time(uint64_t unix_us, uint32_t boot_ms);

Heartbeat unpack_heartbeat(const Message& m);
HilSensor unpack_hil_sensor(const Message& m);
HilGps unpack_hil_gps(const Message& m);
HilStateQuaternion unpack_hil_state_quaternion(const Message& m);
HilActuatorControls unpack_hil_actuator_controls(const Message& m);
ManualControl unpack_manual_control(const Message& m);
SetPositionTargetLocalNed unpack_set_position_target_local_ned(const Message& m);
CommandLong unpack_command_long(const Message& m);

}  // namespace aerosim::mavlink
