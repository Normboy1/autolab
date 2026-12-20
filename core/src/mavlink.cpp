#include "aerosim/mavlink.hpp"

namespace aerosim::mavlink {

namespace {
struct Info { uint32_t id; uint8_t crc_extra; uint8_t len; };
// (msgid, CRC_EXTRA, full payload length incl. extensions) from common.xml
constexpr Info kInfo[] = {
    {HEARTBEAT, 50, 9}, {SYS_STATUS, 124, 43}, {SYSTEM_TIME, 137, 12}, {PARAM_REQUEST_READ, 214, 20},
    {PARAM_REQUEST_LIST, 159, 2}, {PARAM_VALUE, 220, 25}, {GPS_RAW_INT, 24, 52}, {ATTITUDE, 39, 28},
    {LOCAL_POSITION_NED, 185, 28}, {GLOBAL_POSITION_INT, 104, 28}, {MISSION_REQUEST_LIST, 132, 3},
    {MISSION_COUNT, 221, 5}, {MANUAL_CONTROL, 243, 30}, {VFR_HUD, 20, 20}, {COMMAND_LONG, 152, 33},
    {COMMAND_ACK, 143, 10}, {SET_POSITION_TARGET_LOCAL_NED, 143, 53}, {HIL_ACTUATOR_CONTROLS, 47, 81},
    {HIL_SENSOR, 108, 65}, {HIL_GPS, 124, 39}, {HIL_STATE_QUATERNION, 4, 64},
};
}  // namespace

bool message_info(uint32_t msgid, uint8_t& crc_extra, uint8_t& length) {
  for (const auto& i : kInfo)
    if (i.id == msgid) {
      crc_extra = i.crc_extra;
      length = i.len;
      return true;
    }
  return false;
}

uint16_t crc_x25(const uint8_t* data, size_t n, uint16_t crc) {
  for (size_t i = 0; i < n; ++i) {
    uint8_t t = static_cast<uint8_t>(data[i] ^ (crc & 0xFF));
    t = static_cast<uint8_t>(t ^ (t << 4));
    crc = static_cast<uint16_t>((crc >> 8) ^ (t << 8) ^ (t << 3) ^ (t >> 4));
  }
  return crc;
}

std::vector<uint8_t> encode(uint32_t msgid, const std::vector<uint8_t>& payload, uint8_t sysid, uint8_t compid,
                            uint8_t seq) {
  uint8_t extra = 0, full = 0;
  message_info(msgid, extra, full);
  size_t len = payload.size();
  while (len > 1 && payload[len - 1] == 0) --len;     // v2 payload truncation
  std::vector<uint8_t> f;
  f.reserve(len + 12);
  f.push_back(0xFD);
  f.push_back(static_cast<uint8_t>(len));
  f.push_back(0);   // incompat flags
  f.push_back(0);   // compat flags
  f.push_back(seq);
  f.push_back(sysid);
  f.push_back(compid);
  f.push_back(static_cast<uint8_t>(msgid & 0xFF));
  f.push_back(static_cast<uint8_t>((msgid >> 8) & 0xFF));
  f.push_back(static_cast<uint8_t>((msgid >> 16) & 0xFF));
  f.insert(f.end(), payload.begin(), payload.begin() + static_cast<long>(len));
  uint16_t crc = crc_x25(f.data() + 1, f.size() - 1);
  crc = crc_x25(&extra, 1, crc);
  f.push_back(static_cast<uint8_t>(crc & 0xFF));
  f.push_back(static_cast<uint8_t>(crc >> 8));
  return f;
}

void Parser::feed(const uint8_t* data, size_t n, std::vector<Message>& out) {
  buf_.insert(buf_.end(), data, data + n);
  size_t i = 0;
  while (i < buf_.size()) {
    const uint8_t stx = buf_[i];
    if (stx != 0xFD && stx != 0xFE) { ++i; continue; }
    const bool v2 = stx == 0xFD;
    const size_t hdr = v2 ? 10 : 6;
    if (buf_.size() - i < hdr) break;
    const size_t len = buf_[i + 1];
    const bool signed_frame = v2 && (buf_[i + 2] & 0x01);
    const size_t total = hdr + len + 2 + (signed_frame ? 13 : 0);
    if (buf_.size() - i < total) break;
    Message m;
    if (v2) {
      m.seq = buf_[i + 4];
      m.sysid = buf_[i + 5];
      m.compid = buf_[i + 6];
      m.msgid = buf_[i + 7] | (buf_[i + 8] << 8) | (static_cast<uint32_t>(buf_[i + 9]) << 16);
    } else {
      m.seq = buf_[i + 2];
      m.sysid = buf_[i + 3];
      m.compid = buf_[i + 4];
      m.msgid = buf_[i + 5];
    }
    uint8_t extra = 0, full = 0;
    if (!message_info(m.msgid, extra, full)) {
      ++unknown;
      ++i;                     // unknown id: cannot check the CRC, so resync byte by byte
      continue;
    }
    uint16_t crc = crc_x25(buf_.data() + i + 1, hdr - 1 + len);
    crc = crc_x25(&extra, 1, crc);
    const uint16_t got = static_cast<uint16_t>(buf_[i + hdr + len] | (buf_[i + hdr + len + 1] << 8));
    if (crc != got) {
      ++bad_crc;
      ++i;                     // resynchronise on the next start byte
      continue;
    }
    m.payload.assign(buf_.begin() + static_cast<long>(i + hdr), buf_.begin() + static_cast<long>(i + hdr + len));
    if (m.payload.size() < full) m.payload.resize(full, 0);   // re-expand truncated zeros
    out.push_back(std::move(m));
    i += total;
  }
  buf_.erase(buf_.begin(), buf_.begin() + static_cast<long>(i));
  if (buf_.size() > 65536) buf_.clear();
}

// --------------------------------------------------------------------------- pack
std::vector<uint8_t> pack(const Heartbeat& m) {
  Writer w;
  w.put(m.custom_mode).put(m.type).put(m.autopilot).put(m.base_mode).put(m.system_status).put(m.version);
  return w.b;
}
std::vector<uint8_t> pack(const HilSensor& m) {
  Writer w;
  w.put(m.time_usec).put(m.xacc).put(m.yacc).put(m.zacc).put(m.xgyro).put(m.ygyro).put(m.zgyro).put(m.xmag)
      .put(m.ymag).put(m.zmag).put(m.abs_pressure).put(m.diff_pressure).put(m.pressure_alt).put(m.temperature)
      .put(m.fields_updated).put(m.id);
  return w.b;
}
std::vector<uint8_t> pack(const HilGps& m) {
  Writer w;
  w.put(m.time_usec).put(m.lat).put(m.lon).put(m.alt).put(m.eph).put(m.epv).put(m.vel).put(m.vn).put(m.ve)
      .put(m.vd).put(m.cog).put(m.fix_type).put(m.satellites_visible).put(m.id).put(m.yaw);
  return w.b;
}
std::vector<uint8_t> pack(const HilStateQuaternion& m) {
  Writer w;
  w.put(m.time_usec);
  for (float q : m.q) w.put(q);
  w.put(m.rollspeed).put(m.pitchspeed).put(m.yawspeed).put(m.lat).put(m.lon).put(m.alt).put(m.vx).put(m.vy)
      .put(m.vz).put(m.ind_airspeed).put(m.true_airspeed).put(m.xacc).put(m.yacc).put(m.zacc);
  return w.b;
}
std::vector<uint8_t> pack(const HilActuatorControls& m) {
  Writer w;
  w.put(m.time_usec).put(m.flags);
  for (float c : m.controls) w.put(c);
  w.put(m.mode);
  return w.b;
}
std::vector<uint8_t> pack(const ManualControl& m) {
  Writer w;
  w.put(m.x).put(m.y).put(m.z).put(m.r).put(m.buttons).put(m.target);
  return w.b;
}
std::vector<uint8_t> pack(const SetPositionTargetLocalNed& m) {
  Writer w;
  w.put(m.time_boot_ms).put(m.x).put(m.y).put(m.z).put(m.vx).put(m.vy).put(m.vz).put(m.afx).put(m.afy).put(m.afz)
      .put(m.yaw).put(m.yaw_rate).put(m.type_mask).put(m.target_system).put(m.target_component)
      .put(m.coordinate_frame);
  return w.b;
}
std::vector<uint8_t> pack(const CommandLong& m) {
  Writer w;
  for (float p : m.param) w.put(p);
  w.put(m.command).put(m.target_system).put(m.target_component).put(m.confirmation);
  return w.b;
}
std::vector<uint8_t> pack_command_ack(uint16_t command, uint8_t result, uint8_t ts, uint8_t tc) {
  Writer w;
  w.put(command).put(result).put(uint8_t{0}).put(int32_t{0}).put(ts).put(tc);
  return w.b;
}
std::vector<uint8_t> pack_attitude(uint32_t t, float r, float p, float y, float rs, float ps, float ys) {
  Writer w;
  w.put(t).put(r).put(p).put(y).put(rs).put(ps).put(ys);
  return w.b;
}
std::vector<uint8_t> pack_local_position_ned(uint32_t t, float x, float y, float z, float vx, float vy, float vz) {
  Writer w;
  w.put(t).put(x).put(y).put(z).put(vx).put(vy).put(vz);
  return w.b;
}
std::vector<uint8_t> pack_global_position_int(uint32_t t, int32_t lat, int32_t lon, int32_t alt, int32_t rel,
                                              int16_t vx, int16_t vy, int16_t vz, uint16_t hdg) {
  Writer w;
  w.put(t).put(lat).put(lon).put(alt).put(rel).put(vx).put(vy).put(vz).put(hdg);
  return w.b;
}
std::vector<uint8_t> pack_gps_raw_int(uint64_t t, int32_t lat, int32_t lon, int32_t alt, uint16_t vel, uint16_t cog,
                                      uint8_t fix, uint8_t sats) {
  Writer w;
  w.put(t).put(lat).put(lon).put(alt).put(uint16_t{80}).put(uint16_t{120}).put(vel).put(cog).put(fix).put(sats);
  return w.b;
}
std::vector<uint8_t> pack_vfr_hud(float as, float gs, float alt, float climb, int16_t hdg, uint16_t thr) {
  Writer w;
  w.put(as).put(gs).put(alt).put(climb).put(hdg).put(thr);
  return w.b;
}
std::vector<uint8_t> pack_sys_status(uint16_t mv, int16_t ca, int8_t pct) {
  // sensors present / enabled / health: 3-axis gyro, accel, mag, abs pressure, GPS (bits 0, 1, 2, 3, 5)
  const uint32_t s = 0x1 | 0x2 | 0x4 | 0x8 | 0x20;
  Writer w;
  w.put(s).put(s).put(s).put(uint16_t{100}).put(mv).put(ca).put(uint16_t{0}).put(uint16_t{0}).put(uint16_t{0})
      .put(uint16_t{0}).put(uint16_t{0}).put(uint16_t{0}).put(pct);
  return w.b;
}
std::vector<uint8_t> pack_param_value(const std::string& id, float value, uint8_t type, uint16_t count, uint16_t index) {
  Writer w;
  w.put(value).put(count).put(index).chars(id, 16).put(type);
  return w.b;
}
std::vector<uint8_t> pack_mission_count(uint16_t count, uint8_t ts, uint8_t tc) {
  Writer w;
  w.put(count).put(ts).put(tc).put(uint8_t{0});
  return w.b;
}
std::vector<uint8_t> pack_system_time(uint64_t unix_us, uint32_t boot_ms) {
  Writer w;
  w.put(unix_us).put(boot_ms);
  return w.b;
}

// --------------------------------------------------------------------------- unpack
Heartbeat unpack_heartbeat(const Message& m) {
  Reader r{m.payload};
  Heartbeat h;
  h.custom_mode = r.get<uint32_t>();
  h.type = r.get<uint8_t>();
  h.autopilot = r.get<uint8_t>();
  h.base_mode = r.get<uint8_t>();
  h.system_status = r.get<uint8_t>();
  h.version = r.get<uint8_t>();
  return h;
}
HilSensor unpack_hil_sensor(const Message& m) {
  Reader r{m.payload};
  HilSensor s;
  s.time_usec = r.get<uint64_t>();
  for (float* f : {&s.xacc, &s.yacc, &s.zacc, &s.xgyro, &s.ygyro, &s.zgyro, &s.xmag, &s.ymag, &s.zmag, &s.abs_pressure,
                   &s.diff_pressure, &s.pressure_alt, &s.temperature})
    *f = r.get<float>();
  s.fields_updated = r.get<uint32_t>();
  s.id = r.get<uint8_t>();
  return s;
}
HilStateQuaternion unpack_hil_state_quaternion(const Message& m) {
  Reader r{m.payload};
  HilStateQuaternion s;
  s.time_usec = r.get<uint64_t>();
  for (float& q : s.q) q = r.get<float>();
  s.rollspeed = r.get<float>();
  s.pitchspeed = r.get<float>();
  s.yawspeed = r.get<float>();
  s.lat = r.get<int32_t>();
  s.lon = r.get<int32_t>();
  s.alt = r.get<int32_t>();
  s.vx = r.get<int16_t>();
  s.vy = r.get<int16_t>();
  s.vz = r.get<int16_t>();
  s.ind_airspeed = r.get<uint16_t>();
  s.true_airspeed = r.get<uint16_t>();
  s.xacc = r.get<int16_t>();
  s.yacc = r.get<int16_t>();
  s.zacc = r.get<int16_t>();
  return s;
}
HilGps unpack_hil_gps(const Message& m) {
  Reader r{m.payload};
  HilGps g;
  g.time_usec = r.get<uint64_t>();
  g.lat = r.get<int32_t>();
  g.lon = r.get<int32_t>();
  g.alt = r.get<int32_t>();
  g.eph = r.get<uint16_t>();
  g.epv = r.get<uint16_t>();
  g.vel = r.get<uint16_t>();
  g.vn = r.get<int16_t>();
  g.ve = r.get<int16_t>();
  g.vd = r.get<int16_t>();
  g.cog = r.get<uint16_t>();
  g.fix_type = r.get<uint8_t>();
  g.satellites_visible = r.get<uint8_t>();
  g.id = r.get<uint8_t>();
  g.yaw = r.get<uint16_t>();
  return g;
}
HilActuatorControls unpack_hil_actuator_controls(const Message& m) {
  Reader r{m.payload};
  HilActuatorControls a;
  a.time_usec = r.get<uint64_t>();
  a.flags = r.get<uint64_t>();
  for (float& c : a.controls) c = r.get<float>();
  a.mode = r.get<uint8_t>();
  return a;
}
ManualControl unpack_manual_control(const Message& m) {
  Reader r{m.payload};
  ManualControl c;
  c.x = r.get<int16_t>();
  c.y = r.get<int16_t>();
  c.z = r.get<int16_t>();
  c.r = r.get<int16_t>();
  c.buttons = r.get<uint16_t>();
  c.target = r.get<uint8_t>();
  return c;
}
SetPositionTargetLocalNed unpack_set_position_target_local_ned(const Message& m) {
  Reader r{m.payload};
  SetPositionTargetLocalNed s;
  s.time_boot_ms = r.get<uint32_t>();
  for (float* f : {&s.x, &s.y, &s.z, &s.vx, &s.vy, &s.vz, &s.afx, &s.afy, &s.afz, &s.yaw, &s.yaw_rate}) *f = r.get<float>();
  s.type_mask = r.get<uint16_t>();
  s.target_system = r.get<uint8_t>();
  s.target_component = r.get<uint8_t>();
  s.coordinate_frame = r.get<uint8_t>();
  return s;
}
CommandLong unpack_command_long(const Message& m) {
  Reader r{m.payload};
  CommandLong c;
  for (float& p : c.param) p = r.get<float>();
  c.command = r.get<uint16_t>();
  c.target_system = r.get<uint8_t>();
  c.target_component = r.get<uint8_t>();
  c.confirmation = r.get<uint8_t>();
  return c;
}

}  // namespace aerosim::mavlink
