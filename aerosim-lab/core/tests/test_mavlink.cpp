// MAVLink codec (byte-exact against pymavlink) and the PX4 / GCS bridges over real sockets.
#include <map>
#include <string>
#include <thread>

#include "aerosim/config.hpp"
#include "aerosim/mavlink_bridge.hpp"
#include "harness.hpp"

#if defined(_WIN32)
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

using namespace aerosim;
using namespace aerosim::mavlink;

static std::vector<uint8_t> hex(const std::string& h) {
  std::vector<uint8_t> b;
  for (size_t i = 0; i + 1 < h.size(); i += 2) b.push_back(static_cast<uint8_t>(std::stoi(h.substr(i, 2), nullptr, 16)));
  return b;
}
static const std::map<std::string, std::string> kFixtures = {
#include "mavlink_fixtures.inc"
};
static void same(const char* name, uint32_t id, const std::vector<uint8_t>& payload, uint8_t seq) {
  const auto got = encode(id, payload, 7, 200, seq);
  const auto want = hex(kFixtures.at(name));
  if (got != want) std::printf("  %s differs from pymavlink\n", name);
  EXPECT_TRUE(got == want);
}

TEST_CASE("every message encodes byte-for-byte like pymavlink") {
  Heartbeat hb; hb.type = 2; hb.autopilot = 0; hb.base_mode = 1 | 8 | 16 | 128; hb.custom_mode = 5; hb.system_status = 4;
  same("heartbeat", HEARTBEAT, pack(hb), 1);
  HilSensor s{123456789, 0.1f, -0.2f, -9.81f, 0.01f, -0.02f, 0.03f, 0.2f, -0.02f, 0.45f, 985.5f, 0.25f, 230.5f, 14.5f, 0x1FFF, 0};
  same("hil_sensor", HIL_SENSOR, pack(s), 2);
  HilGps g; g.time_usec = 5000000; g.lat = 400012345; g.lon = -830157000; g.alt = 230500; g.eph = 90; g.epv = 130;
  g.vel = 512; g.vn = 300; g.ve = -400; g.vd = 50; g.cog = 31000; g.fix_type = 3; g.satellites_visible = 12;
  same("hil_gps", HIL_GPS, pack(g), 3);
  HilStateQuaternion q; q.time_usec = 777; q.q[0] = 0.9f; q.q[1] = 0.1f; q.q[2] = -0.2f; q.q[3] = 0.3f; q.rollspeed = 0.1f;
  q.pitchspeed = 0.2f; q.yawspeed = 0.3f; q.lat = 400012345; q.lon = -830157000; q.alt = 230500; q.vx = 100; q.vy = -200;
  q.vz = 30; q.ind_airspeed = 1500; q.true_airspeed = 1520; q.xacc = 10; q.yacc = -20; q.zacc = -1000;
  same("hil_state_quaternion", HIL_STATE_QUATERNION, pack(q), 4);
  HilActuatorControls a; a.time_usec = 42; a.controls[0] = 0.5f; a.controls[1] = 0.6f; a.controls[2] = 0.7f; a.controls[3] = 0.8f; a.mode = 129;
  same("hil_actuator_controls", HIL_ACTUATOR_CONTROLS, pack(a), 5);
  ManualControl mc; mc.target = 1; mc.x = 500; mc.y = -250; mc.z = 700; mc.r = 100;
  same("manual_control", MANUAL_CONTROL, pack(mc), 6);
  SetPositionTargetLocalNed sp; sp.time_boot_ms = 1000; sp.target_system = 1; sp.target_component = 1; sp.coordinate_frame = 1;
  sp.type_mask = 0b0000101111111000; sp.x = 10; sp.y = -5; sp.z = -3; sp.yaw = 1.5f;
  same("set_position_target_local_ned", SET_POSITION_TARGET_LOCAL_NED, pack(sp), 7);
  CommandLong cl; cl.target_system = 1; cl.target_component = 1; cl.command = 22; cl.param[6] = 10;
  same("command_long", COMMAND_LONG, pack(cl), 8);
  same("command_ack", COMMAND_ACK, pack_command_ack(400, 0, 255, 190), 9);
  same("attitude", ATTITUDE, pack_attitude(1500, 0.1f, -0.2f, 1.3f, 0.01f, 0.02f, -0.03f), 10);
  same("local_position_ned", LOCAL_POSITION_NED, pack_local_position_ned(1500, 1, -2, -3, 0.1f, 0.2f, -0.3f), 11);
  same("global_position_int", GLOBAL_POSITION_INT, pack_global_position_int(1500, 400012345, -830157000, 240000, 10000, 120, -50, 10, 9000), 12);
  same("gps_raw_int", GPS_RAW_INT, pack_gps_raw_int(1500000, 400012345, -830157000, 240000, 230, 9000, 3, 14), 13);
  same("vfr_hud", VFR_HUD, pack_vfr_hud(12.5f, 11.0f, 240.0f, 0.5f, 90, 55), 14);
  same("sys_status", SYS_STATUS, pack_sys_status(16200, 1234, 88), 15);
  same("param_value", PARAM_VALUE, pack_param_value("SIM_PHYS_RATE", 500.0f, 9, 2, 0), 16);
  same("mission_count", MISSION_COUNT, pack_mission_count(0, 255, 190), 17);
  same("system_time", SYSTEM_TIME, pack_system_time(1766257200000000ull, 1500), 18);
}

TEST_CASE("parser: split frames, noise, truncated payloads, bad CRC, v1 frames") {
  std::vector<uint8_t> stream = {0x00, 0x55, 0xFD};   // garbage incl. a false start byte
  for (const auto& [name, h] : kFixtures) {
    const auto f = hex(h);
    stream.insert(stream.end(), f.begin(), f.end());
  }
  auto corrupt = hex(kFixtures.at("attitude"));
  corrupt[12] ^= 0xFF;
  stream.insert(stream.end(), corrupt.begin(), corrupt.end());
  Parser p;
  std::vector<Message> out;
  for (size_t i = 0; i < stream.size(); i += 7) p.feed(stream.data() + i, std::min<size_t>(7, stream.size() - i), out);
  EXPECT_TRUE(out.size() == kFixtures.size());
  EXPECT_TRUE(p.bad_crc >= 1);
  bool found = false;
  for (const auto& m : out) {
    if (m.msgid == HIL_ACTUATOR_CONTROLS) {
      const auto a = unpack_hil_actuator_controls(m);
      EXPECT_TRUE(m.payload.size() == 81);   // zero-padded back to full length
      EXPECT_NEAR(a.controls[3], 0.8, 1e-7);
      EXPECT_TRUE(a.mode == 129 && a.controls[4] == 0.0f);
      found = true;
    }
  }
  EXPECT_TRUE(found);
  // MAVLink v1 HEARTBEAT built by hand
  std::vector<uint8_t> v1 = {0xFE, 9, 0, 1, 1, 0};
  auto pl = pack(Heartbeat{});
  v1.insert(v1.end(), pl.begin(), pl.end());
  uint16_t crc = crc_x25(v1.data() + 1, v1.size() - 1);
  const uint8_t extra = 50;
  crc = crc_x25(&extra, 1, crc);
  v1.push_back(static_cast<uint8_t>(crc & 0xFF));
  v1.push_back(static_cast<uint8_t>(crc >> 8));
  out.clear();
  p.feed(v1.data(), v1.size(), out);
  EXPECT_TRUE(out.size() == 1 && out[0].msgid == HEARTBEAT && unpack_heartbeat(out[0]).type == 2);
}

// A stand-in for PX4: connects to the lab over TCP like PX4's simulator_mavlink module,
// and answers every HIL_SENSOR with HIL_ACTUATOR_CONTROLS from a small flight controller
// (attitude PD on the quaternion and gyro, altitude PI on the reported state, X-quad mixer
// in PX4 motor order).
static void fake_px4(uint16_t port, int steps, double target_alt, double* final_alt) {
  net::init();
#if defined(_WIN32)
  SOCKET s = ::socket(AF_INET, SOCK_STREAM, 0);
#else
  int s = ::socket(AF_INET, SOCK_STREAM, 0);
#endif
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_port = htons(port);
  a.sin_addr.s_addr = htonl(0x7F000001);
  for (int k = 0; k < 100 && ::connect(s, reinterpret_cast<sockaddr*>(&a), sizeof a) != 0; ++k)
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  Parser p;
  HilStateQuaternion st;
  bool have_state = false;
  double alt0 = 0.0, integ = 0.0;
  int answered = 0;
  uint8_t seq = 0;
  const double X[4] = {1, -1, 1, -1}, Y[4] = {1, -1, -1, 1};   // PX4 quad-X motor order
  while (answered < steps) {
    uint8_t buf[4096];
    const auto n = ::recv(s, reinterpret_cast<char*>(buf), sizeof buf, 0);
    if (n <= 0) break;
    std::vector<Message> msgs;
    p.feed(buf, static_cast<size_t>(n), msgs);
    for (const auto& m : msgs)
      if (m.msgid == HIL_STATE_QUATERNION) {
        st = unpack_hil_state_quaternion(m);
        if (!have_state) alt0 = st.alt * 1e-3;
        have_state = true;
      }
    for (const auto& m : msgs) {
      if (m.msgid != HIL_SENSOR) continue;
      const HilSensor hs = unpack_hil_sensor(m);
      HilActuatorControls out;
      out.time_usec = hs.time_usec;
      out.mode = 128 | 1;   // MAV_MODE_FLAG_SAFETY_ARMED | custom
      if (have_state) {
        const double w = st.q[0], x = st.q[1], y = st.q[2], z = st.q[3];
        const double roll = std::atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y));
        const double pitch = std::asin(clamp(2 * (w * y - z * x), -1.0, 1.0));
        const double alt = st.alt * 1e-3 - alt0, climb = -st.vz * 0.01;
        integ = clamp(integ + (target_alt - alt) * 0.004, -5.0, 5.0);
        const double thr = clamp(0.78 + 0.05 * (target_alt - alt) + 0.02 * integ - 0.08 * climb, 0.2, 0.95);
        const double rc = -(0.3 * roll + 0.06 * hs.xgyro), pc = -(0.3 * pitch + 0.06 * hs.ygyro);
        for (int i = 0; i < 4; ++i) out.controls[i] = static_cast<float>(clamp(thr - Y[i] * rc + X[i] * pc, 0.0, 1.0));
        *final_alt = alt;
      }
      const auto f = encode(HIL_ACTUATOR_CONTROLS, pack(out), 1, 1, seq++);
      ::send(s, reinterpret_cast<const char*>(f.data()), static_cast<int>(f.size()), 0);
      ++answered;
    }
  }
#if defined(_WIN32)
  closesocket(s);
#else
  ::close(s);
#endif
}

TEST_CASE("PX4 SITL bridge: lockstep closed loop over TCP lifts the X500 to 3 m") {
  Simulation sim;
  EXPECT_TRUE(sim.load_scenario_file(data_dir() + "/scenarios/general_airfield.json"));
  Px4BridgeConfig cfg;
  cfg.port = 0;            // any free port
  cfg.vehicle = 1;         // the X500
  cfg.state_rate_hz = 250;  // the stand-in reads attitude from the ground truth
  Px4SitlBridge bridge;
  EXPECT_TRUE(bridge.start(cfg));
  double baro = 0.0;
  const int steps = 250 * 20;   // 20 s
  std::thread px4(fake_px4, bridge.port(), steps, 3.0, &baro);
  EXPECT_TRUE(bridge.wait_for_px4(3000));
  for (int k = 0; k < steps && bridge.step(sim); ++k) {
  }
  px4.join();
  const double alt = -sim.slot(1).vehicle->state.pos.z();
  std::printf("  %llu sensor samples, %llu actuator replies, %llu timeouts, altitude %.2f m (stand-in saw %.2f m), armed=%d\n",
              static_cast<unsigned long long>(bridge.sensors_sent), static_cast<unsigned long long>(bridge.controls_received),
              static_cast<unsigned long long>(bridge.lockstep_timeouts), alt, baro, bridge.armed);
  EXPECT_TRUE(bridge.controls_received >= static_cast<uint64_t>(steps) - 1);
  EXPECT_TRUE(bridge.lockstep_timeouts == 0);
  EXPECT_NEAR(sim.time(), 20.0, 0.01);       // lockstep: physics advanced exactly with PX4
  EXPECT_NEAR(alt, 3.0, 0.6);
  EXPECT_TRUE(bridge.armed && !sim.slot(1).vehicle->crashed);
}

TEST_CASE("GCS bridge: telemetry out, takeoff and position target in (UDP)") {
  Simulation sim;
  EXPECT_TRUE(sim.load_scenario_file(data_dir() + "/scenarios/general_airfield.json"));
  net::UdpEndpoint gcs;                 // plays QGroundControl
  EXPECT_TRUE(gcs.open(0, "127.0.0.1", 9));
  GcsConfig cfg;
  cfg.remote_port = gcs.local_port();
  cfg.local_port = 0;
  GcsBridge bridge;
  EXPECT_TRUE(bridge.start(cfg));
  EXPECT_TRUE(gcs.set_remote("127.0.0.1", bridge.local_port()));   // QGC answers from the port it listens on
  auto& to_sim = gcs;
  Parser p;
  std::map<uint32_t, int> seen;
  std::map<uint8_t, int> heartbeat_types;
  auto pump = [&](int steps) {
    for (int k = 0; k < steps; ++k) {
      sim.step(10);
      bridge.update(sim);
      std::vector<uint8_t> b;
      gcs.receive(b, 0);
      std::vector<Message> msgs;
      p.feed(b.data(), b.size(), msgs);
      for (const auto& m : msgs) {
        ++seen[m.msgid];
        if (m.msgid == HEARTBEAT) heartbeat_types[unpack_heartbeat(m).type] = m.sysid;
      }
    }
  };
  pump(150);   // 3 s
  EXPECT_TRUE(seen[HEARTBEAT] >= 4 && seen[GLOBAL_POSITION_INT] >= 50 && seen[ATTITUDE] >= 50 && seen[GPS_RAW_INT] >= 10);
  EXPECT_TRUE(heartbeat_types[1] == 1 && heartbeat_types[2] == 2);    // fixed wing = system 1, quad = system 2
  // QGroundControl-style takeoff to 15 m for system 2, then a position target
  CommandLong to;
  to.target_system = 2;
  to.command = 22;
  to.param[6] = 15.0f;
  to_sim.send(encode(COMMAND_LONG, pack(to), 255, 190, 0));
  pump(1000);  // 20 s
  EXPECT_NEAR(-sim.slot(1).vehicle->state.pos.z(), 15.0, 0.5);
  std::printf("  acks %d\n", seen[COMMAND_ACK]);
  EXPECT_TRUE(seen[COMMAND_ACK] == 1);
  SetPositionTargetLocalNed sp;
  sp.target_system = 2;
  sp.type_mask = 0b0000101111111000;    // position + yaw
  sp.x = 60;
  sp.y = -40;
  sp.z = -20;
  to_sim.send(encode(SET_POSITION_TARGET_LOCAL_NED, pack(sp), 255, 190, 1));
  pump(1500);  // 30 s
  const Vec3 pos = sim.slot(1).vehicle->state.pos;
  std::printf("  GCS link: %llu sent, %llu received; quad at (%.1f, %.1f, %.1f)\n",
              static_cast<unsigned long long>(bridge.messages_sent), static_cast<unsigned long long>(bridge.messages_received),
              pos.x(), pos.y(), pos.z());
  EXPECT_NEAR((pos - Vec3(60, -40, -20)).norm(), 0.0, 0.5);
  CommandLong pr;
  pr.target_system = 2;
  pr.command = 21;   // land
  to_sim.send(encode(COMMAND_LONG, pack(pr), 255, 190, 2));
  pump(1500);
  EXPECT_TRUE(sim.slot(1).vehicle->on_ground && !sim.slot(1).vehicle->crashed);
}

TEST_MAIN()
