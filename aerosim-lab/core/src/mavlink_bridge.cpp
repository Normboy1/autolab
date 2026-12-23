#include "aerosim/mavlink_bridge.hpp"

#include <chrono>

namespace aerosim {

using namespace mavlink;

namespace {
constexpr uint8_t kArmedFlag = 128;   // MAV_MODE_FLAG_SAFETY_ARMED
int32_t deg_e7(double deg) { return static_cast<int32_t>(std::llround(deg * 1e7)); }
int16_t cm16(double v) { return static_cast<int16_t>(clamp(v * 100.0, -32767.0, 32767.0)); }
}  // namespace

// ============================================================================ PX4 SITL
bool Px4SitlBridge::start(const Px4BridgeConfig& cfg) {
  cfg_ = cfg;
  return tcp_.listen(cfg.port);
}

bool Px4SitlBridge::wait_for_px4(int timeout_ms) {
  if (timeout_ms >= 0) return tcp_.accept(timeout_ms);
  while (!tcp_.accept(500)) {
  }
  return true;
}

void Px4SitlBridge::send(uint32_t msgid, const std::vector<uint8_t>& payload) {
  tcp_.send(encode(msgid, payload, 1, 200, seq_++));    // sysid 1 / compid 200: simulator
}

bool Px4SitlBridge::step(Simulation& sim) {
  if (!tcp_.connected()) return false;
  VehicleSlot& slot = sim.slot(cfg_.vehicle);
  Vehicle& v = *slot.vehicle;
  const double t = sim.time();
  const uint64_t t_us = static_cast<uint64_t>(std::llround(t * 1e6));
  const SensorSuite& se = slot.sensors;

  if (t >= next_hb_) {
    next_hb_ = t + 1.0;
    Heartbeat hb;
    hb.type = 0;   // MAV_TYPE_GENERIC: the simulator
    hb.autopilot = 8;   // MAV_AUTOPILOT_INVALID
    send(HEARTBEAT, pack(hb));
  }
  // ---- IMU, magnetometer, barometer, airspeed
  HilSensor s;
  s.time_usec = t_us;
  s.xacc = static_cast<float>(se.imu.accel.x());
  s.yacc = static_cast<float>(se.imu.accel.y());
  s.zacc = static_cast<float>(se.imu.accel.z());
  s.xgyro = static_cast<float>(se.imu.gyro.x());
  s.ygyro = static_cast<float>(se.imu.gyro.y());
  s.zgyro = static_cast<float>(se.imu.gyro.z());
  s.xmag = static_cast<float>(se.mag.field.x());
  s.ymag = static_cast<float>(se.mag.field.y());
  s.zmag = static_cast<float>(se.mag.field.z());
  const double alt_amsl = sim.geo.alt_m + se.baro.altitude;
  s.abs_pressure = static_cast<float>(se.baro.pressure / 100.0);
  s.pressure_alt = static_cast<float>(alt_amsl);
  s.temperature = static_cast<float>(Atmosphere::temperature(alt_amsl, sim.weather.temperature_offset) - 273.15);
  const AirData air = air_data(v.state, sim.wind.velocity());
  const double rho = Atmosphere::density(alt_amsl, sim.weather.temperature_offset);
  const double u_fwd = std::max(0.0, air.v_body.x());
  s.diff_pressure = static_cast<float>(0.5 * rho * u_fwd * u_fwd / 100.0);
  s.fields_updated = 0x1FFF;     // accel, gyro, mag, abs/diff pressure, altitude, temperature
  send(HIL_SENSOR, pack(s));
  ++sensors_sent;
  // ---- GNSS
  if (t >= next_gps_ && se.params.gps_enabled) {
    next_gps_ = t + 1.0 / cfg_.gps_rate_hz;
    HilGps g;
    g.time_usec = t_us;
    g.lat = deg_e7(se.gps.lat);
    g.lon = deg_e7(se.gps.lon);
    g.alt = static_cast<int32_t>(std::llround(se.gps.alt * 1000.0));
    g.eph = static_cast<uint16_t>(se.params.gps.horiz_noise * 100.0 + 30.0);
    g.epv = static_cast<uint16_t>(se.params.gps.vert_noise * 100.0 + 30.0);
    g.vn = cm16(se.gps.vel.x());
    g.ve = cm16(se.gps.vel.y());
    g.vd = cm16(se.gps.vel.z());
    const double gs = std::hypot(se.gps.vel.x(), se.gps.vel.y());
    g.vel = static_cast<uint16_t>(clamp(gs * 100.0, 0.0, 65534.0));
    double cog = rad2deg(std::atan2(se.gps.vel.y(), se.gps.vel.x()));
    if (cog < 0) cog += 360.0;
    g.cog = gs > 0.2 ? static_cast<uint16_t>(cog * 100.0) : 65535;
    g.fix_type = se.gps.fix ? 3 : 0;
    send(HIL_GPS, pack(g));
  }
  // ---- ground truth
  if (t >= next_state_) {
    next_state_ = t + 1.0 / cfg_.state_rate_hz;
    HilStateQuaternion q;
    q.time_usec = t_us;
    q.q[0] = static_cast<float>(v.state.q.w());
    q.q[1] = static_cast<float>(v.state.q.x());
    q.q[2] = static_cast<float>(v.state.q.y());
    q.q[3] = static_cast<float>(v.state.q.z());
    q.rollspeed = static_cast<float>(v.state.omega.x());
    q.pitchspeed = static_cast<float>(v.state.omega.y());
    q.yawspeed = static_cast<float>(v.state.omega.z());
    double lat, lon, alt;
    sim.geo.ned_to_geodetic(v.state.pos, lat, lon, alt);
    q.lat = deg_e7(lat);
    q.lon = deg_e7(lon);
    q.alt = static_cast<int32_t>(std::llround(alt * 1000.0));
    q.vx = cm16(v.state.vel.x());
    q.vy = cm16(v.state.vel.y());
    q.vz = cm16(v.state.vel.z());
    q.ind_airspeed = q.true_airspeed = static_cast<uint16_t>(clamp(air.airspeed * 100.0, 0.0, 65534.0));
    const Vec3 a = v.accel_world / kGravity * 1000.0;
    q.xacc = static_cast<int16_t>(clamp(a.x(), -32767.0, 32767.0));
    q.yacc = static_cast<int16_t>(clamp(a.y(), -32767.0, 32767.0));
    q.zacc = static_cast<int16_t>(clamp(a.z(), -32767.0, 32767.0));
    send(HIL_STATE_QUATERNION, pack(q));
  }
  // ---- actuator outputs from PX4 (lockstep: wait for the reply to this sensor sample)
  bool got = false;
  const auto t0 = std::chrono::steady_clock::now();
  while (true) {
    std::vector<uint8_t> bytes;
    const int n = tcp_.receive(bytes, got ? 0 : 5);
    if (n < 0) {
      if (got) break;     // PX4 closed right after its last reply: use the reply, report the close next step
      return false;
    }
    if (n > 0) {
      std::vector<Message> msgs;
      parser_.feed(bytes.data(), bytes.size(), msgs);
      for (const auto& m : msgs) {
        if (m.msgid != HIL_ACTUATOR_CONTROLS) continue;
        const HilActuatorControls c = unpack_hil_actuator_controls(m);
        std::copy(std::begin(c.controls), std::end(c.controls), std::begin(last_controls));
        armed = (c.mode & kArmedFlag) != 0;
        ++controls_received;
        got = true;
      }
    }
    if (got && n == 0) break;
    if (!cfg_.lockstep && n == 0) break;
    const double waited = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (!got && waited > cfg_.timeout_ms) {
      ++lockstep_timeouts;
      break;
    }
  }
  // ---- apply to the vehicle
  std::vector<double> u(v.num_actuators(), 0.0);
  std::vector<int> map = cfg_.channel_map;
  if (map.empty()) {
    if (v.type() == VehicleType::Multirotor)
      for (size_t i = 0; i < u.size(); ++i) map.push_back(static_cast<int>(i));
    else
      map = {3, 0, 1, 2};
  }
  for (size_t i = 0; i < u.size() && i < map.size(); ++i) {
    const double c = last_controls[map[i] & 15];
    if (v.type() == VehicleType::Multirotor || i == 0) u[i] = armed ? clamp(c, 0.0, 1.0) : 0.0;
    else u[i] = clamp(c, -1.0, 1.0);
  }
  slot.external_actuators = true;
  slot.actuator_cmd = u;
  const int n = std::max(1, static_cast<int>(std::lround(1.0 / (cfg_.sensor_rate_hz * sim.clock.dt()))));
  sim.step(n);
  return true;
}

// ============================================================================ GCS
bool GcsBridge::start(const GcsConfig& cfg) {
  cfg_ = cfg;
  return udp_.open(cfg.local_port, cfg.remote_host, cfg.remote_port);
}

void GcsBridge::send(uint8_t sysid, uint32_t msgid, const std::vector<uint8_t>& payload) {
  if (udp_.send(encode(msgid, payload, sysid, 1, seq_++))) ++messages_sent;
}

void GcsBridge::update(Simulation& sim) {
  const double t = sim.time();
  if (armed.size() != sim.num_vehicles()) armed.assign(sim.num_vehicles(), true);
  const uint32_t t_ms = static_cast<uint32_t>(t * 1000.0);
  const bool slow = t >= next_slow_ || t < next_slow_ - 2.0;
  const bool fast = t >= next_fast_ || t < next_fast_ - 1.0;
  const bool gps = t >= next_gps_ || t < next_gps_ - 1.0;
  if (slow) next_slow_ = t + 1.0;
  if (fast) next_fast_ = t + 1.0 / cfg_.telemetry_rate_hz;
  if (gps) next_gps_ = t + 0.2;
  for (size_t i = 0; i < sim.num_vehicles() && (slow || fast || gps); ++i) {
    const uint8_t sys = static_cast<uint8_t>(i + 1);
    const VehicleSlot& s = sim.slot(i);
    const Vehicle& v = *s.vehicle;
    const TelemetryFrame f = sim.telemetry(i);
    double lat, lon, alt;
    sim.geo.ned_to_geodetic(v.state.pos, lat, lon, alt);
    if (slow) {
      Heartbeat hb;
      hb.type = v.type() == VehicleType::Multirotor ? 2 : 1;    // MAV_TYPE_QUADROTOR / FIXED_WING
      hb.autopilot = 0;                                          // MAV_AUTOPILOT_GENERIC
      hb.base_mode = static_cast<uint8_t>(1 | 8 | 16 | (armed[i] ? kArmedFlag : 0));
      hb.custom_mode = static_cast<uint32_t>(s.mode);
      hb.system_status = v.crashed ? 5 : (armed[i] ? 4 : 3);     // CRITICAL / ACTIVE / STANDBY
      send(sys, HEARTBEAT, pack(hb));
      send(sys, SYS_STATUS, pack_sys_status(static_cast<uint16_t>(f.battery_v * 1000.0),
                                            static_cast<int16_t>(clamp(f.battery_a * 100.0, -32767.0, 32767.0)),
                                            static_cast<int8_t>(f.battery_soc * 100.0)));
      const uint64_t unix_us = static_cast<uint64_t>(
          std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::system_clock::now().time_since_epoch()).count());
      send(sys, SYSTEM_TIME, pack_system_time(unix_us, t_ms));
    }
    if (fast) {
      send(sys, ATTITUDE, pack_attitude(t_ms, static_cast<float>(f.euler.x()), static_cast<float>(f.euler.y()),
                                        static_cast<float>(f.euler.z()), static_cast<float>(f.omega.x()),
                                        static_cast<float>(f.omega.y()), static_cast<float>(f.omega.z())));
      send(sys, LOCAL_POSITION_NED,
           pack_local_position_ned(t_ms, static_cast<float>(f.pos.x()), static_cast<float>(f.pos.y()),
                                   static_cast<float>(f.pos.z()), static_cast<float>(f.vel.x()),
                                   static_cast<float>(f.vel.y()), static_cast<float>(f.vel.z())));
      const uint16_t hdg = static_cast<uint16_t>(f.heading_deg() * 100.0) % 36000;
      send(sys, GLOBAL_POSITION_INT,
           pack_global_position_int(t_ms, deg_e7(lat), deg_e7(lon), static_cast<int32_t>(alt * 1000.0),
                                    static_cast<int32_t>(f.altitude() * 1000.0), cm16(f.vel.x()), cm16(f.vel.y()),
                                    cm16(f.vel.z()), hdg));
      double thr = 0.0;
      for (double a : f.actuators) thr += a;
      if (!f.actuators.empty()) thr = v.type() == VehicleType::FixedWing ? f.actuators[0] : thr / f.actuators.size();
      send(sys, VFR_HUD, pack_vfr_hud(static_cast<float>(f.airspeed), static_cast<float>(std::hypot(f.vel.x(), f.vel.y())),
                                      static_cast<float>(alt), static_cast<float>(-f.vel.z()),
                                      static_cast<int16_t>(f.heading_deg()), static_cast<uint16_t>(thr * 100.0)));
    }
    if (gps) {
      const double gs = std::hypot(f.vel.x(), f.vel.y());
      double cog = rad2deg(std::atan2(f.vel.y(), f.vel.x()));
      if (cog < 0) cog += 360.0;
      send(sys, GPS_RAW_INT, pack_gps_raw_int(static_cast<uint64_t>(t * 1e6), deg_e7(lat), deg_e7(lon),
                                              static_cast<int32_t>(alt * 1000.0), static_cast<uint16_t>(gs * 100.0),
                                              static_cast<uint16_t>(cog * 100.0), 3, 14));
    }
  }
  std::vector<uint8_t> bytes;
  if (udp_.receive(bytes, 0) > 0) {
    std::vector<Message> msgs;
    parser_.feed(bytes.data(), bytes.size(), msgs);
    for (const auto& m : msgs) handle(sim, m);
  }
}

void GcsBridge::handle(Simulation& sim, const Message& m) {
  ++messages_received;
  auto vehicle_of = [&](uint8_t target) -> long {
    if (target == 0) return 0;
    const long i = static_cast<long>(target) - 1;
    return i < static_cast<long>(sim.num_vehicles()) ? i : -1;
  };
  switch (m.msgid) {
    case MANUAL_CONTROL: {
      const ManualControl c = unpack_manual_control(m);
      const long i = vehicle_of(c.target);
      if (i < 0) return;
      VehicleSlot& s = sim.slot(static_cast<size_t>(i));
      // MAVLink: x = pitch (forward +), y = roll (right +), z = throttle 0..1000, r = yaw (right +)
      s.input.pitch = -c.x / 1000.0;
      s.input.roll = c.y / 1000.0;
      s.input.throttle = clamp(c.z / 1000.0, 0.0, 1.0);
      s.input.yaw = c.r / 1000.0;
      if (s.mode == FlightMode::Velocity || s.mode == FlightMode::Position) s.mode = FlightMode::AltHold;
      if (s.mode == FlightMode::Autopilot) s.mode = FlightMode::Stabilized;
      s.external_actuators = false;
      last_command = "manual_control";
      break;
    }
    case SET_POSITION_TARGET_LOCAL_NED: {
      const SetPositionTargetLocalNed p = unpack_set_position_target_local_ned(m);
      const long i = vehicle_of(p.target_system);
      if (i < 0) return;
      VehicleSlot& s = sim.slot(static_cast<size_t>(i));
      const bool use_pos = (p.type_mask & 0x7) != 0x7;
      const bool use_vel = (p.type_mask & 0x38) != 0x38;
      const bool use_yaw = (p.type_mask & 0x400) == 0;
      s.external_actuators = false;
      if (s.vehicle->type() == VehicleType::Multirotor) {
        s.setpoint.velocity = use_vel ? Vec3(p.vx, p.vy, p.vz) : Vec3::Zero();
        if (use_pos) s.setpoint.position = Vec3(p.x, p.y, p.z);
        if (use_yaw) s.setpoint.yaw = p.yaw;
        s.mode = use_pos ? FlightMode::Position : FlightMode::Velocity;
      } else {
        const Vec3 pos = s.vehicle->state.pos;
        s.setpoint.heading = std::atan2(p.y - pos.y(), p.x - pos.x());
        s.setpoint.altitude = -p.z;
        s.mode = FlightMode::Autopilot;
      }
      last_command = use_pos ? "position_target" : "velocity_target";
      break;
    }
    case COMMAND_LONG: {
      const CommandLong c = unpack_command_long(m);
      const long i = vehicle_of(c.target_system);
      uint8_t result = 3;    // MAV_RESULT_UNSUPPORTED
      if (i >= 0) {
        VehicleSlot& s = sim.slot(static_cast<size_t>(i));
        const Vec3 pos = s.vehicle->state.pos;
        const bool mr = s.vehicle->type() == VehicleType::Multirotor;
        switch (c.command) {
          case 400:   // MAV_CMD_COMPONENT_ARM_DISARM
            armed[static_cast<size_t>(i)] = c.param[0] > 0.5f;
            s.external_actuators = !armed[static_cast<size_t>(i)];
            s.actuator_cmd.assign(s.vehicle->num_actuators(), 0.0);
            result = 0;
            break;
          case 22:    // MAV_CMD_NAV_TAKEOFF (param7 = altitude)
            if (mr) {
              armed[static_cast<size_t>(i)] = true;
              s.external_actuators = false;
              s.mode = FlightMode::Position;
              s.setpoint.velocity.setZero();
              s.setpoint.position = Vec3(pos.x(), pos.y(), -std::max(1.0, static_cast<double>(c.param[6])));
              result = 0;
            }
            break;
          case 21:    // MAV_CMD_NAV_LAND
            if (mr) {
              s.mode = FlightMode::Position;
              s.setpoint.velocity.setZero();
              s.setpoint.position = Vec3(pos.x(), pos.y(), 0.3);
              result = 0;
            }
            break;
          case 20:    // MAV_CMD_NAV_RETURN_TO_LAUNCH
            s.external_actuators = false;
            if (mr) {
              s.mode = FlightMode::Position;
              s.setpoint.velocity.setZero();
              s.setpoint.position = Vec3(s.spec.position.x(), s.spec.position.y(), std::min(pos.z(), -5.0));
            } else {
              s.mode = FlightMode::Autopilot;
              s.setpoint.heading = std::atan2(s.spec.position.y() - pos.y(), s.spec.position.x() - pos.x());
            }
            result = 0;
            break;
          case 178:   // MAV_CMD_DO_CHANGE_SPEED (param2 = speed)
            if (c.param[1] > 0) {
              if (mr) s.mr_ctrl.gains.max_speed = c.param[1];
              else s.setpoint.airspeed = c.param[1];
              result = 0;
            }
            break;
          case 511:   // MAV_CMD_SET_MESSAGE_INTERVAL: rates are fixed, accept quietly
            result = 0;
            break;
          default:
            break;
        }
        last_command = "command_" + std::to_string(c.command);
      }
      send(static_cast<uint8_t>(i < 0 ? 1 : i + 1), COMMAND_ACK, pack_command_ack(c.command, result, m.sysid, m.compid));
      break;
    }
    case PARAM_REQUEST_LIST:
    case PARAM_REQUEST_READ: {
      // a tiny read-only parameter set so ground stations finish their start-up handshake
      const uint8_t sys = m.payload.size() > 0 ? m.payload[m.msgid == PARAM_REQUEST_LIST ? 0 : 2] : 1;
      const uint8_t target = sys == 0 ? 1 : sys;
      send(target, PARAM_VALUE, pack_param_value("SIM_PHYS_RATE", static_cast<float>(1.0 / sim.clock.dt()), 9, 2, 0));
      send(target, PARAM_VALUE, pack_param_value("SIM_TIME_SCALE", static_cast<float>(sim.clock.time_scale()), 9, 2, 1));
      break;
    }
    case MISSION_REQUEST_LIST: {
      const uint8_t target = m.payload.empty() || m.payload[0] == 0 ? 1 : m.payload[0];
      send(target, MISSION_COUNT, pack_mission_count(0, m.sysid, m.compid));
      break;
    }
    default:
      break;
  }
}

}  // namespace aerosim
