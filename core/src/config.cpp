#include "aerosim/config.hpp"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <sstream>
#include <stdexcept>

namespace aerosim {

using nlohmann::json;
namespace fs = std::filesystem;

namespace {
std::string read_file(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot open " + path);
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}
Vec3 v3(const json& j, const Vec3& def = Vec3::Zero()) {
  if (!j.is_array() || j.size() != 3) return def;
  return Vec3(j[0].get<double>(), j[1].get<double>(), j[2].get<double>());
}
template <typename T>
void opt(const json& j, const char* key, T& out) {
  if (j.contains(key)) out = j.at(key).get<T>();
}
std::string dir_of(const std::string& path) { return fs::path(path).parent_path().string(); }

MotorParams parse_motor(const json& j, MotorParams m) {
  opt(j, "max_speed", m.max_speed);
  opt(j, "tau_up", m.tau_up);
  opt(j, "tau_down", m.tau_down);
  return m;
}
BatteryParams parse_battery(const json& j, BatteryParams b) {
  opt(j, "cells", b.cells);
  opt(j, "capacity_mah", b.capacity_mah);
  opt(j, "internal_resistance", b.internal_resistance);
  opt(j, "initial_soc", b.initial_soc);
  opt(j, "electrical_efficiency", b.electrical_efficiency);
  opt(j, "avionics_power", b.avionics_power);
  opt(j, "cutoff_cell_voltage", b.cutoff_cell_voltage);
  return b;
}
ContactParams parse_contact(const json& j, ContactParams c) {
  opt(j, "radius", c.radius);
  opt(j, "crash_vertical_speed", c.crash_vertical_speed);
  opt(j, "crash_tilt_deg", c.crash_tilt_deg);
  opt(j, "ground_friction", c.ground_friction);
  opt(j, "max_ground_pitch_deg", c.max_ground_pitch_deg);
  return c;
}
Mat3 parse_inertia(const json& j, const Mat3& def) {
  if (!j.is_array()) return def;
  if (j.size() == 3 && j[0].is_number()) return Vec3(j[0].get<double>(), j[1].get<double>(), j[2].get<double>()).asDiagonal();
  Mat3 m;
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c) m(r, c) = j.at(static_cast<size_t>(r)).at(static_cast<size_t>(c)).get<double>();
  return m;
}
SensorParams parse_sensors(const json& j, SensorParams s) {
  if (j.contains("imu")) {
    const auto& i = j["imu"];
    opt(i, "rate_hz", s.imu.rate_hz);
    opt(i, "accel_noise", s.imu.accel_noise);
    opt(i, "gyro_noise", s.imu.gyro_noise);
    opt(i, "accel_bias", s.imu.accel_bias);
    opt(i, "gyro_bias", s.imu.gyro_bias);
  }
  if (j.contains("gps")) {
    const auto& g = j["gps"];
    opt(g, "enabled", s.gps_enabled);
    opt(g, "rate_hz", s.gps.rate_hz);
    opt(g, "horiz_noise", s.gps.horiz_noise);
    opt(g, "vert_noise", s.gps.vert_noise);
    opt(g, "latency_s", s.gps.latency_s);
  }
  if (j.contains("baro")) opt(j["baro"], "noise", s.baro.noise);
  if (j.contains("camera")) {
    const auto& c = j["camera"];
    opt(c, "width", s.camera.width);
    opt(c, "height", s.camera.height);
    opt(c, "hfov_deg", s.camera.hfov_deg);
    opt(c, "uptilt_deg", s.camera.uptilt_deg);
    opt(c, "max_depth", s.camera.max_depth);
    s.camera.mount_position = v3(c.value("mount_position", json()), s.camera.mount_position);
  }
  return s;
}

VehicleSpec parse_vehicle(const json& j, const std::string& base) {
  VehicleSpec v;
  const std::string type = j.value("type", "multirotor");
  v.name = j.value("name", "vehicle");
  if (j.contains("sensors")) v.sensors = parse_sensors(j["sensors"], v.sensors);
  if (type == "multirotor") {
    v.type = VehicleType::Multirotor;
    MultirotorParams& p = v.multirotor;
    p.name = v.name;
    opt(j, "mass", p.mass);
    p.inertia = parse_inertia(j.value("inertia", json()), p.inertia);
    const double arm = j.value("arm_length", 0.225);
    const double rotor_z = j.value("rotor_z", 0.0);
    if (j.contains("rotors")) {
      p.rotors.clear();
      for (const auto& r : j["rotors"]) p.rotors.push_back({v3(r.at("position")), r.value("spin", 1)});
    } else {
      p.rotors = MultirotorParams::quad_x(arm, rotor_z);
    }
    if (j.contains("motor")) p.motor = parse_motor(j["motor"], p.motor);
    if (j.contains("prop")) {
      const auto& pr = j["prop"];
      p.prop_model = pr.value("model", "ideal");
      opt(pr, "max_thrust", p.max_thrust_per_rotor);
      opt(pr, "torque_ratio", p.torque_ratio);
      opt(pr, "diameter", p.prop_diameter);
      if (pr.contains("table")) p.prop_table = resolve_path(pr["table"].get<std::string>(), base);
    }
    p.drag_linear = v3(j.value("drag_linear", json()), p.drag_linear);
    opt(j, "drag_quadratic", p.drag_quadratic);
    opt(j, "angular_damping", p.angular_damping);
    opt(j, "rotor_drag_coeff", p.rotor_drag_coeff);
    if (j.contains("battery")) p.battery = parse_battery(j["battery"], p.battery);
    if (j.contains("contact")) p.contact = parse_contact(j["contact"], p.contact);
    if (j.contains("gains")) {
      const auto& g = j["gains"];
      v.mr_gains.rate_kp = v3(g.value("rate_kp", json()), v.mr_gains.rate_kp);
      opt(g, "att_kp", v.mr_gains.att_kp);
      opt(g, "max_tilt_deg", v.mr_gains.max_tilt_deg);
      opt(g, "max_rate_deg", v.mr_gains.max_rate_deg);
      opt(g, "max_yaw_rate_deg", v.mr_gains.max_yaw_rate_deg);
      opt(g, "max_speed", v.mr_gains.max_speed);
      opt(g, "vel_kp", v.mr_gains.vel_kp);
    }
  } else if (type == "fixed_wing") {
    v.type = VehicleType::FixedWing;
    FixedWingParams& p = v.fixed_wing;
    p.name = v.name;
    opt(j, "mass", p.mass);
    p.inertia = parse_inertia(j.value("inertia", json()), p.inertia);
    if (j.contains("geometry")) {
      const auto& g = j["geometry"];
      opt(g, "S", p.S); opt(g, "b", p.b); opt(g, "c", p.c); opt(g, "e", p.e);
    }
    if (j.contains("aero")) {
      const auto& a = j["aero"];
#define AERO(k) opt(a, #k, p.k)
      AERO(CL0); AERO(CLa); AERO(CLq); AERO(CLde); AERO(CD0); AERO(CDa); AERO(CDq); AERO(CDde); AERO(CDp);
      AERO(Cm0); AERO(Cma); AERO(Cmq); AERO(Cmde); AERO(CY0); AERO(CYb); AERO(CYp); AERO(CYr); AERO(CYda);
      AERO(CYdr); AERO(Cl0); AERO(Clb); AERO(Clp); AERO(Clr); AERO(Clda); AERO(Cldr); AERO(Cn0); AERO(Cnb);
      AERO(Cnp); AERO(Cnr); AERO(Cnda); AERO(Cndr); AERO(stall_M); AERO(stall_alpha0);
#undef AERO
    }
    if (j.contains("max_deflection_deg")) p.max_deflection = deg2rad(j["max_deflection_deg"].get<double>());
    if (j.contains("propulsion")) {
      const auto& pr = j["propulsion"];
      opt(pr, "S_prop", p.S_prop); opt(pr, "C_prop", p.C_prop); opt(pr, "k_motor", p.k_motor);
      if (pr.contains("motor")) p.motor = parse_motor(pr["motor"], p.motor);
    }
    if (j.contains("battery")) p.battery = parse_battery(j["battery"], p.battery);
    if (j.contains("contact")) p.contact = parse_contact(j["contact"], p.contact);
    if (j.contains("gains")) {
      const auto& g = j["gains"];
      opt(g, "trim_throttle", v.fw_gains.trim_throttle);
      opt(g, "trim_elevator", v.fw_gains.trim_elevator);
      opt(g, "alt_kp", v.fw_gains.alt_kp);
      opt(g, "course_kp", v.fw_gains.course_kp);
    }
    v.mode = FlightMode::Stabilized;
  } else {
    throw std::runtime_error("unknown vehicle type '" + type + "'");
  }
  return v;
}

GateSpec parse_gate(const json& g, const GateSpec& def) {
  GateSpec s = def;
  opt(g, "name", s.name);
  s.center = v3(g.at("position"));
  if (s.center.z() >= 0.0) throw std::runtime_error("gate '" + s.name + "' must be above the floor (d < 0, NED)");
  s.yaw = deg2rad(g.value("yaw_deg", rad2deg(def.yaw)));
  s.pitch = deg2rad(g.value("pitch_deg", 0.0));
  s.roll = deg2rad(g.value("roll_deg", 0.0));
  opt(g, "width", s.width);
  opt(g, "height", s.height);
  opt(g, "frame", s.frame);
  opt(g, "illuminated", s.illuminated);
  s.light_color = v3(g.value("light_color", json()), s.light_color);
  return s;
}
}  // namespace

std::string data_dir() {
  if (const char* e = std::getenv("AEROSIM_DATA")) return e;
#ifdef AEROSIM_DATA_DIR
  return AEROSIM_DATA_DIR;
#else
  return "data";
#endif
}

std::string resolve_path(const std::string& path, const std::string& base_dir) {
  const fs::path p(path);
  if (p.is_absolute()) return path;
  if (!base_dir.empty() && fs::exists(fs::path(base_dir) / p)) return (fs::path(base_dir) / p).string();
  if (fs::exists(fs::path(data_dir()) / p)) return (fs::path(data_dir()) / p).string();
  return path;
}

VehicleSpec parse_vehicle_json(const std::string& text, const std::string& base) { return parse_vehicle(json::parse(text), base); }
VehicleSpec load_vehicle_file(const std::string& path) { return parse_vehicle(json::parse(read_file(path)), dir_of(path)); }

TrackSpec parse_track_json(const std::string& text) {
  const json j = json::parse(text);
  TrackSpec t;
  opt(j, "name", t.name);
  opt(j, "laps", t.laps);
  opt(j, "crash_on_collision", t.crash_on_collision);
  if (j.contains("start")) {
    t.start_position = v3(j["start"].value("position", json()), t.start_position);
    t.start_yaw = deg2rad(j["start"].value("yaw_deg", 0.0));
  }
  GateSpec def;
  if (j.contains("gate_defaults")) {
    const auto& d = j["gate_defaults"];
    opt(d, "width", def.width);
    opt(d, "height", def.height);
    opt(d, "frame", def.frame);
    opt(d, "illuminated", def.illuminated);
    def.light_color = v3(d.value("light_color", json()), def.light_color);
  }
  int i = 0;
  for (const auto& g : j.at("gates")) {
    GateSpec s = parse_gate(g, def);
    if (s.name.empty()) s.name = "gate_" + std::to_string(i);
    t.gates.push_back(s);
    ++i;
  }
  if (t.gates.size() < 2) throw std::runtime_error("a track needs at least two gates");
  return t;
}
TrackSpec load_track_file(const std::string& path) { return parse_track_json(read_file(path)); }

std::string track_to_json(const TrackSpec& t) {
  json j;
  j["name"] = t.name;
  j["laps"] = t.laps;
  j["crash_on_collision"] = t.crash_on_collision;
  j["start"] = {{"position", {t.start_position.x(), t.start_position.y(), t.start_position.z()}},
                {"yaw_deg", rad2deg(t.start_yaw)}};
  for (const auto& g : t.gates)
    j["gates"].push_back({{"name", g.name}, {"position", {g.center.x(), g.center.y(), g.center.z()}},
                          {"yaw_deg", rad2deg(g.yaw)}, {"pitch_deg", rad2deg(g.pitch)}, {"roll_deg", rad2deg(g.roll)},
                          {"width", g.width}, {"height", g.height}});
  return j.dump(2);
}

std::vector<SceneObject> make_indoor_arena(double L, double W, double H, int light_rows) {
  Scene s;
  const Vec3 wall(0.16, 0.17, 0.20), trim(0.05, 0.05, 0.06), truss(0.30, 0.30, 0.32), light(1.0, 0.97, 0.9);
  const double t = 0.3;
  // walls (the floor is the ground plane)
  s.add_box("wall_north", "arena/walls", Vec3(L / 2 + t / 2, 0, -H / 2), Vec3(t, W + 2 * t, H), wall);
  s.add_box("wall_south", "arena/walls", Vec3(-L / 2 - t / 2, 0, -H / 2), Vec3(t, W + 2 * t, H), wall);
  s.add_box("wall_east", "arena/walls", Vec3(0, W / 2 + t / 2, -H / 2), Vec3(L, t, H), wall);
  s.add_box("wall_west", "arena/walls", Vec3(0, -W / 2 - t / 2, -H / 2), Vec3(L, t, H), wall);
  s.add_box("ceiling", "arena/structure", Vec3(0, 0, -H - t / 2), Vec3(L + 2 * t, W + 2 * t, t), trim);
  // accent stripes along the walls (visual)
  for (int side : {-1, 1})
    s.add_box(std::string("stripe_") + (side < 0 ? "west" : "east"), "arena/walls",
              Vec3(0, side * (W / 2 - 0.01), -1.2), Vec3(L, 0.02, 0.15), Vec3(0.9, 0.35, 0.05), {.emissive = 1.2, .collidable = false, .kind = "light"});
  // roof trusses and light panels
  const int nt = std::max(2, static_cast<int>(L / 8.0));
  for (int i = 0; i <= nt; ++i) {
    const double x = -L / 2 + L * i / nt;
    s.add_box("truss_" + std::to_string(i), "arena/structure", Vec3(x, 0, -H + 0.4), Vec3(0.4, W, 0.5), truss);
  }
  for (int r = 0; r < light_rows; ++r) {
    const double y = -W / 2 + W * (r + 0.5) / light_rows;
    for (int i = 0; i < nt; ++i) {
      const double x = -L / 2 + L * (i + 0.5) / nt;
      s.add_box("light_" + std::to_string(r) + "_" + std::to_string(i), "arena/lights", Vec3(x, y, -H + 0.7),
                Vec3(2.0, 0.6, 0.08), light, {.emissive = 3.0, .collidable = false, .kind = "light"});
    }
  }
  // floor markings: start grid and a racing line rectangle (visual only, flush with the floor)
  s.add_box("start_pad", "arena/floor", Vec3(-L / 2 + 4.0, 0, -0.005), Vec3(3.0, 3.0, 0.01), Vec3(0.9, 0.9, 0.9),
            {.emissive = 0.2, .collidable = false, .kind = "marker"});
  s.add_box("landing_pad", "arena/floor", Vec3(-L / 2 + 4.0, -W / 2 + 4.0, -0.005), Vec3(3.0, 3.0, 0.01),
            Vec3(0.95, 0.75, 0.1), {.emissive = 0.2, .collidable = false, .kind = "marker"});
  // spectator-side safety net posts
  for (int i = 0; i <= 6; ++i) {
    const double x = -L / 2 + L * i / 6;
    s.add_box("net_post_" + std::to_string(i), "arena/safety", Vec3(x, -W / 2 + 1.0, -1.5), Vec3(0.1, 0.1, 3.0), trim);
  }
  return s.objects;
}

std::vector<SceneObject> make_airfield(double runway_length, int seed) {
  Scene s;
  Rng rng(static_cast<uint64_t>(seed));
  s.add_box("runway", "airfield/runway", Vec3(0, 0, -0.01), Vec3(runway_length, 30.0, 0.02), Vec3(0.18, 0.18, 0.19),
            {.collidable = false, .kind = "marker"});
  for (int i = 0; i < static_cast<int>(runway_length / 30); ++i)
    s.add_box("centreline_" + std::to_string(i), "airfield/runway",
              Vec3(-runway_length / 2 + 15 + i * 30, 0, -0.025), Vec3(12, 0.6, 0.01), Vec3(0.95, 0.95, 0.95),
              {.collidable = false, .kind = "marker"});
  s.add_box("taxiway", "airfield/runway", Vec3(0, 45, -0.01), Vec3(runway_length * 0.6, 15, 0.02),
            Vec3(0.2, 0.2, 0.21), {.collidable = false, .kind = "marker"});
  for (int i = 0; i < 3; ++i)
    s.add_box("hangar_" + std::to_string(i), "airfield/buildings", Vec3(-150 + i * 60, 90, -6), Vec3(40, 30, 12),
              Vec3(0.55, 0.57, 0.6));
  s.add_box("control_tower", "airfield/buildings", Vec3(80, 80, -12), Vec3(8, 8, 24), Vec3(0.75, 0.75, 0.72));
  s.add_box("helipad", "airfield/pads", Vec3(40, -50, -0.01), Vec3(12, 12, 0.02), Vec3(0.9, 0.85, 0.2),
            {.emissive = 0.1, .collidable = false, .kind = "marker"});
  s.add_box("test_area", "airfield/pads", Vec3(-60, -80, -0.01), Vec3(60, 60, 0.02), Vec3(0.30, 0.45, 0.25),
            {.collidable = false, .kind = "marker"});
  // tree line and obstacles around the field
  for (int i = 0; i < 60; ++i) {
    const double a = rng.uniform(0, 2 * kPi), r = rng.uniform(260, 420);
    const double h = rng.uniform(8, 18);
    s.add_box("tree_" + std::to_string(i), "airfield/trees", Vec3(r * std::cos(a), r * std::sin(a), -h / 2),
              Vec3(5, 5, h), Vec3(0.12, 0.30, 0.12), {.yaw = rng.uniform(0, kPi)});
  }
  for (int i = 0; i < 4; ++i)
    s.add_box("obstacle_pole_" + std::to_string(i), "airfield/obstacles", Vec3(-60 + 15 * i, -80, -6),
              Vec3(0.4, 0.4, 12), Vec3(0.9, 0.3, 0.1));
  return s.objects;
}

std::vector<SceneObject> parse_environment_json(const std::string& text, Weather* weather, bool* has_ground) {
  const json j = json::parse(text);
  std::vector<SceneObject> out;
  if (j.contains("generators")) {
    for (const auto& g : j["generators"]) {
      const std::string type = g.value("type", "");
      std::vector<SceneObject> o;
      if (type == "indoor_arena") {
        const Vec3 size = v3(g.value("size", json()), Vec3(60, 30, 12));
        o = make_indoor_arena(size.x(), size.y(), size.z(), g.value("light_rows", 3));
      } else if (type == "airfield") {
        o = make_airfield(g.value("runway_length", 600.0), g.value("seed", 3));
      } else {
        throw std::runtime_error("unknown environment generator '" + type + "'");
      }
      out.insert(out.end(), o.begin(), o.end());
    }
  }
  for (const auto& b : j.value("objects", json::array())) {
    SceneObject o;
    o.name = b.value("name", "object");
    o.group = b.value("group", "objects");
    o.kind = b.value("kind", "box");
    o.center = v3(b.at("position"));
    o.half_extents = 0.5 * v3(b.at("size"));
    o.q = quat_from_euler(deg2rad(b.value("roll_deg", 0.0)), deg2rad(b.value("pitch_deg", 0.0)),
                          deg2rad(b.value("yaw_deg", 0.0)));
    o.color = v3(b.value("color", json()), o.color);
    o.emissive = b.value("emissive", 0.0);
    o.collidable = b.value("collidable", true);
    o.update_cache();
    out.push_back(o);
  }
  if (weather && j.contains("weather")) {
    const auto& w = j["weather"];
    *weather = Weather::preset(w.is_string() ? w.get<std::string>() : w.value("preset", "clear"));
  }
  if (has_ground) *has_ground = j.value("ground", true);
  return out;
}

std::vector<SceneObject> load_environment_file(const std::string& path, Weather* weather) {
  return parse_environment_json(read_file(path), weather);
}

// ------------------------------------------------------------------------------- scenario
bool Simulation::load_scenario_file(const std::string& path, std::string* error) {
  try {
    const bool ok = load_scenario_json(read_file(path), dir_of(path), error);
    scenario_path = path;
    return ok;
  } catch (const std::exception& e) {
    if (error) *error = e.what();
    return false;
  }
}

bool Simulation::load_scenario_json(const std::string& text, const std::string& base, std::string* error) {
  try {
    const json j = json::parse(text);
    name = j.value("name", "scenario");
    mode = j.value("mode", "general") == "racing" ? SimMode::Racing : SimMode::General;
    seed = j.value("seed", 1);
    log_rate_hz = j.value("log_rate", 50.0);
    set_physics_rate(j.value("physics_rate", 500.0));
    if (j.contains("geo")) {
      geo.lat_deg = j["geo"].value("lat", geo.lat_deg);
      geo.lon_deg = j["geo"].value("lon", geo.lon_deg);
      geo.alt_m = j["geo"].value("alt", geo.alt_m);
    }
    Weather w = Weather::preset(mode == SimMode::Racing ? "indoor" : "clear");
    env_objects_.clear();
    bool ground = true;
    if (j.contains("environment")) {
      const auto& e = j["environment"];
      if (e.is_string()) env_objects_ = parse_environment_json(read_file(resolve_path(e.get<std::string>(), base)), &w, &ground);
      else env_objects_ = parse_environment_json(e.dump(), &w, &ground);
    }
    if (j.contains("weather")) {
      const auto& jw = j["weather"];
      w = Weather::preset(jw.is_string() ? jw.get<std::string>() : jw.value("preset", w.name));
      if (jw.is_object()) {
        w.wind = v3(jw.value("wind", json()), w.wind);
        w.turbulence = jw.value("turbulence", w.turbulence);
        w.visibility_m = jw.value("visibility_m", w.visibility_m);
        w.time_of_day_h = jw.value("time_of_day_h", w.time_of_day_h);
      }
    }
    scene.has_ground = ground;
    set_weather(w);
    if (mode == SimMode::Racing) {
      scene.ground_color = Vec3(0.10, 0.10, 0.11);
      scene.ground_color2 = Vec3(0.12, 0.12, 0.13);
    }
    track = TrackSpec{};
    if (j.contains("track")) {
      const auto& t = j["track"];
      track = t.is_string() ? load_track_file(resolve_path(t.get<std::string>(), base)) : parse_track_json(t.dump());
    }
    rebuild_scene();
    vehicles.clear();
    int k = 0;
    for (const auto& jv : j.value("vehicles", json::array())) {
      VehicleSpec v = jv.contains("config") ? load_vehicle_file(resolve_path(jv["config"].get<std::string>(), base))
                                            : parse_vehicle(jv.at("vehicle"), base);
      if (jv.contains("name")) v.name = jv["name"].get<std::string>();
      else v.name = v.name + "_" + std::to_string(k);
      if (jv.contains("position")) v.position = v3(jv["position"]);
      else if (mode == SimMode::Racing && !track.gates.empty()) v.position = track.start_position;
      v.yaw = deg2rad(jv.value("yaw_deg", mode == SimMode::Racing ? rad2deg(track.start_yaw) : 0.0));
      v.velocity = v3(jv.value("velocity", json()), Vec3::Zero());
      v.airborne = jv.value("airborne", false);
      if (jv.contains("mode")) v.mode = flight_mode_from_string(jv["mode"].get<std::string>());
      if (mode == SimMode::Racing && w.indoor) v.sensors.gps_enabled = false;
      if (jv.contains("setpoint")) {
        const auto& s = jv["setpoint"];
        v.setpoint.altitude = s.value("altitude", v.setpoint.altitude);
        v.setpoint.airspeed = s.value("airspeed", v.setpoint.airspeed);
        v.setpoint.heading = deg2rad(s.value("heading_deg", rad2deg(v.setpoint.heading)));
        v.setpoint.position = v3(s.value("position", json()), v.setpoint.position);
      }
      add_vehicle(v);
      ++k;
    }
    reset();
    return true;
  } catch (const std::exception& e) {
    if (error) *error = e.what();
    return false;
  }
}

}  // namespace aerosim
