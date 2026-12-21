#include "aerosim/config.hpp"

#include <cmath>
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
    if (j.contains("ground_effect")) {
      const auto& g = j["ground_effect"];
      if (g.is_boolean()) {
        p.ground_effect.enabled = g.get<bool>();
      } else {
        p.ground_effect.enabled = g.value("enabled", true);
        p.ground_effect.model = g.value("model", p.ground_effect.model);
        opt(g, "body_coeff", p.ground_effect.body_coeff);
        opt(g, "min_height_ratio", p.ground_effect.min_height_ratio);
        opt(g, "max_ratio", p.ground_effect.max_ratio);
        opt(g, "gear_height", p.ground_effect.gear_height);
      }
    }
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
  opt(g, "depth", s.depth);
  opt(g, "illuminated", s.illuminated);
  opt(g, "ground_posts", s.stacked_ground_post);
  s.color = v3(g.value("color", json()), s.color);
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
  opt(j, "loop", t.loop);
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
    opt(d, "depth", def.depth);
    opt(d, "illuminated", def.illuminated);
    opt(d, "ground_posts", def.stacked_ground_post);
    def.color = v3(d.value("color", json()), def.color);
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
  j["loop"] = t.loop;
  j["crash_on_collision"] = t.crash_on_collision;
  j["start"] = {{"position", {t.start_position.x(), t.start_position.y(), t.start_position.z()}},
                {"yaw_deg", rad2deg(t.start_yaw)}};
  for (const auto& g : t.gates)
    j["gates"].push_back({{"name", g.name}, {"position", {g.center.x(), g.center.y(), g.center.z()}},
                          {"yaw_deg", rad2deg(g.yaw)}, {"pitch_deg", rad2deg(g.pitch)}, {"roll_deg", rad2deg(g.roll)},
                          {"width", g.width}, {"height", g.height}, {"frame", g.frame}, {"depth", g.depth},
                          {"color", {g.color.x(), g.color.y(), g.color.z()}}, {"illuminated", g.illuminated}});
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

std::vector<SceneObject> make_airfield(double runway_length, int seed, bool trees) {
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
  for (int i = 0; i < (trees ? 60 : 0); ++i) {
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


// ------------------------------------------------------------------------------- open world
namespace {
double base_height(const Terrain* t, double n, double e) { return t ? t->contact_height(n, e) : 0.0; }

/// Rotate a generated group by yaw about its origin, then move it to `at` on the ground (height h).
void place(std::vector<SceneObject>& objs, const Vec2& at, double yaw, double h) {
  const Quat qy = quat_from_euler(0.0, 0.0, yaw);
  for (auto& o : objs) {
    o.center = qy * o.center + Vec3(at.x(), at.y(), -h);
    o.q = qy * o.q;
    o.update_cache();
  }
}

/// A box standing on the terrain: sunk 1 m so it never floats on a slope.
SceneObject standing_box(const std::string& name, const std::string& group, const Vec2& at, const Vec3& size,
                         const Vec3& color, double yaw, const Terrain* t, bool collidable = true) {
  SceneObject o;
  o.name = name;
  o.group = group;
  o.half_extents = 0.5 * Vec3(size.x(), size.y(), size.z() + 1.0);
  o.center = Vec3(at.x(), at.y(), -(base_height(t, at.x(), at.y()) + 0.5 * size.z() - 0.5));
  o.q = quat_from_euler(0.0, 0.0, yaw);
  o.color = color;
  o.collidable = collidable;
  o.update_cache();
  return o;
}
}  // namespace

std::vector<TerrainRoad> town_streets(const TownParams& p) {
  std::vector<TerrainRoad> out;
  const double c = std::cos(p.yaw), s = std::sin(p.yaw);
  auto world = [&](double ln, double le) { return Vec2(p.center.x() + c * ln - s * le, p.center.y() + s * ln + c * le); };
  const int nn = static_cast<int>(p.size.x() / p.block), ne = static_cast<int>(p.size.y() / p.block);
  const double hn = 0.5 * nn * p.block, he = 0.5 * ne * p.block;
  for (int k = 0; k <= nn; ++k) {
    TerrainRoad r;
    r.name = "street_n" + std::to_string(k);
    r.width = p.street;
    r.blend = 4.0;
    r.points = {world(-hn + k * p.block, -he - 20), world(-hn + k * p.block, he + 20)};
    out.push_back(r);
  }
  for (int k = 0; k <= ne; ++k) {
    TerrainRoad r;
    r.name = "street_e" + std::to_string(k);
    r.width = p.street;
    r.blend = 4.0;
    r.points = {world(-hn - 20, -he + k * p.block), world(hn + 20, -he + k * p.block)};
    out.push_back(r);
  }
  return out;
}

std::vector<SceneObject> make_town(const TownParams& p, const Terrain* t) {
  std::vector<SceneObject> out;
  Rng rng(p.seed);
  const double c = std::cos(p.yaw), s = std::sin(p.yaw);
  auto world = [&](double ln, double le) { return Vec2(p.center.x() + c * ln - s * le, p.center.y() + s * ln + c * le); };
  const int nn = static_cast<int>(p.size.x() / p.block), ne = static_cast<int>(p.size.y() / p.block);
  const double hn = 0.5 * nn * p.block, he = 0.5 * ne * p.block;
  const double R = 0.5 * std::hypot(nn * p.block, ne * p.block);
  static const Vec3 palette[] = {Vec3(0.78, 0.72, 0.62), Vec3(0.62, 0.36, 0.28), Vec3(0.70, 0.70, 0.68),
                                 Vec3(0.86, 0.84, 0.80), Vec3(0.55, 0.50, 0.45), Vec3(0.66, 0.58, 0.46)};
  const int sq_n = nn / 2, sq_e = ne / 2;                // the middle block is the town square
  int b = 0;
  for (int bn = 0; bn < nn; ++bn)
    for (int be = 0; be < ne; ++be) {
      const double cn = -hn + (bn + 0.5) * p.block, ce = -he + (be + 0.5) * p.block;
      const double inner = p.block - p.street - 6.0;      // lot area inside the sidewalks
      if (bn == sq_n && be == sq_e) {
        const Vec2 at = world(cn, ce);
        SceneObject pad = standing_box("town_square_helipad", "town/pads", at, Vec3(14, 14, 0.06), Vec3(0.92, 0.82, 0.15),
                                       p.yaw, t, false);
        pad.half_extents.z() = 0.03;
        pad.center.z() = -(base_height(t, at.x(), at.y()) + 0.03);
        pad.kind = "marker";
        pad.emissive = 0.15;
        pad.update_cache();
        out.push_back(pad);
        const Vec2 tw = world(cn + 0.35 * inner, ce + 0.35 * inner);
        out.push_back(standing_box("clock_tower", "town/landmarks", tw, Vec3(7, 7, 42), Vec3(0.72, 0.66, 0.55), p.yaw, t));
        continue;
      }
      const double dc = std::hypot(cn, ce) / R;            // 0 downtown .. 1 edge
      const int lots_n = rng.uniform() < 0.5 ? 2 : 3, lots_e = 2;
      for (int ln = 0; ln < lots_n; ++ln)
        for (int le = 0; le < lots_e; ++le) {
          if (rng.uniform() < 0.12) continue;              // parking lot / garden
          const double ln_size = inner / lots_n, le_size = inner / lots_e;
          const double fn = ln_size * rng.uniform(0.55, 0.9), fe = le_size * rng.uniform(0.55, 0.9);
          const double on = cn - 0.5 * inner + (ln + 0.5) * ln_size, oe = ce - 0.5 * inner + (le + 0.5) * le_size;
          const double tall = std::max(0.0, 1.0 - 1.3 * dc);
          const int floors = std::max(1, static_cast<int>(std::lround(rng.uniform(1.0, 3.0) + tall * tall * rng.uniform(0, p.max_floors))));
          const double height = floors * 3.3 + 1.0;
          Vec3 col = palette[rng.next() % 6];
          if (floors >= 8) col = Vec3(0.35, 0.45, 0.55);   // glass towers downtown
          out.push_back(standing_box("building_" + std::to_string(b++), "town/buildings", world(on, oe), Vec3(fn, fe, height), col,
                                     p.yaw, t));
        }
    }
  // water tower at the edge of town
  const Vec2 wt = world(hn + 60, -he + 40);
  out.push_back(standing_box("water_tower_leg", "town/landmarks", wt, Vec3(3, 3, 30), Vec3(0.6, 0.6, 0.62), 0.0, t));
  SceneObject tank = standing_box("water_tower_tank", "town/landmarks", wt, Vec3(11, 11, 9), Vec3(0.82, 0.84, 0.86), 0.0, t);
  tank.center.z() -= 30.0;
  tank.update_cache();
  out.push_back(tank);
  return out;
}

std::vector<SceneObject> make_wind_farm(const std::vector<Vec2>& sites, double hub, double rotor, double wind_from_deg,
                                        const Terrain* t) {
  std::vector<SceneObject> out;
  const double yaw = deg2rad(wind_from_deg);       // nacelle faces the wind
  int k = 0;
  for (const Vec2& at : sites) {
    const std::string id = std::to_string(k++);
    out.push_back(standing_box("turbine_tower_" + id, "landmarks/wind_farm", at, Vec3(4, 4, hub), Vec3(0.92, 0.93, 0.94), yaw, t));
    const double base = base_height(t, at.x(), at.y());
    const Quat qy = quat_from_euler(0, 0, yaw);
    SceneObject nac;
    nac.name = "turbine_nacelle_" + id;
    nac.group = "landmarks/wind_farm";
    nac.center = Vec3(at.x(), at.y(), -(base + hub + 1.5));
    nac.half_extents = Vec3(6, 2, 2);
    nac.q = qy;
    nac.color = Vec3(0.92, 0.93, 0.94);
    nac.update_cache();
    out.push_back(nac);
    const Vec3 hubp = nac.center + qy * Vec3(6.5, 0, 0);
    for (int b = 0; b < 3; ++b) {
      const double a = 2.0 * kPi * b / 3.0 + 0.4 * k;
      SceneObject bl;
      bl.name = "turbine_blade_" + id + "_" + std::to_string(b);
      bl.group = "landmarks/wind_farm";
      bl.q = qy * quat_from_euler(a, 0, 0);
      bl.half_extents = Vec3(0.3, 0.25 * rotor, 1.1);
      bl.center = hubp + bl.q * Vec3(0, 0.25 * rotor + 1.0, 0);
      bl.color = Vec3(0.95, 0.95, 0.96);
      bl.update_cache();
      out.push_back(bl);
    }
    SceneObject lamp = nac;
    lamp.name = "turbine_light_" + id;
    lamp.kind = "light";
    lamp.half_extents = Vec3(0.4, 0.4, 0.3);
    lamp.center = nac.center + Vec3(0, 0, -2.3);
    lamp.color = Vec3(1.0, 0.1, 0.05);
    lamp.emissive = 2.0;
    lamp.collidable = false;
    lamp.update_cache();
    out.push_back(lamp);
  }
  return out;
}

std::vector<SceneObject> make_radio_tower(const Vec2& at, double height, const Terrain* t) {
  std::vector<SceneObject> out;
  out.push_back(standing_box("radio_mast", "landmarks/radio_tower", at, Vec3(2.5, 2.5, height), Vec3(0.85, 0.25, 0.2), 0.0, t));
  const double base = base_height(t, at.x(), at.y());
  for (int k = 1; k <= 3; ++k) {
    SceneObject l;
    l.name = "radio_light_" + std::to_string(k);
    l.group = "landmarks/radio_tower";
    l.kind = "light";
    l.center = Vec3(at.x(), at.y(), -(base + height * k / 3.0 + 0.4));
    l.half_extents = Vec3(0.6, 0.6, 0.4);
    l.color = Vec3(1.0, 0.1, 0.05);
    l.emissive = 3.0;
    l.collidable = false;
    l.update_cache();
    out.push_back(l);
  }
  out.push_back(standing_box("radio_hut", "landmarks/radio_tower", at + Vec2(8, 6), Vec3(6, 4, 3), Vec3(0.6, 0.6, 0.58), 0.0, t));
  return out;
}

std::vector<SceneObject> make_power_line(const std::vector<Vec2>& pts, double spacing, double height, const Terrain* t) {
  std::vector<SceneObject> out;
  int k = 0;
  for (size_t i = 1; i < pts.size(); ++i) {
    const Vec2 a = pts[i - 1], b = pts[i];
    const double len = (b - a).norm();
    const double yaw = std::atan2(b.y() - a.y(), b.x() - a.x());
    for (double d = 0.0; d < len; d += spacing) {
      const Vec2 p = a + (b - a) * (d / len);
      const std::string id = std::to_string(k++);
      out.push_back(standing_box("pole_" + id, "landmarks/power_line", p, Vec3(0.4, 0.4, height), Vec3(0.40, 0.30, 0.22), yaw, t));
      SceneObject arm = standing_box("crossarm_" + id, "landmarks/power_line", p, Vec3(0.3, 3.0, 0.3), Vec3(0.40, 0.30, 0.22), yaw, t);
      arm.center.z() -= height - 0.6;
      arm.update_cache();
      out.push_back(arm);
    }
  }
  return out;
}

std::vector<SceneObject> make_farms(const std::vector<Vec2>& centers, double radius, int count, uint64_t seed,
                                    const Terrain* t) {
  std::vector<SceneObject> out;
  Rng rng(seed);
  int made = 0, tries = 0;
  while (made < count && tries++ < count * 60 && !centers.empty()) {
    const Vec2 c = centers[rng.next() % centers.size()];
    const double a = rng.uniform(0, 2 * kPi), r = rng.uniform(0.35, 1.0) * radius;
    const Vec2 at = c + r * Vec2(std::cos(a), std::sin(a));
    if (t) {
      if (!t->inside(at.x(), at.y())) continue;
      const Surface s = t->surface(at.x(), at.y());
      if (s != Surface::Field && s != Surface::Grass) continue;
      if (t->canopy(at.x(), at.y()) > 0.5 || -t->normal(at.x(), at.y()).z() < 0.985) continue;
      bool clear = true;
      for (double dn = -40; dn <= 40 && clear; dn += 20)
        for (double de = -40; de <= 40; de += 20) {
          const Surface q = t->surface(at.x() + dn, at.y() + de);
          if (q == Surface::Road || q == Surface::Town || q == Surface::Paved || q == Surface::Water) { clear = false; break; }
        }
      if (!clear) continue;
    }
    const double yaw = rng.uniform(0, kPi);
    const std::string id = std::to_string(made++);
    const Quat qy = quat_from_euler(0, 0, yaw);
    auto off = [&](double n, double e) { const Vec3 v = qy * Vec3(n, e, 0); return Vec2(at.x() + v.x(), at.y() + v.y()); };
    out.push_back(standing_box("farmhouse_" + id, "countryside/farms", off(0, 0), Vec3(12, 9, 7), Vec3(0.88, 0.85, 0.78), yaw, t));
    out.push_back(standing_box("barn_" + id, "countryside/farms", off(28, 6), Vec3(24, 14, 10), Vec3(0.55, 0.18, 0.14), yaw, t));
    out.push_back(standing_box("silo_" + id, "countryside/farms", off(28, -14), Vec3(5, 5, 16), Vec3(0.75, 0.76, 0.78), yaw, t));
  }
  return out;
}

namespace {
Vec2 v2(const json& j, const Vec2& def = Vec2::Zero()) {
  if (!j.is_array() || j.size() < 2) return def;
  return Vec2(j[0].get<double>(), j[1].get<double>());
}
std::vector<Vec2> v2list(const json& j) {
  std::vector<Vec2> out;
  for (const auto& p : j) out.push_back(v2(p));
  return out;
}
Surface surface_from_string(const std::string& s) {
  for (int k = 0; k < static_cast<int>(Surface::Count); ++k)
    if (s == to_string(static_cast<Surface>(k))) return static_cast<Surface>(k);
  throw std::runtime_error("unknown terrain surface '" + s + "'");
}
TownParams town_params(const json& g) {
  TownParams p;
  p.center = v2(g.value("center", json()), p.center);
  p.size = v2(g.value("size", json()), p.size);
  p.yaw = deg2rad(g.value("yaw_deg", 0.0));
  p.block = g.value("block", p.block);
  p.street = g.value("street", p.street);
  p.max_floors = g.value("max_floors", p.max_floors);
  p.seed = g.value("seed", p.seed);
  return p;
}
TerrainParams terrain_from_json(const json& t) {
  TerrainParams p;
  opt(t, "size", p.size);
  opt(t, "resolution", p.resolution);
  opt(t, "seed", p.seed);
  opt(t, "hill_height", p.hill_height);
  opt(t, "hill_scale", p.hill_scale);
  opt(t, "octaves", p.octaves);
  opt(t, "water_level", p.water_level);
  opt(t, "tree_height", p.tree_height);
  opt(t, "forest_cover", p.forest_cover);
  opt(t, "rock_slope", p.rock_slope);
  opt(t, "snow_line", p.snow_line);
  for (const auto& f : t.value("flats", json::array())) {
    TerrainFlat F;
    F.name = f.value("name", "site");
    F.center = v2(f.value("center", json()));
    F.size = v2(f.value("size", json()), F.size);
    F.yaw = deg2rad(f.value("yaw_deg", 0.0));
    if (f.contains("height") && f["height"].is_number()) F.height = f["height"].get<double>();
    F.blend = f.value("blend", F.blend);
    F.surface = surface_from_string(f.value("surface", "grass"));
    F.farmland = f.value("farmland", false);
    p.flats.push_back(F);
  }
  for (const auto& l : t.value("lakes", json::array())) {
    TerrainLake L;
    L.name = l.value("name", "lake");
    L.center = v2(l.value("center", json()));
    L.radius = l.value("radius", L.radius);
    L.depth = l.value("depth", L.depth);
    p.lakes.push_back(L);
  }
  for (const auto& m : t.value("mountains", json::array())) {
    TerrainMountain M;
    M.name = m.value("name", "mountain");
    M.center = v2(m.value("center", json()));
    M.radius = m.value("radius", M.radius);
    M.height = m.value("height", M.height);
    p.mountains.push_back(M);
  }
  for (const auto& r : t.value("roads", json::array())) {
    TerrainRoad R;
    R.name = r.value("name", "road");
    R.points = v2list(r.at("points"));
    R.width = r.value("width", R.width);
    R.blend = r.value("blend", R.blend);
    R.surface = surface_from_string(r.value("surface", "road"));
    p.roads.push_back(R);
  }
  return p;
}
}  // namespace

TerrainParams parse_terrain_params(const std::string& text) { return terrain_from_json(json::parse(text)); }

std::vector<SceneObject> parse_environment_json(const std::string& text, Weather* weather, bool* has_ground,
                                                std::shared_ptr<const Terrain>* terrain_out, EnvironmentExtras* extras) {
  const json j = json::parse(text);
  std::vector<SceneObject> out;
  // terrain first: generators stand their objects on it
  std::shared_ptr<const Terrain> terrain;
  if (j.contains("terrain")) {
    TerrainParams tp = terrain_from_json(j["terrain"]);
    auto clearing = [&](const std::string& name, const Vec2& at, double size) {
      TerrainFlat f;
      f.name = name;
      f.center = at;
      f.size = Vec2(size, size);
      f.blend = 25.0;
      f.surface = Surface::Grass;
      tp.flats.push_back(f);
    };
    for (const auto& g : j.value("generators", json::array())) {
      const std::string type = g.value("type", "");
      if (type == "town") {
        const auto streets = town_streets(town_params(g));
        tp.roads.insert(tp.roads.end(), streets.begin(), streets.end());
      } else if (type == "wind_farm") {       // each turbine stands in a small clearing
        int k = 0;
        for (const auto& site : g.at("sites")) clearing("turbine_" + std::to_string(k++), v2(site), 40.0);
      } else if (type == "radio_tower") {
        clearing("radio_tower", v2(g.at("position")) + Vec2(4, 3), 40.0);
      } else if (type == "pads") {
        for (const auto& pd : g.value("items", json::array()))
          clearing(pd.value("name", "pad"), v2(pd.at("position")), pd.value("size", 12.0) + 16.0);
      }
    }
    terrain = std::make_shared<const Terrain>(tp);
  }
  const Terrain* T = terrain.get();
  if (j.contains("generators")) {
    for (const auto& g : j["generators"]) {
      const std::string type = g.value("type", "");
      std::vector<SceneObject> o;
      if (type == "indoor_arena") {
        const Vec3 size = v3(g.value("size", json()), Vec3(60, 30, 12));
        o = make_indoor_arena(size.x(), size.y(), size.z(), g.value("light_rows", 3));
      } else if (type == "airfield") {
        o = make_airfield(g.value("runway_length", 600.0), g.value("seed", 3), g.value("trees", true));
        const Vec2 at = v2(g.value("position", json()));
        double h = base_height(T, at.x(), at.y());
        if (T && g.contains("site")) {
          const double fh = T->flat_height(g["site"].get<std::string>());
          if (!std::isnan(fh)) h = fh;
        }
        place(o, at, deg2rad(g.value("yaw_deg", 0.0)), h);
      } else if (type == "town") {
        o = make_town(town_params(g), T);
      } else if (type == "wind_farm") {
        o = make_wind_farm(v2list(g.at("sites")), g.value("hub_height", 80.0), g.value("rotor_diameter", 80.0),
                           g.value("wind_from_deg", 270.0), T);
      } else if (type == "radio_tower") {
        o = make_radio_tower(v2(g.at("position")), g.value("height", 120.0), T);
      } else if (type == "power_line") {
        o = make_power_line(v2list(g.at("points")), g.value("spacing", 70.0), g.value("height", 12.0), T);
      } else if (type == "farms") {
        o = make_farms(v2list(g.at("centers")), g.value("radius", 800.0), g.value("count", 12), g.value("seed", uint64_t{9}), T);
      } else if (type == "pads") {
        for (const auto& pd : g.value("items", json::array())) {
          const Vec2 at = v2(pd.at("position"));
          const double sz = pd.value("size", 12.0);
          SceneObject pad;
          pad.name = pd.value("name", "pad");
          pad.group = "landmarks/pads";
          pad.kind = "marker";
          pad.half_extents = Vec3(0.5 * sz, 0.5 * sz, 0.03);
          pad.center = Vec3(at.x(), at.y(), -(base_height(T, at.x(), at.y()) + 0.03));
          pad.color = v3(pd.value("color", json()), Vec3(0.92, 0.82, 0.15));
          pad.emissive = 0.15;
          pad.collidable = false;
          pad.update_cache();
          o.push_back(pad);
        }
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
  if (terrain_out) *terrain_out = terrain;
  if (extras) {
    *extras = EnvironmentExtras{};
    if (j.contains("ground_color")) {
      extras->has_ground_color = true;
      extras->ground_color = v3(j["ground_color"]);
      extras->ground_color2 = v3(j.value("ground_color2", j["ground_color"]));
      extras->ground_tile = j.value("ground_tile", 2.0);
    }
    for (const auto& p : j.value("paint", json::array())) {
      GroundPaint g;
      for (const auto& v : p.at("polygon")) g.poly.emplace_back(v.at(0).get<double>(), v.at(1).get<double>());
      g.color = v3(p.value("color", json()), g.color);
      g.kind = std::clamp(p.value("kind", 0), 0, 89);
      g.layer = p.value("layer", 0);
      if (g.poly.size() >= 3) extras->paint.push_back(std::move(g));
    }
  }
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
    std::shared_ptr<const Terrain> terrain;
    EnvironmentExtras extras;
    if (j.contains("environment")) {
      const auto& e = j["environment"];
      if (e.is_string())
        env_objects_ = parse_environment_json(read_file(resolve_path(e.get<std::string>(), base)), &w, &ground, &terrain, &extras);
      else env_objects_ = parse_environment_json(e.dump(), &w, &ground, &terrain, &extras);
    }
    scene.terrain = terrain;
    scene.set_paint(extras.paint);
    dyn_objects_.clear();
    dyn_ids_.clear();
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
    } else {
      scene.ground_color = Vec3(0.28, 0.42, 0.22);
      scene.ground_color2 = Vec3(0.25, 0.38, 0.20);
    }
    if (extras.has_ground_color) {
      scene.ground_color = extras.ground_color;
      scene.ground_color2 = extras.ground_color2;
      scene.ground_tile = extras.ground_tile;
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
      if (jv.contains("altitude_agl") && terrain)
        v.position.z() = -(terrain->surface_height(v.position.x(), v.position.y()) + jv["altitude_agl"].get<double>());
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
      if (jv.contains("camera")) {          // per-scenario camera overrides (e.g. a longer range outdoors)
        const auto& c = jv["camera"];
        auto& cam = v.sensors.camera;
        opt(c, "width", cam.width);
        opt(c, "height", cam.height);
        opt(c, "hfov_deg", cam.hfov_deg);
        opt(c, "uptilt_deg", cam.uptilt_deg);
        opt(c, "max_depth", cam.max_depth);
        cam.mount_position = v3(c.value("mount_position", json()), cam.mount_position);
      }
      if (jv.contains("mission")) {
        const auto& m = jv["mission"];
        const bool agl = m.value("altitude", std::string("datum")) == "agl";
        for (const auto& wp : m.at("waypoints")) {
          Vec3 p = v3(wp);
          // waypoints are [north, east, altitude]; altitude above the datum or above the ground
          const double alt = p.z() + (agl && terrain ? terrain->surface_height(p.x(), p.y()) : 0.0);
          v.mission.push_back(Vec3(p.x(), p.y(), -alt));
        }
        v.mission_speed = m.value("speed", 0.0);
        v.mission_loop = m.value("loop", true);
        v.mission_min_agl = m.value("min_agl", 0.0);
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
