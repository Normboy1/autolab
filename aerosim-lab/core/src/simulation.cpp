#include "aerosim/simulation.hpp"

#include <cmath>
#include <limits>

namespace aerosim {

const char* to_string(SimMode m) { return m == SimMode::Racing ? "racing" : "general"; }

Simulation::Simulation(double physics_rate_hz, uint64_t seed_) : clock(1.0 / physics_rate_hz), seed(seed_) {
  set_physics_rate(physics_rate_hz);
  wind.configure(weather, seed);
}

void Simulation::set_physics_rate(double hz) {
  const double ts = clock.time_scale();
  const bool p = clock.paused();
  clock = SimClock(1.0 / hz);
  clock.set_time_scale(ts);
  if (p) clock.pause();
  log_every_ = std::max(1, static_cast<int>(std::lround(hz / log_rate_hz)));
}

void Simulation::set_weather(const Weather& w) {
  weather = w;
  wind.configure(weather, seed);
}

void Simulation::set_environment_objects(const std::vector<SceneObject>& objects) {
  env_objects_ = objects;
  rebuild_scene();
}

void Simulation::set_terrain(std::shared_ptr<const Terrain> t) {
  scene.terrain = std::move(t);
  for (size_t i = 0; i < vehicles.size(); ++i) init_slot(vehicles[i], i);
}

double Simulation::height_above_ground(const Vec3& p) const {
  if (scene.terrain) return scene.terrain->height_above(p);
  return -p.z();
}

void Simulation::set_track(const TrackSpec& t) {
  track = t;
  rebuild_scene();
  for (auto& s : vehicles) s.race.configure(track, s.vehicle->contact.radius);
}

void Simulation::rebuild_scene() {
  scene.clear();
  for (const auto& o : env_objects_) scene.add_object(o);
  for (size_t i = 0; i < track.gates.size(); ++i) build_gate_geometry(scene, track.gates[i], static_cast<int>(i));
  dyn_ids_.clear();
  for (const auto& o : dyn_objects_) dyn_ids_.push_back(scene.add_object(o));
}

int Simulation::add_dynamic_object(SceneObject o) {
  o.update_cache();
  dyn_objects_.push_back(o);
  dyn_ids_.push_back(scene.add_object(std::move(o)));
  return static_cast<int>(dyn_objects_.size()) - 1;
}

bool Simulation::set_dynamic_pose(int h, const Vec3& center, const Quat& q) {
  if (h < 0 || h >= static_cast<int>(dyn_objects_.size())) return false;
  auto& o = dyn_objects_[static_cast<size_t>(h)];
  o.center = center;
  o.q = q.normalized();
  o.update_cache();
  scene.objects[static_cast<size_t>(dyn_ids_[static_cast<size_t>(h)])] = o;
  scene.objects[static_cast<size_t>(dyn_ids_[static_cast<size_t>(h)])].id = dyn_ids_[static_cast<size_t>(h)];
  return true;
}

bool Simulation::set_dynamic_color(int h, const Vec3& color, double emissive) {
  if (h < 0 || h >= static_cast<int>(dyn_objects_.size())) return false;
  auto& o = dyn_objects_[static_cast<size_t>(h)];
  o.color = color;
  o.emissive = emissive;
  auto& so = scene.objects[static_cast<size_t>(dyn_ids_[static_cast<size_t>(h)])];
  so.color = color;
  so.emissive = emissive;
  return true;
}

void Simulation::clear_dynamic_objects() {
  dyn_objects_.clear();
  rebuild_scene();
}

int Simulation::dynamic_object_id(int h) const {
  if (h < 0 || h >= static_cast<int>(dyn_ids_.size())) return -1;
  return dyn_ids_[static_cast<size_t>(h)];
}

void Simulation::init_slot(VehicleSlot& s, size_t index) {
  const VehicleSpec& sp = s.spec;
  if (sp.type == VehicleType::Multirotor) {
    s.vehicle = std::make_unique<Multirotor>(sp.multirotor);
    s.mr_ctrl.gains = sp.mr_gains;
    s.mr_ctrl.configure(static_cast<const Multirotor&>(*s.vehicle));
  } else {
    s.vehicle = std::make_unique<FixedWing>(sp.fixed_wing);
    s.fw_ctrl.gains = sp.fw_gains;
    s.fw_ctrl.reset();
  }
  s.vehicle->name = sp.name;
  RigidBodyState st;
  st.pos = sp.position;
  st.vel = sp.velocity;
  st.q = quat_from_euler(0.0, 0.0, sp.yaw);
  if (scene.terrain) {
    s.vehicle->ground_z = -scene.terrain->contact_height(st.pos.x(), st.pos.y());
    s.vehicle->ground_is_water = scene.terrain->is_water(st.pos.x(), st.pos.y());
    if (!sp.airborne) st.pos.z() = s.vehicle->ground_z;    // parked vehicles sit on the terrain
  } else {
    s.vehicle->ground_z = 0.0;
    s.vehicle->ground_is_water = false;
  }
  s.vehicle->reset(st, sp.airborne);
  s.mode = sp.mode;
  s.setpoint = sp.setpoint;
  s.input = PilotInput{};
  if (sp.airborne && sp.type == VehicleType::FixedWing) s.input.throttle = 0.6;
  s.external_actuators = false;
  s.actuator_cmd.assign(s.vehicle->num_actuators(), 0.0);
  s.sensors.configure(sp.sensors, seed + 7919 * index, geo);
  s.race.configure(track, s.vehicle->contact.radius);
  s.last_collision = -1;
}

int Simulation::add_vehicle(const VehicleSpec& spec) {
  VehicleSlot s;
  s.spec = spec;
  vehicles.push_back(std::move(s));
  init_slot(vehicles.back(), vehicles.size() - 1);
  return static_cast<int>(vehicles.size()) - 1;
}

void Simulation::reset() {
  clock.reset();
  wind.configure(weather, seed);
  for (size_t i = 0; i < vehicles.size(); ++i) init_slot(vehicles[i], i);
  recorder.clear();
  event_log.clear();
  pending_.clear();
}

int Simulation::advance(double wall_dt) {
  const int n = clock.steps_for_frame(wall_dt);
  step(n);
  return n;
}

void Simulation::step() {
  const double dt = clock.dt();
  const double t1 = clock.time() + dt;
  wind.update(dt);
  const Vec3 w = wind.velocity();
  for (auto& s : vehicles) {
    Vehicle& v = *s.vehicle;
    std::vector<double> u;
    if (s.external_actuators) {
      u = s.actuator_cmd;
    } else if (v.type() == VehicleType::Multirotor) {
      u = s.mr_ctrl.update(static_cast<const Multirotor&>(v), s.mode, s.input, s.setpoint, dt);
    } else {
      u = s.fw_ctrl.update(static_cast<const FixedWing&>(v), s.mode, s.input, s.setpoint, w, dt);
    }
    v.set_actuators(u);
    const Vec3 p0 = v.state.pos;
    const double rho = Atmosphere::density(geo.alt_m - p0.z(), weather.temperature_offset);
    const Terrain* ter = scene.terrain.get();
    if (ter) {
      v.ground_z = -ter->contact_height(p0.x(), p0.y());
      v.ground_is_water = ter->is_water(p0.x(), p0.y());
    }
    if (v.type() == VehicleType::Multirotor) update_ground_effect(static_cast<Multirotor&>(v));
    v.step(dt, w, rho);
    int hit = -1;
    if (ter && !v.crashed) {
      const Vec3& p = v.state.pos;
      const double c = ter->canopy(p.x(), p.y());
      if (c > 1.0 && -p.z() < ter->contact_height(p.x(), p.y()) + c - 0.5) v.crash("flew into the trees");
    }
    if (!v.crashed) {
      hit = scene.sphere_collision(v.state.pos, v.contact.radius);
      if (hit >= 0) {
        const bool fatal = mode != SimMode::Racing || track.crash_on_collision;
        if (fatal) v.crash("collision with " + scene.objects[static_cast<size_t>(hit)].name);
      }
    }
    s.sensors.update(t1, dt, v.state, v.accel_world);
    auto ev = s.race.update(t1, p0, v.state.pos, v.state.vel, hit, v.crashed, v.crash_reason);
    for (auto& e : ev) {
      pending_.push_back(e);
      event_log.push_back(e);
    }
    s.last_collision = hit;
  }
  clock.tick();
  if (recording && clock.steps() % static_cast<uint64_t>(log_every_) == 0)
    for (size_t i = 0; i < vehicles.size(); ++i) recorder.record(telemetry(i));
}

TelemetryFrame Simulation::telemetry(size_t i) const {
  const VehicleSlot& s = vehicles.at(i);
  const Vehicle& v = *s.vehicle;
  TelemetryFrame f;
  f.t = clock.time();
  f.vehicle = static_cast<int>(i);
  f.pos = v.state.pos;
  f.vel = v.state.vel;
  f.acc = v.accel_world;
  f.q = v.state.q;
  f.euler = euler_from_quat(v.state.q);
  f.omega = v.state.omega;
  const AirData a = air_data(v.state, wind.velocity());
  f.airspeed = a.airspeed;
  f.alpha = a.alpha;
  f.beta = a.beta;
  for (double w : v.rotor_speeds()) f.rotor_rpm.push_back(w * 60.0 / (2.0 * kPi));
  f.actuators = v.actuators();
  f.battery_v = v.battery.voltage();
  f.battery_soc = v.battery.soc();
  f.battery_a = v.battery.current();
  f.wind = wind.velocity();
  f.agl = height_above_ground(v.state.pos);
  f.imu_accel = s.sensors.imu.accel;
  f.imu_gyro = s.sensors.imu.gyro;
  f.gps_lat = s.sensors.gps.lat;
  f.gps_lon = s.sensors.gps.lon;
  f.gps_alt = s.sensors.gps.alt;
  f.baro_alt = s.sensors.baro.altitude;
  const RaceStats& r = s.race.stats();
  f.lap = r.laps_completed;
  f.next_gate = r.next_gate;
  f.gates_passed = r.gates_passed;
  f.lap_time = r.current_lap_time(f.t);
  f.race_time = r.race_time(f.t);
  f.crashed = v.crashed;
  f.on_ground = v.on_ground;
  f.mode = s.external_actuators ? "external" : to_string(s.mode);
  return f;
}

void Simulation::update_ground_effect(Multirotor& m) const {
  if (!m.params().ground_effect.enabled) return;
  const auto& rotors = m.params().rotors;
  const double range = m.ground_effect_range();
  std::vector<double> z(rotors.size(), std::numeric_limits<double>::infinity());
  for (size_t i = 0; i < rotors.size(); ++i) {
    const Vec3 hub = m.state.pos + m.state.q * rotors[i].position;
    RayHit h;   // straight down: terrain, water, the ground plane, pads and any box below the rotor
    if (scene.raycast(hub, Vec3(0.0, 0.0, 1.0), range, h)) z[i] = h.t;
  }
  m.set_rotor_clearance(z);
}

void Simulation::render_camera(size_t i, CameraImage& out) const {
  render_camera(i, vehicles.at(i).spec.sensors.camera, out);
}

void Simulation::render_camera(size_t i, const CameraSpec& cam, CameraImage& out) const {
  const Vehicle& v = *vehicles.at(i).vehicle;
  aerosim::render_camera(scene, weather, v.state.pos, v.state.q, cam, out);
}

std::vector<RaceEvent> Simulation::drain_events() {
  std::vector<RaceEvent> e;
  e.swap(pending_);
  return e;
}

}  // namespace aerosim
