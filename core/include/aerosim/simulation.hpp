#pragma once
// The shared simulation engine.  Both application modes (general aerospace and
// drone racing), the headless runner, the Python bindings and the Unreal
// front-end drive this one class.
#include <memory>
#include <string>
#include <vector>

#include "clock.hpp"
#include "control.hpp"
#include "environment.hpp"
#include "racing.hpp"
#include "scene.hpp"
#include "sensors.hpp"
#include "telemetry.hpp"
#include "vehicle.hpp"

namespace aerosim {

enum class SimMode { General, Racing };
const char* to_string(SimMode m);

/// Everything needed to (re)create a vehicle.
struct VehicleSpec {
  std::string name = "vehicle";
  VehicleType type = VehicleType::Multirotor;
  MultirotorParams multirotor;
  FixedWingParams fixed_wing;
  SensorParams sensors;
  MultirotorGains mr_gains;
  FixedWingGains fw_gains;
  Vec3 position = Vec3::Zero();
  Vec3 velocity = Vec3::Zero();
  double yaw = 0.0;
  bool airborne = false;
  FlightMode mode = FlightMode::Angle;
  Setpoint setpoint;
  // optional mission (open-world scenarios): NED waypoints flown by WaypointPilot
  std::vector<Vec3> mission;
  double mission_speed = 0.0;       // multirotor ground speed / fixed-wing airspeed (0 = default)
  double mission_min_agl = 0.0;     // terrain following: stay at least this high above ground and trees
  bool mission_loop = true;
};

struct VehicleSlot {
  VehicleSpec spec;
  std::unique_ptr<Vehicle> vehicle;
  FlightMode mode = FlightMode::Angle;
  PilotInput input;
  Setpoint setpoint;
  MultirotorController mr_ctrl;
  FixedWingController fw_ctrl;
  SensorSuite sensors;
  RaceManager race;
  bool external_actuators = false;          // Python / external FSW drives the actuators directly
  std::vector<double> actuator_cmd;
  int last_collision = -1;
};

class Simulation {
 public:
  explicit Simulation(double physics_rate_hz = 500.0, uint64_t seed = 1);

  // --------------------------------------------------------------- setup
  /// Load a scenario JSON (file).  Returns false and fills `error` on failure (no exceptions escape).
  bool load_scenario_file(const std::string& path, std::string* error = nullptr);
  bool load_scenario_json(const std::string& json_text, const std::string& base_dir, std::string* error = nullptr);
  int add_vehicle(const VehicleSpec& spec);
  void set_track(const TrackSpec& track);
  void set_weather(const Weather& w);
  void set_environment_objects(const std::vector<SceneObject>& objects);   // static world (arena, airfield)
  /// Open-world ground (nullptr = flat ground plane at z = 0).
  void set_terrain(std::shared_ptr<const Terrain> terrain);
  const Terrain* terrain() const { return scene.terrain.get(); }
  /// Height of a point above the ground / trees / water below it (flat worlds: -z).
  double height_above_ground(const Vec3& pos_ned) const;
  void set_physics_rate(double hz);

  // --------------------------------------------------------------- running
  void step();
  void step(int n) { for (int i = 0; i < n; ++i) step(); }
  /// Real-time driving: run the fixed steps that `wall_dt` (scaled by the clock) covers.
  int advance(double wall_dt);
  /// Back to the initial conditions of every vehicle; clears telemetry and race state.
  void reset();
  double time() const { return clock.time(); }

  // --------------------------------------------------------------- access
  size_t num_vehicles() const { return vehicles.size(); }
  VehicleSlot& slot(size_t i) { return vehicles.at(i); }
  const VehicleSlot& slot(size_t i) const { return vehicles.at(i); }
  TelemetryFrame telemetry(size_t i) const;
  void render_camera(size_t i, CameraImage& out) const;
  /// Measure the clear height under each rotor of a multirotor for ground effect.
  void update_ground_effect(Multirotor& m) const;
  void render_camera(size_t i, const CameraSpec& cam, CameraImage& out) const;
  std::vector<RaceEvent> drain_events();
  const std::vector<SceneObject>& environment_objects() const { return env_objects_; }

  // ------------------------------------------------- objects that move (traffic, people, signals)
  /// Add an object the caller moves itself. Returns a handle that stays valid across resets and
  /// track changes (the scene id behind it may change; see dynamic_object_id).
  int add_dynamic_object(SceneObject o);
  bool set_dynamic_pose(int handle, const Vec3& center, const Quat& q);
  bool set_dynamic_color(int handle, const Vec3& color, double emissive);
  void clear_dynamic_objects();
  int dynamic_object_id(int handle) const;
  size_t dynamic_object_count() const { return dyn_objects_.size(); }

  std::string name = "untitled";
  SimMode mode = SimMode::General;
  Weather weather;
  WindField wind;
  Scene scene;
  TrackSpec track;
  GeoReference geo;
  SimClock clock;
  uint64_t seed = 1;
  double log_rate_hz = 50.0;
  bool recording = true;
  TelemetryRecorder recorder;
  std::vector<VehicleSlot> vehicles;
  std::vector<RaceEvent> event_log;
  std::string scenario_path;

 private:
  void rebuild_scene();
  void init_slot(VehicleSlot& s, size_t index);
  std::vector<SceneObject> env_objects_;
  std::vector<SceneObject> dyn_objects_;
  std::vector<int> dyn_ids_;
  std::vector<RaceEvent> pending_;
  int log_every_ = 10;
};

}  // namespace aerosim
