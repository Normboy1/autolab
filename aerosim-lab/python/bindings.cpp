// Python interface to the shared simulation engine (pybind11).
#include <pybind11/eigen.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cstring>
#include <optional>

#include "aerosim/autopilot.hpp"
#include "aerosim/mavlink_bridge.hpp"
#include "aerosim/config.hpp"
#include "aerosim/simulation.hpp"

namespace py = pybind11;
using namespace aerosim;

namespace {

py::dict frame_dict(const TelemetryFrame& f) {
  py::dict d;
  d["t"] = f.t;
  d["vehicle"] = f.vehicle;
  d["position"] = f.pos;
  d["velocity"] = f.vel;
  d["acceleration"] = f.acc;
  d["quaternion"] = std::vector<double>{f.q.w(), f.q.x(), f.q.y(), f.q.z()};
  d["euler"] = f.euler;
  d["omega"] = f.omega;
  d["altitude"] = f.altitude();
  d["heading_deg"] = f.heading_deg();
  d["airspeed"] = f.airspeed;
  d["alpha"] = f.alpha;
  d["beta"] = f.beta;
  d["rotor_rpm"] = f.rotor_rpm;
  d["actuators"] = f.actuators;
  d["battery_v"] = f.battery_v;
  d["battery_soc"] = f.battery_soc;
  d["battery_a"] = f.battery_a;
  d["wind"] = f.wind;
  d["imu_accel"] = f.imu_accel;
  d["imu_gyro"] = f.imu_gyro;
  d["gps"] = py::make_tuple(f.gps_lat, f.gps_lon, f.gps_alt);
  d["baro_alt"] = f.baro_alt;
  d["agl"] = f.agl;
  d["lap"] = f.lap;
  d["next_gate"] = f.next_gate;
  d["gates_passed"] = f.gates_passed;
  d["lap_time"] = f.lap_time;
  d["race_time"] = f.race_time;
  d["crashed"] = f.crashed;
  d["on_ground"] = f.on_ground;
  d["mode"] = f.mode;
  return d;
}

py::dict stats_dict(const RaceStats& s, double now) {
  py::dict d;
  d["started"] = s.started;
  d["finished"] = s.finished;
  d["dnf"] = s.dnf;
  d["dnf_reason"] = s.dnf_reason;
  d["next_gate"] = s.next_gate;
  d["laps_completed"] = s.laps_completed;
  d["gates_passed"] = s.gates_passed;
  d["missed_gates"] = s.missed_gates;
  d["collisions"] = s.collisions;
  d["lap_times"] = s.lap_times;
  d["best_lap"] = s.best_lap;
  d["race_time"] = s.race_time(now);
  d["current_lap_time"] = s.current_lap_time(now);
  d["distance"] = s.distance;
  d["max_speed"] = s.max_speed;
  d["avg_speed"] = s.avg_speed(now);
  d["splits"] = s.splits;
  return d;
}

void check_index(const Simulation& sim, size_t i) {
  if (i >= sim.num_vehicles()) throw py::index_error("vehicle index out of range");
}

}  // namespace

PYBIND11_MODULE(_core, m) {
  m.doc() = "AeroSim Lab core simulation engine";
  m.def("data_dir", &data_dir, "Folder holding vehicles/, tracks/, arenas/, scenarios/");
  m.def("track_json", [](const std::string& path) { return track_to_json(load_track_file(path)); });

  py::class_<Simulation>(m, "Simulation")
      .def(py::init<double, uint64_t>(), py::arg("physics_rate") = 500.0, py::arg("seed") = 1)
      .def("load_scenario",
           [](Simulation& s, const std::string& path) {
             std::string err;
             if (!s.load_scenario_file(resolve_path(path, ""), &err)) throw std::runtime_error(err);
           }, py::arg("path"), "Load a scenario JSON file (relative paths resolve against the data folder).")
      .def("load_scenario_json",
           [](Simulation& s, const std::string& text, const std::string& base) {
             std::string err;
             if (!s.load_scenario_json(text, base.empty() ? data_dir() : base, &err)) throw std::runtime_error(err);
           }, py::arg("json"), py::arg("base_dir") = "")
      .def("step", [](Simulation& s, int n) { py::gil_scoped_release r; s.step(n); }, py::arg("n") = 1,
           "Advance n fixed physics steps (ignores pause; use for lock-step experiments).")
      .def("advance", &Simulation::advance, py::arg("wall_dt"), "Real-time driving through the clock (pause / time scale).")
      .def("reset", &Simulation::reset)
      .def_property_readonly("time", &Simulation::time)
      .def_property_readonly("dt", [](const Simulation& s) { return s.clock.dt(); })
      .def_property_readonly("name", [](const Simulation& s) { return s.name; })
      .def_property_readonly("mode", [](const Simulation& s) { return std::string(to_string(s.mode)); })
      .def("pause", [](Simulation& s) { s.clock.pause(); })
      .def("resume", [](Simulation& s) { s.clock.resume(); })
      .def_property("time_scale", [](const Simulation& s) { return s.clock.time_scale(); },
                    [](Simulation& s, double v) { s.clock.set_time_scale(v); })
      .def_property("recording", [](const Simulation& s) { return s.recording; },
                    [](Simulation& s, bool v) { s.recording = v; })
      .def_property_readonly("num_vehicles", &Simulation::num_vehicles)
      .def("vehicle_name", [](const Simulation& s, size_t i) { check_index(s, i); return s.slot(i).vehicle->name; })
      .def("teleport",
           [](Simulation& s, size_t i, const std::vector<double>& p, double yaw) {
             check_index(s, i);
             if (p.size() != 3) throw py::value_error("position is [north, east, down]");
             Vehicle& v = *s.slot(i).vehicle;
             v.state.pos = Vec3(p[0], p[1], p[2]);
             v.state.vel.setZero();
             v.state.omega.setZero();
             v.state.q = quat_from_euler(0.0, 0.0, yaw);
             v.on_ground = false;
           }, py::arg("vehicle"), py::arg("position"), py::arg("yaw") = 0.0,
           "Move a vehicle (at rest, level) to an NED position, e.g. for camera shots or episode resets.")
      .def("vehicle_type", [](const Simulation& s, size_t i) { check_index(s, i); return std::string(to_string(s.slot(i).vehicle->type())); })
      // ------------------------------------------------------------- control
      .def("set_input",
           [](Simulation& s, size_t i, double throttle, double roll, double pitch, double yaw) {
             check_index(s, i);
             s.slot(i).input = PilotInput{throttle, roll, pitch, yaw};
           }, py::arg("vehicle"), py::arg("throttle"), py::arg("roll") = 0.0, py::arg("pitch") = 0.0, py::arg("yaw") = 0.0,
           "Pilot sticks: throttle 0..1, roll/pitch/yaw -1..1 (mode-2, pitch positive = nose up).")
      .def("set_mode",
           [](Simulation& s, size_t i, const std::string& mode) {
             check_index(s, i);
             s.slot(i).mode = flight_mode_from_string(mode);
             s.slot(i).external_actuators = false;
           }, py::arg("vehicle"), py::arg("mode"),
           "rate | angle | althold | velocity | position | ctbr | attitude_thrust (multirotor); manual | stabilized | autopilot (fixed wing)")
      .def("set_setpoint",
           [](Simulation& s, size_t i, py::object position, py::object velocity, py::object yaw, py::object altitude,
              py::object airspeed, py::object heading, py::object body_rates, py::object thrust, py::object attitude) {
             check_index(s, i);
             Setpoint& sp = s.slot(i).setpoint;
             auto vec = [](py::object o) {
               const auto v = o.cast<std::vector<double>>();
               if (v.size() != 3) throw py::value_error("expected 3 values (north, east, down)");
               return Vec3(v[0], v[1], v[2]);
             };
             if (!position.is_none()) sp.position = vec(position);
             if (!velocity.is_none()) sp.velocity = vec(velocity);
             if (!yaw.is_none()) sp.yaw = yaw.cast<double>();
             if (!altitude.is_none()) sp.altitude = altitude.cast<double>();
             if (!airspeed.is_none()) sp.airspeed = airspeed.cast<double>();
             if (!heading.is_none()) sp.heading = heading.cast<double>();
             if (!body_rates.is_none()) sp.body_rates = vec(body_rates);
             if (!thrust.is_none()) sp.thrust = thrust.cast<double>();
             if (!attitude.is_none()) {
               const auto q = attitude.cast<std::vector<double>>();
               if (q.size() != 4) throw py::value_error("attitude is a quaternion [w, x, y, z]");
               sp.attitude = Quat(q[0], q[1], q[2], q[3]).normalized();
             }
           }, py::arg("vehicle"), py::arg("position") = py::none(), py::arg("velocity") = py::none(),
           py::arg("yaw") = py::none(), py::arg("altitude") = py::none(), py::arg("airspeed") = py::none(),
           py::arg("heading") = py::none(), py::arg("body_rates") = py::none(), py::arg("thrust") = py::none(),
           py::arg("attitude") = py::none(),
           "Setpoints for the current mode. ctbr: body_rates (rad/s, FRD) + thrust (0..1 of max); "
           "attitude_thrust: attitude [w, x, y, z] + thrust.")
      .def("set_actuators",
           [](Simulation& s, size_t i, const std::vector<double>& u) {
             check_index(s, i);
             s.slot(i).external_actuators = true;
             s.slot(i).actuator_cmd = u;
             s.slot(i).actuator_cmd.resize(s.slot(i).vehicle->num_actuators(), 0.0);
           }, py::arg("vehicle"), py::arg("commands"),
           "Drive actuators directly (motor commands 0..1, or [throttle, aileron, elevator, rudder]); bypasses the controller.")
      .def("set_ground_effect",
           [](Simulation& s, size_t i, std::optional<bool> enabled, std::optional<std::string> model,
              std::optional<double> body_coeff) {
             check_index(s, i);
             auto* mr = dynamic_cast<Multirotor*>(s.slot(i).vehicle.get());
             if (!mr) throw py::value_error("ground effect applies to multirotors");
             GroundEffectParams g = mr->ground_effect();
             if (enabled) g.enabled = *enabled;
             if (model) g.model = *model;
             if (body_coeff) g.body_coeff = *body_coeff;
             g.ratio(1.0, 0.1, mr->params().rotors, 0);      // throws on an unknown model
             mr->ground_effect() = g;
             if (!g.enabled) mr->set_rotor_clearance({});
           }, py::arg("vehicle"), py::arg("enabled") = py::none(), py::arg("model") = py::none(),
           py::arg("body_coeff") = py::none(),
           "Rotor ground effect on or off, and its model: 'cheeseman_bennett' or 'sanchez_cuevas'.")
      .def("ground_effect",
           [](const Simulation& s, size_t i) {
             check_index(s, i);
             const auto* mr = dynamic_cast<const Multirotor*>(s.slot(i).vehicle.get());
             py::dict d;
             if (!mr) return d;
             const auto& g = mr->params().ground_effect;
             d["enabled"] = g.enabled; d["model"] = g.model; d["body_coeff"] = g.body_coeff;
             d["clearance"] = mr->rotor_clearance(); d["ratio"] = mr->ground_effect_ratios();
             d["rotor_radius"] = 0.5 * mr->params().prop_diameter;
             d["gear_height"] = g.gear_height >= 0.0 ? g.gear_height : 0.5 * mr->params().prop_diameter;
             return d;
           }, py::arg("vehicle") = 0,
           "Ground-effect state: measured clear height under each rotor (m), the landing-gear height added to it, "
           "thrust ratio T_IGE/T_OGE and model.")
      .def("set_mass_delta", [](Simulation& s, size_t i, double dm) { check_index(s, i); s.slot(i).vehicle->set_mass_delta(dm); })
      .def("set_motor_efficiency",
           [](Simulation& s, size_t i, size_t motor, double eff) {
             check_index(s, i);
             auto* mr = dynamic_cast<Multirotor*>(s.slot(i).vehicle.get());
             if (!mr || motor >= mr->num_actuators()) throw py::index_error("no such motor");
             mr->motor(motor).efficiency = eff;
           }, "Fault injection: scale one rotor's thrust (0 = failed).")
      // ------------------------------------------------------------- environment
      .def("set_weather",
           [](Simulation& s, const std::string& preset, py::object wind, py::object turbulence, py::object visibility_m,
              py::object time_of_day_h) {
             Weather w = Weather::preset(preset);
             if (!wind.is_none()) {
               const auto v = wind.cast<std::vector<double>>();
               if (v.size() != 3) throw py::value_error("wind needs 3 values (north, east, down)");
               w.wind = Vec3(v[0], v[1], v[2]);
             }
             if (!turbulence.is_none()) w.turbulence = turbulence.cast<double>();
             if (!visibility_m.is_none()) w.visibility_m = visibility_m.cast<double>();
             if (!time_of_day_h.is_none()) w.time_of_day_h = time_of_day_h.cast<double>();
             s.set_weather(w);
           }, py::arg("preset") = "clear", py::arg("wind") = py::none(), py::arg("turbulence") = py::none(),
           py::arg("visibility_m") = py::none(), py::arg("time_of_day_h") = py::none())
      .def_property_readonly("weather", [](const Simulation& s) {
        py::dict d;
        d["name"] = s.weather.name;
        d["wind"] = s.weather.wind;
        d["turbulence"] = s.weather.turbulence;
        d["visibility_m"] = s.weather.visibility_m;
        d["time_of_day_h"] = s.weather.time_of_day_h;
        d["indoor"] = s.weather.indoor;
        return d;
      })
      .def("scene_objects", [](const Simulation& s) {
        py::list out;
        for (const auto& o : s.scene.objects) {
          py::dict d;
          d["id"] = o.id; d["name"] = o.name; d["group"] = o.group; d["kind"] = o.kind;
          d["center"] = o.center; d["size"] = Vec3(2.0 * o.half_extents);
          d["quaternion"] = std::vector<double>{o.q.w(), o.q.x(), o.q.y(), o.q.z()};
          d["color"] = o.color; d["emissive"] = o.emissive; d["collidable"] = o.collidable;
          out.append(d);
        }
        return out;
      })
      .def("gates", [](const Simulation& s) {
        py::list out;
        for (const auto& g : s.track.gates) {
          py::dict d;
          d["name"] = g.name; d["center"] = g.center; d["yaw"] = g.yaw; d["pitch"] = g.pitch; d["roll"] = g.roll;
          d["width"] = g.width; d["height"] = g.height; d["light_color"] = g.light_color;
          out.append(d);
        }
        return out;
      })
      .def("load_track",
           [](Simulation& s, const std::string& path) { s.set_track(load_track_file(resolve_path(path, ""))); s.reset(); })
      .def("load_track_json",
           [](Simulation& s, const std::string& text, bool move_start) {
             s.set_track(parse_track_json(text));
             if (move_start)
               for (auto& v : s.vehicles) {
                 v.spec.position = s.track.start_position;
                 v.spec.yaw = s.track.start_yaw;
                 v.spec.airborne = false;
               }
             s.reset();
           }, py::arg("track_json"), py::arg("move_start") = true,
           "Replace the track with one given as JSON text (e.g. a generated course); vehicles move to its start.")
      .def("move_gate",
           [](Simulation& s, size_t g, const std::vector<double>& c, double yaw) {
             if (c.size() != 3) throw py::value_error("center needs 3 values");
             const Vec3 center(c[0], c[1], c[2]);
             if (g >= s.track.gates.size()) throw py::index_error("no such gate");
             TrackSpec t = s.track;
             t.gates[g].center = center;
             t.gates[g].yaw = yaw;
             s.set_track(t);
           }, py::arg("gate"), py::arg("center"), py::arg("yaw"))
      .def("track_json", [](const Simulation& s) { return track_to_json(s.track); })
      // ------------------------------------------------------------- observation
      .def("state", [](const Simulation& s, size_t i) { check_index(s, i); return frame_dict(s.telemetry(i)); },
           py::arg("vehicle") = 0)
      .def("race_stats", [](const Simulation& s, size_t i) { check_index(s, i); return stats_dict(s.slot(i).race.stats(), s.time()); },
           py::arg("vehicle") = 0)
      .def("events", [](Simulation& s) {
        py::list out;
        for (const auto& e : s.drain_events()) {
          py::dict d;
          d["t"] = e.t; d["type"] = to_string(e.type); d["gate"] = e.gate; d["lap"] = e.lap; d["value"] = e.value; d["text"] = e.text;
          out.append(d);
        }
        return out;
      }, "Race events since the last call.")
      .def("camera",
           [](const Simulation& s, size_t i, std::optional<int> width, std::optional<int> height, std::optional<double> hfov_deg,
              std::optional<double> max_depth, std::optional<double> uptilt_deg, bool cinematic) {
             check_index(s, i);
             CameraSpec cam = s.slot(i).spec.sensors.camera;
             cam.cinematic = cinematic;
             if (width) cam.width = *width;
             if (height) cam.height = *height;
             if (hfov_deg) cam.hfov_deg = *hfov_deg;
             if (max_depth) cam.max_depth = *max_depth;
             if (uptilt_deg) cam.uptilt_deg = *uptilt_deg;
             CameraImage img;
             {
               py::gil_scoped_release r;
               s.render_camera(i, cam, img);
             }
             const auto h = static_cast<py::ssize_t>(img.height), w = static_cast<py::ssize_t>(img.width);
             py::array_t<uint8_t> rgb({h, w, static_cast<py::ssize_t>(3)});
             py::array_t<float> depth({h, w});
             py::array_t<int32_t> seg({h, w});
             std::memcpy(rgb.mutable_data(), img.rgb.data(), img.rgb.size());
             std::memcpy(depth.mutable_data(), img.depth.data(), img.depth.size() * sizeof(float));
             for (size_t k = 0; k < img.object_id.size(); ++k) seg.mutable_data()[k] = img.object_id[k];
             py::dict d;
             d["rgb"] = rgb; d["depth"] = depth; d["segmentation"] = seg;
             return d;
           }, py::arg("vehicle") = 0, py::arg("width") = py::none(), py::arg("height") = py::none(),
           py::arg("hfov_deg") = py::none(), py::arg("max_depth") = py::none(), py::arg("uptilt_deg") = py::none(), py::arg("cinematic") = false,
           "Render the onboard RGB / depth / segmentation camera (CPU, headless). Segmentation: object id, "
           "-1 ground, -2 sky, -3 trees, -4 water.")
      .def("render_view",
           [](const Simulation& s, const std::vector<double>& position, const std::vector<double>& quaternion, int width,
              int height, double hfov_deg, double uptilt_deg, double max_depth, const std::vector<double>& mount, bool cinematic) {
             if (position.size() != 3 || quaternion.size() != 4 || mount.size() != 3)
               throw py::value_error("position [n, e, d], quaternion [w, x, y, z], mount [x, y, z]");
             CameraSpec cam;
             cam.cinematic = cinematic;
             cam.width = width; cam.height = height; cam.hfov_deg = hfov_deg; cam.uptilt_deg = uptilt_deg;
             cam.max_depth = max_depth; cam.mount_position = Vec3(mount[0], mount[1], mount[2]);
             const Vec3 p(position[0], position[1], position[2]);
             const Quat q = Quat(quaternion[0], quaternion[1], quaternion[2], quaternion[3]).normalized();
             CameraImage img;
             {
               py::gil_scoped_release r;
               render_camera(s.scene, s.weather, p, q, cam, img);
             }
             const auto h = static_cast<py::ssize_t>(img.height), w = static_cast<py::ssize_t>(img.width);
             py::array_t<uint8_t> rgb({h, w, static_cast<py::ssize_t>(3)});
             py::array_t<float> depth({h, w});
             py::array_t<int32_t> seg({h, w});
             std::memcpy(rgb.mutable_data(), img.rgb.data(), img.rgb.size());
             std::memcpy(depth.mutable_data(), img.depth.data(), img.depth.size() * sizeof(float));
             for (size_t k = 0; k < img.object_id.size(); ++k) seg.mutable_data()[k] = img.object_id[k];
             py::dict d;
             d["rgb"] = rgb; d["depth"] = depth; d["segmentation"] = seg;
             return d;
           }, py::arg("position"), py::arg("quaternion"), py::arg("width") = 320, py::arg("height") = 240,
           py::arg("hfov_deg") = 90.0, py::arg("uptilt_deg") = 0.0, py::arg("max_depth") = 100.0,
           py::arg("mount") = std::vector<double>{0.0, 0.0, 0.0}, py::arg("cinematic") = false,
           "Render the CPU camera from any body pose (for vehicles simulated outside the core, e.g. ground robots).")
      .def("raycast",
           [](const Simulation& s, py::array_t<double, py::array::c_style | py::array::forcecast> origins,
              py::array_t<double, py::array::c_style | py::array::forcecast> dirs, double max_range) {
             if (origins.ndim() != 2 || origins.shape(1) != 3 || dirs.ndim() != 2 || dirs.shape(1) != 3 ||
                 dirs.shape(0) != origins.shape(0))
               throw py::value_error("origins and dirs are N x 3 arrays of the same length");
             const auto n = origins.shape(0);
             py::array_t<double> dist(std::vector<py::ssize_t>{n});
             py::array_t<int32_t> ids(std::vector<py::ssize_t>{n});
             const double* o = origins.data();
             const double* d = dirs.data();
             double* out = dist.mutable_data();
             int32_t* oid = ids.mutable_data();
             {
               py::gil_scoped_release r;
               for (py::ssize_t k = 0; k < n; ++k) {
                 Vec3 dir(d[3 * k], d[3 * k + 1], d[3 * k + 2]);
                 const double len = dir.norm();
                 RayHit h;
                 if (len > 0 && s.scene.raycast(Vec3(o[3 * k], o[3 * k + 1], o[3 * k + 2]), dir / len, max_range, h)) {
                   out[k] = h.t;
                   oid[k] = h.object;
                 } else {
                   out[k] = max_range;
                   oid[k] = -2;
                 }
               }
             }
             return py::make_tuple(dist, ids);
           }, py::arg("origins"), py::arg("dirs"), py::arg("max_range") = 30.0,
           "Cast rays against the scene and terrain (lidar, rangefinders). Returns (distances, object ids); "
           "misses read max_range and id -2.")
      .def("add_object",
           [](Simulation& s, const std::string& name, const std::vector<double>& position, const std::vector<double>& size,
              double yaw, const std::vector<double>& color, double emissive, bool collidable, const std::string& kind,
              const std::string& group) {
             if (position.size() != 3 || size.size() != 3 || color.size() != 3)
               throw py::value_error("position, size and color need 3 values");
             SceneObject o;
             o.name = name; o.group = group; o.kind = kind;
             o.center = Vec3(position[0], position[1], position[2]);
             o.half_extents = 0.5 * Vec3(size[0], size[1], size[2]);
             o.q = quat_from_euler(0.0, 0.0, yaw);
             o.color = Vec3(color[0], color[1], color[2]);
             o.emissive = emissive; o.collidable = collidable;
             return s.add_dynamic_object(o);
           }, py::arg("name"), py::arg("position"), py::arg("size"), py::arg("yaw") = 0.0,
           py::arg("color") = std::vector<double>{0.6, 0.6, 0.6}, py::arg("emissive") = 0.0, py::arg("collidable") = true,
           py::arg("kind") = "box", py::arg("group") = "dynamic",
           "Add a box the caller moves (traffic, people, signals). Returns a handle for set_object_pose / set_object_color.")
      .def("set_object_pose",
           [](Simulation& s, int h, const std::vector<double>& p, double yaw, double pitch, double roll) {
             if (p.size() != 3) throw py::value_error("position needs 3 values");
             if (!s.set_dynamic_pose(h, Vec3(p[0], p[1], p[2]), quat_from_euler(roll, pitch, yaw))) throw py::index_error("no such object handle");
           }, py::arg("handle"), py::arg("position"), py::arg("yaw") = 0.0, py::arg("pitch") = 0.0, py::arg("roll") = 0.0)
      .def("set_object_poses",
           [](Simulation& s, py::array_t<int32_t, py::array::c_style | py::array::forcecast> handles,
              py::array_t<double, py::array::c_style | py::array::forcecast> positions,
              py::array_t<double, py::array::c_style | py::array::forcecast> yaws) {
             const auto n = handles.shape(0);
             if (positions.ndim() != 2 || positions.shape(0) != n || positions.shape(1) != 3 || yaws.shape(0) != n)
               throw py::value_error("handles (N), positions (N x 3) and yaws (N)");
             const int32_t* hh = handles.data(); const double* pp = positions.data(); const double* yy = yaws.data();
             for (py::ssize_t k = 0; k < n; ++k)
               if (!s.set_dynamic_pose(hh[k], Vec3(pp[3 * k], pp[3 * k + 1], pp[3 * k + 2]), quat_from_euler(0.0, 0.0, yy[k])))
                 throw py::index_error("no such object handle");
           }, py::arg("handles"), py::arg("positions"), py::arg("yaws"), "Move many dynamic objects at once.")
      .def("set_object_color",
           [](Simulation& s, int h, const std::vector<double>& c, double emissive) {
             if (c.size() != 3) throw py::value_error("color needs 3 values");
             if (!s.set_dynamic_color(h, Vec3(c[0], c[1], c[2]), emissive)) throw py::index_error("no such object handle");
           }, py::arg("handle"), py::arg("color"), py::arg("emissive") = 0.0)
      .def("clear_dynamic_objects", &Simulation::clear_dynamic_objects)
      .def("dynamic_object_id", &Simulation::dynamic_object_id, py::arg("handle"),
           "Scene object id (as in segmentation and raycast) of a dynamic object handle.")
      .def("paint_at",
           [](const Simulation& s, double n, double e) {
             const int p = s.scene.paint_at(n, e);
             return p < 0 ? -1 : s.scene.paints[static_cast<size_t>(p)].kind;
           }, py::arg("north"), py::arg("east"), "Kind of the top ground paint at a point, or -1.")
      .def("paint_count", [](const Simulation& s) { return s.scene.paints.size(); })
      .def("sphere_collision",
           [](const Simulation& s, const std::vector<double>& c, double r) {
             if (c.size() != 3) throw py::value_error("center is [n, e, d]");
             return s.scene.sphere_collision(Vec3(c[0], c[1], c[2]), r);
           }, py::arg("center"), py::arg("radius"),
           "Id of a collidable scene object touching the sphere, or -1.")
      // ------------------------------------------------------------- open-world terrain
      .def_property_readonly("has_terrain", [](const Simulation& s) { return s.terrain() != nullptr; })
      .def("terrain_info", [](const Simulation& s) -> py::object {
        const Terrain* t = s.terrain();
        if (!t) return py::none();
        py::dict d;
        d["size"] = t->params().size;
        d["resolution"] = t->resolution();
        d["samples"] = t->samples();
        d["min_height"] = t->min_height();
        d["max_height"] = t->max_height();
        d["water_level"] = t->params().water_level;
        py::dict flats;
        for (const auto& f : t->params().flats) flats[py::str(f.name)] = t->flat_height(f.name);
        d["sites"] = flats;
        py::list names;
        for (int k = 0; k < static_cast<int>(Surface::Count); ++k) names.append(to_string(static_cast<Surface>(k)));
        d["surface_names"] = names;
        return d;
      }, "Terrain size, height range, site heights and surface names (None on flat worlds).")
      .def("terrain_height",
           [](const Simulation& s, double n, double e, const std::string& kind) {
             const Terrain* t = s.terrain();
             if (!t) return 0.0;
             if (kind == "ground") return t->ground_height(n, e);
             if (kind == "contact") return t->contact_height(n, e);
             if (kind == "surface") return t->surface_height(n, e);
             throw py::value_error("kind is 'surface' (incl. trees and water), 'contact' or 'ground'");
           }, py::arg("north"), py::arg("east"), py::arg("kind") = "surface",
           "Height above the datum (m) of the terrain at a point.")
      .def("terrain_surface", [](const Simulation& s, double n, double e) {
        return s.terrain() ? std::string(to_string(s.terrain()->surface(n, e))) : std::string("grass");
      }, py::arg("north"), py::arg("east"))
      .def("terrain_grid", [](const Simulation& s, int step) -> py::object {
        const Terrain* t = s.terrain();
        if (!t) return py::none();
        step = std::max(1, step);
        const int m = (t->samples() - 1) / step + 1;
        const std::vector<py::ssize_t> s1{m}, s2{m, m};
        py::array_t<double> north(s1), east(s1), ground(s2), canopy(s2);
        py::array_t<int32_t> surf(s2), variant(s2);
        for (int a = 0; a < m; ++a) {
          north.mutable_data()[a] = t->grid_point(a * step, 0).x();
          east.mutable_data()[a] = t->grid_point(0, a * step).y();
          for (int b = 0; b < m; ++b) {
            const size_t k = static_cast<size_t>(a) * static_cast<size_t>(m) + static_cast<size_t>(b);
            ground.mutable_data()[k] = t->grid_ground(a * step, b * step);
            canopy.mutable_data()[k] = t->grid_canopy(a * step, b * step);
            surf.mutable_data()[k] = static_cast<int32_t>(t->grid_surface(a * step, b * step));
            variant.mutable_data()[k] = t->grid_variant(a * step, b * step);
          }
        }
        py::dict d;
        d["north"] = north; d["east"] = east; d["ground"] = ground; d["canopy"] = canopy;
        d["surface"] = surf; d["variant"] = variant; d["water_level"] = t->params().water_level;
        return d;
      }, py::arg("step") = 1, "Terrain grid as numpy arrays (rows = north, columns = east).")
      .def("height_above_ground", [](const Simulation& s, size_t i) {
        check_index(s, i);
        return s.height_above_ground(s.slot(i).vehicle->state.pos);
      }, py::arg("vehicle") = 0)
      .def("mission", [](const Simulation& s, size_t i) {
        check_index(s, i);
        const VehicleSpec& sp = s.slot(i).spec;
        py::dict d;
        py::list w;
        for (const auto& p : sp.mission) w.append(py::make_tuple(p.x(), p.y(), p.z()));
        d["waypoints"] = w; d["speed"] = sp.mission_speed; d["loop"] = sp.mission_loop; d["min_agl"] = sp.mission_min_agl;
        return d;
      }, py::arg("vehicle") = 0, "The vehicle's scenario mission (NED waypoints).")
      // ------------------------------------------------------------- recording
      .def("telemetry_arrays", [](const Simulation& s, int vehicle) {
        const auto fr = s.recorder.vehicle(vehicle);
        const auto n = static_cast<py::ssize_t>(fr.size());
        const std::vector<py::ssize_t> s1{n}, s3{n, 3};
        py::array_t<double> t(s1), pos(s3), vel(s3), eul(s3), omega(s3), air(s1), batt(s1);
        auto T = t.mutable_unchecked<1>(); auto P = pos.mutable_unchecked<2>(); auto V = vel.mutable_unchecked<2>();
        auto E = eul.mutable_unchecked<2>(); auto W = omega.mutable_unchecked<2>(); auto A = air.mutable_unchecked<1>();
        auto B = batt.mutable_unchecked<1>();
        py::list rpm;
        for (py::ssize_t k = 0; k < n; ++k) {
          const auto& f = fr[static_cast<size_t>(k)];
          T(k) = f.t; A(k) = f.airspeed; B(k) = f.battery_v;
          for (py::ssize_t a = 0; a < 3; ++a) {
            P(k, a) = f.pos[a]; V(k, a) = f.vel[a]; E(k, a) = f.euler[a]; W(k, a) = f.omega[a];
          }
          rpm.append(f.rotor_rpm);
        }
        py::dict d;
        d["t"] = t; d["position"] = pos; d["velocity"] = vel; d["euler"] = eul; d["omega"] = omega;
        d["airspeed"] = air; d["battery_v"] = batt; d["rotor_rpm"] = rpm;
        return d;
      }, py::arg("vehicle") = 0)
      .def("save_telemetry",
           [](const Simulation& s, const std::string& path) {
             const bool ok = path.size() > 4 && path.substr(path.size() - 4) == ".csv" ? s.recorder.write_csv(path)
                                                                                       : s.recorder.write_jsonl(path);
             if (!ok) throw std::runtime_error("cannot write " + path);
           })
      .def("replay_sample",
           [](const Simulation& s, int vehicle, double t) { return frame_dict(s.recorder.sample(vehicle, t)); });

  m.def("surface_color", [](int surface, int variant) {
    const Vec3 c = Terrain::surface_color(static_cast<Surface>(std::clamp(surface, 0, static_cast<int>(Surface::Count) - 1)),
                                          static_cast<uint8_t>(variant));
    return py::make_tuple(c.x(), c.y(), c.z());
  }, py::arg("surface"), py::arg("variant") = 0, "Display colour (linear RGB) of a terrain surface index.");

  py::class_<GatePilot>(m, "GatePilot", "Reference gate-following autopilot (known gate positions).")
      .def(py::init([](double cruise, double gate, double approach) {
             GatePilotParams p;
             p.cruise_speed = cruise; p.gate_speed = gate; p.approach = approach;
             return GatePilot(p);
           }), py::arg("cruise_speed") = 6.0, py::arg("gate_speed") = 4.0, py::arg("approach") = 3.0)
      .def("update", &GatePilot::update, py::arg("sim"), py::arg("vehicle") = 0);

  py::class_<WaypointPilot>(m, "WaypointPilot",
                            "Waypoint missions: fixed-wing course/altitude/airspeed guidance or multirotor velocity "
                            "guidance, with optional terrain following (min_agl).")
      .def(py::init([](const std::vector<std::vector<double>>& wps, double airspeed, double speed, bool loop, double min_agl) {
             WaypointPilot w;
             for (const auto& p : wps) {
               if (p.size() != 3) throw py::value_error("waypoints are [north, east, down]");
               w.waypoints.emplace_back(p[0], p[1], p[2]);
             }
             w.airspeed = airspeed;
             w.speed = speed;
             w.loop = loop;
             w.min_agl = min_agl;
             return w;
           }), py::arg("waypoints"), py::arg("airspeed") = 25.0, py::arg("speed") = 8.0, py::arg("loop") = true,
           py::arg("min_agl") = 0.0)
      .def_static("from_mission", &WaypointPilot::from_mission, py::arg("sim"), py::arg("vehicle") = 0,
                  "Pilot for the mission written in the vehicle's scenario.")
      .def("update", &WaypointPilot::update, py::arg("sim"), py::arg("vehicle") = 0)
      .def_readonly("current", &WaypointPilot::current)
      .def_readonly("finished", &WaypointPilot::finished)
      .def_readonly("commanded_altitude", &WaypointPilot::commanded_altitude);

  py::class_<Px4SitlBridge>(m, "Px4Bridge",
                            "PX4 SITL link (simulator_mavlink, lockstep). PX4 connects to this TCP port; "
                            "each step() sends HIL_SENSOR/HIL_GPS/HIL_STATE_QUATERNION, waits for "
                            "HIL_ACTUATOR_CONTROLS and advances the physics one lockstep period.")
      .def(py::init([](uint16_t port, size_t vehicle, bool lockstep, double sensor_rate_hz, int timeout_ms,
                       std::vector<int> channel_map) {
             Px4BridgeConfig c;
             c.channel_map = std::move(channel_map);
             c.port = port;
             c.vehicle = vehicle;
             c.lockstep = lockstep;
             c.sensor_rate_hz = sensor_rate_hz;
             c.timeout_ms = timeout_ms;
             auto b = std::make_unique<Px4SitlBridge>();
             if (!b->start(c)) throw std::runtime_error("cannot listen on TCP port " + std::to_string(port));
             return b;
           }),
           py::arg("port") = 4560, py::arg("vehicle") = 0, py::arg("lockstep") = true, py::arg("sensor_rate_hz") = 250.0,
           py::arg("timeout_ms") = 1000, py::arg("channel_map") = std::vector<int>{})
      .def("wait", &Px4SitlBridge::wait_for_px4, py::arg("timeout_ms") = -1, py::call_guard<py::gil_scoped_release>(),
           "Wait for PX4 to connect; returns True once it has.")
      .def("step", &Px4SitlBridge::step, py::arg("sim"), py::call_guard<py::gil_scoped_release>(),
           "One lockstep period; returns False if PX4 disconnected.")
      .def("stop", &Px4SitlBridge::stop)
      .def_property_readonly("port", &Px4SitlBridge::port)
      .def_property_readonly("connected", &Px4SitlBridge::connected)
      .def_readonly("armed", &Px4SitlBridge::armed)
      .def_readonly("sensors_sent", &Px4SitlBridge::sensors_sent)
      .def_readonly("controls_received", &Px4SitlBridge::controls_received)
      .def_readonly("lockstep_timeouts", &Px4SitlBridge::lockstep_timeouts)
      .def_property_readonly("last_controls", [](const Px4SitlBridge& b) {
        return std::vector<float>(std::begin(b.last_controls), std::end(b.last_controls));
      });

  py::class_<GcsBridge>(m, "GcsLink",
                        "Ground-station link over UDP (QGroundControl, MAVSDK, pymavlink). System id = vehicle index + 1.")
      .def(py::init([](const std::string& remote, uint16_t local_port, double rate_hz) {
             GcsConfig c;
             const auto colon = remote.rfind(':');
             c.remote_host = colon == std::string::npos ? remote : remote.substr(0, colon);
             if (colon != std::string::npos) c.remote_port = static_cast<uint16_t>(std::stoi(remote.substr(colon + 1)));
             c.local_port = local_port;
             c.telemetry_rate_hz = rate_hz;
             auto b = std::make_unique<GcsBridge>();
             if (!b->start(c)) throw std::runtime_error("cannot open UDP port " + std::to_string(local_port));
             return b;
           }),
           py::arg("remote") = "127.0.0.1:14550", py::arg("local_port") = 14555, py::arg("rate_hz") = 10.0)
      .def("update", &GcsBridge::update, py::arg("sim"), "Send due telemetry and apply incoming commands.")
      .def("stop", &GcsBridge::stop)
      .def_property_readonly("local_port", &GcsBridge::local_port)
      .def_readonly("messages_sent", &GcsBridge::messages_sent)
      .def_readonly("messages_received", &GcsBridge::messages_received)
      .def_readonly("last_command", &GcsBridge::last_command);
}
