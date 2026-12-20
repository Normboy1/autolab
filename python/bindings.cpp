// Python interface to the shared simulation engine (pybind11).
#include <pybind11/eigen.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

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
           "rate | angle | althold | velocity | position (multirotor); manual | stabilized | autopilot (fixed wing)")
      .def("set_setpoint",
           [](Simulation& s, size_t i, py::object position, py::object velocity, py::object yaw, py::object altitude,
              py::object airspeed, py::object heading) {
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
           }, py::arg("vehicle"), py::arg("position") = py::none(), py::arg("velocity") = py::none(),
           py::arg("yaw") = py::none(), py::arg("altitude") = py::none(), py::arg("airspeed") = py::none(),
           py::arg("heading") = py::none(),
           "Velocity/position mode targets (NED) and fixed-wing autopilot targets (altitude m, airspeed m/s, heading rad).")
      .def("set_actuators",
           [](Simulation& s, size_t i, const std::vector<double>& u) {
             check_index(s, i);
             s.slot(i).external_actuators = true;
             s.slot(i).actuator_cmd = u;
             s.slot(i).actuator_cmd.resize(s.slot(i).vehicle->num_actuators(), 0.0);
           }, py::arg("vehicle"), py::arg("commands"),
           "Drive actuators directly (motor commands 0..1, or [throttle, aileron, elevator, rudder]); bypasses the controller.")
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
           [](const Simulation& s, size_t i, std::optional<int> width, std::optional<int> height, std::optional<double> hfov_deg) {
             check_index(s, i);
             CameraSpec cam = s.slot(i).spec.sensors.camera;
             if (width) cam.width = *width;
             if (height) cam.height = *height;
             if (hfov_deg) cam.hfov_deg = *hfov_deg;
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
           py::arg("hfov_deg") = py::none(), "Render the onboard RGB / depth / segmentation camera (CPU, headless).")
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

  py::class_<GatePilot>(m, "GatePilot", "Reference gate-following autopilot (known gate positions).")
      .def(py::init([](double cruise, double gate, double approach) {
             GatePilotParams p;
             p.cruise_speed = cruise; p.gate_speed = gate; p.approach = approach;
             return GatePilot(p);
           }), py::arg("cruise_speed") = 6.0, py::arg("gate_speed") = 4.0, py::arg("approach") = 3.0)
      .def("update", &GatePilot::update, py::arg("sim"), py::arg("vehicle") = 0);

  py::class_<WaypointPilot>(m, "WaypointPilot", "Fixed-wing waypoint guidance (course + altitude + airspeed).")
      .def(py::init([](const std::vector<std::vector<double>>& wps, double airspeed) {
             WaypointPilot w;
             for (const auto& p : wps) {
               if (p.size() != 3) throw py::value_error("waypoints are [north, east, down]");
               w.waypoints.emplace_back(p[0], p[1], p[2]);
             }
             w.airspeed = airspeed;
             return w;
           }), py::arg("waypoints"), py::arg("airspeed") = 25.0)
      .def("update", &WaypointPilot::update, py::arg("sim"), py::arg("vehicle") = 0)
      .def_readonly("current", &WaypointPilot::current);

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
