// aerosim-headless: run any scenario without graphics (CI, batch experiments,
// servers without a GPU).  Writes telemetry, race events, a summary and
// optional onboard-camera frames.
#include <chrono>
#include <csignal>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <string>
#include <thread>

#include "aerosim/autopilot.hpp"
#include "aerosim/config.hpp"
#include "aerosim/mavlink_bridge.hpp"

using namespace aerosim;
namespace fs = std::filesystem;

static volatile std::sig_atomic_t g_stop = 0;
static void on_sigint(int) { g_stop = 1; }

static void usage() {
  std::puts(
      "usage: aerosim-headless --scenario FILE [options]\n"
      "  --duration S        simulated seconds (default 60)\n"
      "  --autopilot MODE    none | gates (multirotor racing baseline) | waypoints (fixed wing, uses setpoint)\n"
      "                      | mission (every vehicle flies the mission in its scenario, terrain following)\n"
      "  --out DIR           write telemetry.jsonl, telemetry.csv, events.json, summary.json\n"
      "  --cinematic         use spectator lighting in saved RGB frames\n"
      "  --camera-every S    also save the vehicle 0 camera (PPM + depth PGM) every S seconds\n"
      "  --realtime          pace the simulation to wall-clock time\n"
      "  --time-scale X      with --realtime: run X times faster than real time\n"
      "  --seed N            override the scenario seed\n"
      "  --expect-finish     exit 1 unless every racing vehicle finishes (CI)\n"
      "  --expect-no-crash   exit 1 if any vehicle crashed (CI)\n"
      "MAVLink (see docs/mavlink.md):\n"
      "  --px4 [PORT]        PX4 SITL flies a vehicle: listen on TCP PORT (default 4560), lockstep HIL_* messages\n"
      "  --px4-vehicle N     which vehicle PX4 controls (default 0)\n"
      "  --px4-map A,B,..    actuator i <- HIL_ACTUATOR_CONTROLS.controls[map[i]] (default: motors 0..N-1;\n"
      "                      fixed wing throttle,aileron,elevator,rudder <- 3,0,1,2)\n"
      "  --gcs [HOST:PORT]   stream telemetry to a ground station and accept its commands\n"
      "                      (default 127.0.0.1:14550 = QGroundControl; implies --realtime)\n"
      "  --gcs-port N        local UDP port for the ground-station link (default 14555)\n"
      "  With --px4 or --gcs and no --duration, the run continues until Ctrl+C.\n");
}

static void write_ppm(const std::string& path, const CameraImage& img) {
  std::ofstream f(path, std::ios::binary);
  f << "P6\n" << img.width << ' ' << img.height << "\n255\n";
  f.write(reinterpret_cast<const char*>(img.rgb.data()), static_cast<std::streamsize>(img.rgb.size()));
}

static void write_depth_pgm(const std::string& path, const CameraImage& img, double max_depth) {
  std::ofstream f(path, std::ios::binary);
  f << "P5\n" << img.width << ' ' << img.height << "\n255\n";
  for (float d : img.depth) f.put(static_cast<char>(static_cast<uint8_t>(255.0 * clamp(1.0 - d / max_depth, 0.0, 1.0))));
}

int main(int argc, char** argv) {
  std::string scenario, out, autopilot = "none";
  double duration = 60.0, camera_every = 0.0, time_scale = 1.0;
  bool cinematic = false;
  bool realtime = false, expect_finish = false, expect_no_crash = false, duration_given = false;
  long seed = -1;
  bool use_px4 = false, use_gcs = false;
  Px4BridgeConfig px4_cfg;
  GcsConfig gcs_cfg;
  auto is_number = [](const char* s) { return s && *s && std::string(s).find_first_not_of("0123456789") == std::string::npos; };
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) { usage(); std::exit(2); }
      return argv[++i];
    };
    if (a == "--scenario") scenario = next();
    else if (a == "--duration") { duration = std::stod(next()); duration_given = true; }
    else if (a == "--px4") {
      use_px4 = true;
      if (i + 1 < argc && is_number(argv[i + 1])) px4_cfg.port = static_cast<uint16_t>(std::stoi(argv[++i]));
    }
    else if (a == "--px4-map") {
      const std::string m = next();
      px4_cfg.channel_map.clear();
      size_t p0 = 0;
      while (p0 <= m.size()) {
        const size_t c = m.find(',', p0);
        px4_cfg.channel_map.push_back(std::stoi(m.substr(p0, c == std::string::npos ? std::string::npos : c - p0)));
        if (c == std::string::npos) break;
        p0 = c + 1;
      }
    }
    else if (a == "--px4-vehicle") px4_cfg.vehicle = static_cast<size_t>(std::stoul(next()));
    else if (a == "--gcs") {
      use_gcs = true;
      if (i + 1 < argc && argv[i + 1][0] != '-') {
        const std::string hp = argv[++i];
        const auto c = hp.rfind(':');
        gcs_cfg.remote_host = c == std::string::npos ? hp : hp.substr(0, c);
        if (c != std::string::npos) gcs_cfg.remote_port = static_cast<uint16_t>(std::stoi(hp.substr(c + 1)));
      }
    }
    else if (a == "--gcs-port") gcs_cfg.local_port = static_cast<uint16_t>(std::stoi(next()));
    else if (a == "--autopilot") autopilot = next();
    else if (a == "--out") out = next();
    else if (a == "--cinematic") cinematic = true;
    else if (a == "--camera-every") camera_every = std::stod(next());
    else if (a == "--realtime") realtime = true;
    else if (a == "--time-scale") time_scale = std::stod(next());
    else if (a == "--seed") seed = std::stol(next());
    else if (a == "--expect-finish") expect_finish = true;
    else if (a == "--expect-no-crash") expect_no_crash = true;
    else if (a == "-h" || a == "--help") { usage(); return 0; }
    else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); usage(); return 2; }
  }
  if (scenario.empty()) { usage(); return 2; }

  Simulation sim;
  std::string err;
  if (!sim.load_scenario_file(resolve_path(scenario, ""), &err)) {
    std::fprintf(stderr, "error: %s\n", err.c_str());
    return 2;
  }
  if (seed >= 0) { sim.seed = static_cast<uint64_t>(seed); sim.reset(); }
  if (!out.empty()) fs::create_directories(out);
  std::printf("scenario '%s' (%s mode), %zu vehicle(s), %zu scene objects, %zu gates, weather %s\n", sim.name.c_str(),
              to_string(sim.mode), sim.num_vehicles(), sim.scene.objects.size(), sim.track.gates.size(),
              sim.weather.name.c_str());
  if (const Terrain* t = sim.terrain())
    std::printf("terrain %.1f x %.1f km, %d m grid, heights %.0f to %.0f m\n", t->params().size / 1000.0,
                t->params().size / 1000.0, static_cast<int>(t->resolution()), t->min_height(), t->max_height());

  std::vector<GatePilot> gate_pilots(sim.num_vehicles());
  std::vector<WaypointPilot> wp_pilots(sim.num_vehicles());
  std::vector<WaypointPilot> mission_pilots;
  for (size_t i = 0; i < sim.num_vehicles(); ++i) mission_pilots.push_back(WaypointPilot::from_mission(sim, i));
  for (size_t i = 0; i < sim.num_vehicles(); ++i) {
    const Setpoint& sp = sim.slot(i).setpoint;
    const Vec3 p = sim.slot(i).vehicle->state.pos;
    // default fixed-wing pattern: a 600 x 300 m racetrack around the start point
    wp_pilots[i].waypoints = {p + Vec3(300, 0, 0), p + Vec3(300, 300, 0), p + Vec3(-300, 300, 0), p + Vec3(-300, 0, 0)};
    for (auto& w : wp_pilots[i].waypoints) w.z() = -sp.altitude;
    wp_pilots[i].airspeed = sp.airspeed;
  }

  if ((use_px4 || use_gcs) && !duration_given) duration = 1e9;
  Px4SitlBridge px4;
  GcsBridge gcs;
  if (use_px4) {
    if (px4_cfg.vehicle >= sim.num_vehicles()) {
      std::fprintf(stderr, "error: --px4-vehicle %zu but the scenario has %zu vehicle(s)\n", px4_cfg.vehicle, sim.num_vehicles());
      return 2;
    }
    if (!px4.start(px4_cfg)) {
      std::fprintf(stderr, "error: cannot listen on TCP port %u for PX4\n", px4_cfg.port);
      return 2;
    }
    std::printf("waiting for PX4 SITL on TCP %u (vehicle %zu, %s) ...\n", px4.port(), px4_cfg.vehicle,
                sim.slot(px4_cfg.vehicle).vehicle->name.c_str());
    std::fflush(stdout);
    while (!px4.wait_for_px4(1000)) {
    }
    std::printf("PX4 connected; lockstep at %.0f Hz\n", px4_cfg.sensor_rate_hz);
  }
  if (use_gcs) {
    if (!gcs.start(gcs_cfg)) {
      std::fprintf(stderr, "error: cannot open UDP port %u for the ground station\n", gcs_cfg.local_port);
      return 2;
    }
    if (!use_px4) realtime = true;
    std::printf("ground station link: sending to %s:%u, listening on UDP %u (system id = vehicle index + 1)\n",
                gcs_cfg.remote_host.c_str(), gcs_cfg.remote_port, gcs.local_port());
  }

  std::signal(SIGINT, on_sigint);
  const auto t0 = std::chrono::steady_clock::now();
  const int guidance_every = std::max(1, static_cast<int>(std::lround(1.0 / (50.0 * sim.clock.dt()))));
  double next_cam = 0.0;
  int frame = 0;
  for (long k = 0; !g_stop && sim.time() < duration - 0.5 * sim.clock.dt(); ++k) {
    if (k % guidance_every == 0) {
      for (size_t i = 0; i < sim.num_vehicles(); ++i) {
        const VehicleType ty = sim.slot(i).vehicle->type();
        if (autopilot == "gates" && ty == VehicleType::Multirotor && !sim.track.gates.empty()) gate_pilots[i].update(sim, i);
        if (autopilot == "waypoints" && ty == VehicleType::FixedWing) wp_pilots[i].update(sim, i);
        if (autopilot == "mission") mission_pilots[i].update(sim, i);
      }
    }
    if (use_px4) {
      if (!px4.step(sim)) {
        std::printf("PX4 disconnected at t=%.2f s\n", sim.time());
        break;
      }
    } else {
      sim.step();
    }
    if (use_gcs) gcs.update(sim);
    for (const auto& e : sim.drain_events())
      if (e.type != RaceEventType::GatePassed)
        std::printf("  t=%7.2f  %-14s gate %d  lap %d  %s%s\n", e.t, to_string(e.type), e.gate, e.lap,
                    e.value > 0 ? (std::to_string(e.value).substr(0, 6) + " s ").c_str() : "", e.text.c_str());
    if (camera_every > 0 && !out.empty() && sim.time() >= next_cam) {
      next_cam += camera_every;
      CameraImage img;
      auto camera = sim.slot(0).spec.sensors.camera;
      camera.cinematic = cinematic;
      sim.render_camera(0, camera, img);
      char name[64];
      std::snprintf(name, sizeof name, "camera_%04d", frame++);
      write_ppm((fs::path(out) / (std::string(name) + ".ppm")).string(), img);
      write_depth_pgm((fs::path(out) / (std::string(name) + "_depth.pgm")).string(), img,
                      sim.slot(0).spec.sensors.camera.max_depth);
    }
    if (realtime) {
      const double target = sim.time() / time_scale;
      const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      if (target > wall) std::this_thread::sleep_for(std::chrono::duration<double>(target - wall));
    }
    bool all_done = sim.mode == SimMode::Racing;
    for (size_t i = 0; i < sim.num_vehicles() && all_done; ++i) {
      const auto& r = sim.slot(i).race.stats();
      all_done = r.finished || r.dnf || sim.slot(i).vehicle->crashed;
    }
    if (all_done) break;
  }
  const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

  nlohmann::json summary;
  summary["scenario"] = sim.name;
  summary["mode"] = to_string(sim.mode);
  summary["sim_time"] = sim.time();
  summary["wall_time"] = wall;
  summary["realtime_factor"] = wall > 0 ? sim.time() / wall : 0.0;
  if (use_px4) {
    summary["px4"] = {{"sensor_messages", px4.sensors_sent}, {"actuator_messages", px4.controls_received},
                      {"lockstep_timeouts", px4.lockstep_timeouts}, {"armed", px4.armed}};
    std::printf("PX4: %llu sensor samples sent, %llu actuator replies, %llu lockstep timeouts\n",
                static_cast<unsigned long long>(px4.sensors_sent), static_cast<unsigned long long>(px4.controls_received),
                static_cast<unsigned long long>(px4.lockstep_timeouts));
  }
  if (use_gcs) {
    summary["gcs"] = {{"sent", gcs.messages_sent}, {"received", gcs.messages_received}};
    std::printf("ground station: %llu messages sent, %llu received\n", static_cast<unsigned long long>(gcs.messages_sent),
                static_cast<unsigned long long>(gcs.messages_received));
  }
  bool ok = true;
  for (size_t i = 0; i < sim.num_vehicles(); ++i) {
    const auto& v = *sim.slot(i).vehicle;
    const auto& r = sim.slot(i).race.stats();
    nlohmann::json j{{"name", v.name}, {"type", to_string(v.type())}, {"crashed", v.crashed},
                     {"crash_reason", v.crash_reason}, {"final_position", {v.state.pos.x(), v.state.pos.y(), v.state.pos.z()}},
                     {"battery_soc", v.battery.soc()}};
    if (sim.mode == SimMode::Racing) {
      j["race"] = {{"finished", r.finished}, {"dnf", r.dnf}, {"dnf_reason", r.dnf_reason}, {"laps", r.laps_completed},
                   {"lap_times", r.lap_times}, {"best_lap", r.best_lap}, {"race_time", r.race_time(sim.time())},
                   {"gates_passed", r.gates_passed}, {"missed_gates", r.missed_gates}, {"collisions", r.collisions},
                   {"max_speed", r.max_speed}, {"avg_speed", r.avg_speed(sim.time())}};
      ok = ok && r.finished;
      std::printf("%s: %s, %d laps, best lap %.2f s, race %.2f s, avg %.1f m/s, top %.1f m/s, collisions %d\n",
                  v.name.c_str(), r.finished ? "FINISHED" : (r.dnf ? ("DNF (" + r.dnf_reason + ")").c_str() : "running"),
                  r.laps_completed, r.best_lap, r.race_time(sim.time()), r.avg_speed(sim.time()), r.max_speed,
                  r.collisions);
    } else {
      std::printf("%s (%s): %s, position (%.0f, %.0f) m, altitude %.1f m (%.1f m above ground), battery %.0f %%\n",
                  v.name.c_str(), to_string(v.type()),
                  v.crashed ? ("CRASHED: " + v.crash_reason).c_str() : (v.on_ground ? "on the ground" : "flying"),
                  v.state.pos.x(), v.state.pos.y(), -v.state.pos.z(), sim.height_above_ground(v.state.pos),
                  100 * v.battery.soc());
      if (autopilot == "mission" && !mission_pilots[i].waypoints.empty())
        j["mission"] = {{"waypoint", mission_pilots[i].current}, {"of", mission_pilots[i].waypoints.size()},
                        {"finished", mission_pilots[i].finished}};
    }
    summary["vehicles"].push_back(j);
  }
  std::printf("%.1f s simulated in %.2f s (%.0fx real time)\n", sim.time(), wall, wall > 0 ? sim.time() / wall : 0.0);
  if (!out.empty()) {
    sim.recorder.write_jsonl((fs::path(out) / "telemetry.jsonl").string());
    sim.recorder.write_csv((fs::path(out) / "telemetry.csv").string());
    nlohmann::json ev = nlohmann::json::array();
    for (const auto& e : sim.event_log)
      ev.push_back({{"t", e.t}, {"type", to_string(e.type)}, {"gate", e.gate}, {"lap", e.lap}, {"value", e.value}, {"text", e.text}});
    std::ofstream(fs::path(out) / "events.json") << ev.dump(1);
    std::ofstream(fs::path(out) / "summary.json") << summary.dump(1);
    std::printf("wrote %s\n", out.c_str());
  }
  bool any_crash = false;
  for (size_t i = 0; i < sim.num_vehicles(); ++i) any_crash = any_crash || sim.slot(i).vehicle->crashed;
  if (expect_no_crash && any_crash) return 1;
  return expect_finish && !ok ? 1 : 0;
}
