// aerosim-headless: run any scenario without graphics (CI, batch experiments,
// servers without a GPU).  Writes telemetry, race events, a summary and
// optional onboard-camera frames.
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <string>
#include <thread>

#include "aerosim/autopilot.hpp"
#include "aerosim/config.hpp"

using namespace aerosim;
namespace fs = std::filesystem;

static void usage() {
  std::puts(
      "usage: aerosim-headless --scenario FILE [options]\n"
      "  --duration S        simulated seconds (default 60)\n"
      "  --autopilot MODE    none | gates (multirotor racing baseline) | waypoints (fixed wing, uses setpoint)\n"
      "  --out DIR           write telemetry.jsonl, telemetry.csv, events.json, summary.json\n"
      "  --camera-every S    also save the vehicle 0 camera (PPM + depth PGM) every S seconds\n"
      "  --realtime          pace the simulation to wall-clock time\n"
      "  --time-scale X      with --realtime: run X times faster than real time\n"
      "  --seed N            override the scenario seed\n"
      "  --expect-finish     exit 1 unless every racing vehicle finishes (CI)\n");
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
  bool realtime = false, expect_finish = false;
  long seed = -1;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) { usage(); std::exit(2); }
      return argv[++i];
    };
    if (a == "--scenario") scenario = next();
    else if (a == "--duration") duration = std::stod(next());
    else if (a == "--autopilot") autopilot = next();
    else if (a == "--out") out = next();
    else if (a == "--camera-every") camera_every = std::stod(next());
    else if (a == "--realtime") realtime = true;
    else if (a == "--time-scale") time_scale = std::stod(next());
    else if (a == "--seed") seed = std::stol(next());
    else if (a == "--expect-finish") expect_finish = true;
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

  std::vector<GatePilot> gate_pilots(sim.num_vehicles());
  std::vector<WaypointPilot> wp_pilots(sim.num_vehicles());
  for (size_t i = 0; i < sim.num_vehicles(); ++i) {
    const Setpoint& sp = sim.slot(i).setpoint;
    const Vec3 p = sim.slot(i).vehicle->state.pos;
    // default fixed-wing pattern: a 600 x 300 m racetrack around the start point
    wp_pilots[i].waypoints = {p + Vec3(300, 0, 0), p + Vec3(300, 300, 0), p + Vec3(-300, 300, 0), p + Vec3(-300, 0, 0)};
    for (auto& w : wp_pilots[i].waypoints) w.z() = -sp.altitude;
    wp_pilots[i].airspeed = sp.airspeed;
  }

  const auto t0 = std::chrono::steady_clock::now();
  const int guidance_every = std::max(1, static_cast<int>(std::lround(1.0 / (50.0 * sim.clock.dt()))));
  const int cam_every = camera_every > 0 ? static_cast<int>(std::lround(camera_every / sim.clock.dt())) : 0;
  const long total = static_cast<long>(std::lround(duration / sim.clock.dt()));
  int frame = 0;
  for (long k = 0; k < total; ++k) {
    if (k % guidance_every == 0) {
      for (size_t i = 0; i < sim.num_vehicles(); ++i) {
        const VehicleType ty = sim.slot(i).vehicle->type();
        if (autopilot == "gates" && ty == VehicleType::Multirotor && !sim.track.gates.empty()) gate_pilots[i].update(sim, i);
        if (autopilot == "waypoints" && ty == VehicleType::FixedWing) wp_pilots[i].update(sim, i);
      }
    }
    sim.step();
    for (const auto& e : sim.drain_events())
      if (e.type != RaceEventType::GatePassed)
        std::printf("  t=%7.2f  %-14s gate %d  lap %d  %s%s\n", e.t, to_string(e.type), e.gate, e.lap,
                    e.value > 0 ? (std::to_string(e.value).substr(0, 6) + " s ").c_str() : "", e.text.c_str());
    if (cam_every && !out.empty() && k % cam_every == 0) {
      CameraImage img;
      sim.render_camera(0, img);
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
      std::printf("%s (%s): %s, position (%.0f, %.0f) m, altitude %.1f m, battery %.0f %%\n", v.name.c_str(),
                  to_string(v.type()), v.crashed ? ("CRASHED: " + v.crash_reason).c_str() : "flying",
                  v.state.pos.x(), v.state.pos.y(), -v.state.pos.z(), 100 * v.battery.soc());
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
  return expect_finish && !ok ? 1 : 0;
}
