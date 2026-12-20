// Integration: scenarios, both modes, determinism, telemetry, autonomy baselines.
#include <chrono>
#include <cstdio>
#include <filesystem>

#include "aerosim/autopilot.hpp"
#include "aerosim/config.hpp"
#include "harness.hpp"

using namespace aerosim;

static std::string scen(const char* n) { return data_dir() + "/scenarios/" + n; }

TEST_CASE("all bundled scenarios load") {
  for (const auto& e : std::filesystem::directory_iterator(data_dir() + "/scenarios")) {
    Simulation sim;
    std::string err;
    const bool ok = sim.load_scenario_file(e.path().string(), &err);
    if (!ok) std::printf("  %s: %s\n", e.path().filename().string().c_str(), err.c_str());
    EXPECT_TRUE(ok);
    EXPECT_TRUE(sim.num_vehicles() >= 1);
    EXPECT_TRUE(!sim.scene.objects.empty());
  }
}

TEST_CASE("bad input is reported, not thrown") {
  Simulation sim;
  std::string err;
  EXPECT_TRUE(!sim.load_scenario_json("{\"vehicles\": [{\"vehicle\": {\"type\": \"blimp\"}}]}", "", &err));
  EXPECT_TRUE(err.find("blimp") != std::string::npos);
  EXPECT_TRUE(!sim.load_scenario_file("/no/such/file.json", &err));
}

TEST_CASE("simulation is deterministic and reset restores initial conditions") {
  Simulation a, b;
  EXPECT_TRUE(a.load_scenario_file(scen("general_airfield.json")));
  EXPECT_TRUE(b.load_scenario_file(scen("general_airfield.json")));
  a.step(3000);
  for (int i = 0; i < 300; ++i) b.advance(1.0 / 50.0);   // 6 s of frames, same 3000 steps
  EXPECT_TRUE(a.clock.steps() == b.clock.steps());
  EXPECT_NEAR((a.slot(0).vehicle->state.pos - b.slot(0).vehicle->state.pos).norm(), 0.0, 0.0);
  const Vec3 p0 = a.slot(1).spec.position;
  a.reset();
  EXPECT_NEAR((a.slot(1).vehicle->state.pos - p0).norm(), 0.0, 0.0);
  EXPECT_TRUE(a.time() == 0.0 && a.recorder.size() == 0);
}

TEST_CASE("general mode: aircraft and multirotor fly together; telemetry round-trips") {
  Simulation sim;
  EXPECT_TRUE(sim.load_scenario_file(scen("general_airfield.json")));
  WaypointPilot wp;
  wp.waypoints = {Vec3(200, 0, -60), Vec3(200, 250, -80), Vec3(-200, 250, -80), Vec3(-200, 0, -60)};
  for (int k = 0; k < 30000; ++k) {        // 60 s
    if (k % 25 == 0) wp.update(sim, 0);
    sim.step();
  }
  const auto& plane = *sim.slot(0).vehicle;
  const auto& quad = *sim.slot(1).vehicle;
  std::printf("  plane at (%.0f, %.0f, alt %.0f) m, quad at alt %.1f m\n", plane.state.pos.x(), plane.state.pos.y(),
              -plane.state.pos.z(), -quad.state.pos.z());
  EXPECT_TRUE(!plane.crashed && !quad.crashed);
  EXPECT_NEAR(-quad.state.pos.z(), 10.0, 0.5);
  EXPECT_TRUE(-plane.state.pos.z() > 40.0);
  EXPECT_TRUE(sim.recorder.size() == 2 * 3000);
  const std::string path = (std::filesystem::temp_directory_path() / "aerosim_tlm.jsonl").string();
  EXPECT_TRUE(sim.recorder.write_jsonl(path));
  TelemetryRecorder r2;
  EXPECT_TRUE(r2.load_jsonl(path));
  EXPECT_TRUE(r2.size() == sim.recorder.size());
  const TelemetryFrame mid = r2.sample(0, 30.01);
  EXPECT_TRUE(mid.t > 30.0 && std::isfinite(mid.pos.x()));
}

TEST_CASE("racing mode: the gate-following baseline completes the AIGP circuit") {
  Simulation sim;
  std::string err;
  EXPECT_TRUE(sim.load_scenario_file(scen("racing_aigp.json"), &err));
  GatePilot pilot;
  pilot.params().cruise_speed = 7.0;
  pilot.params().gate_speed = 4.5;
  int steps = 0;
  const auto t0 = std::chrono::steady_clock::now();
  while (steps < 500 * 120) {
    pilot.update(sim, 0);
    sim.step();
    ++steps;
    const auto& r = sim.slot(0).race.stats();
    if (r.finished || r.dnf) break;
  }
  const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  const auto& r = sim.slot(0).race.stats();
  std::printf("  finished=%d dnf=%d (%s) laps=%d gates=%d missed=%d best lap %.2f s, race %.2f s, top speed %.1f m/s\n",
              r.finished, r.dnf, r.dnf_reason.c_str(), r.laps_completed, r.gates_passed, r.missed_gates, r.best_lap,
              r.race_time(sim.time()), r.max_speed);
  std::printf("  %.1f s simulated in %.2f s wall (%.0fx real time)\n", sim.time(), wall, sim.time() / wall);
  EXPECT_TRUE(r.finished);
  EXPECT_TRUE(r.missed_gates == 0 && r.collisions == 0);
  EXPECT_TRUE(r.laps_completed == sim.track.laps);
}

TEST_MAIN()
