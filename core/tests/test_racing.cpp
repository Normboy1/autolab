// Racing rules: checkpoints, order, direction, laps, collisions.
#include "aerosim/racing.hpp"
#include "harness.hpp"

using namespace aerosim;

static TrackSpec three_gates() {
  TrackSpec t;
  t.laps = 2;
  for (int i = 0; i < 3; ++i) {
    GateSpec g;
    g.name = "g" + std::to_string(i);
    g.center = Vec3(10.0 * i, 0, -2);
    g.yaw = 0;
    t.gates.push_back(g);
  }
  return t;
}

// fly straight north through gates at x = 0, 10, 20, then "teleport" back for the next lap
static std::vector<RaceEvent> fly(RaceManager& r, double& t, double y_offset, double start_x, double end_x) {
  std::vector<RaceEvent> all;
  for (double x = start_x; x < end_x; x += 0.1) {
    t += 0.02;
    auto e = r.update(t, Vec3(x, y_offset, -2), Vec3(x + 0.1, y_offset, -2), Vec3(5, 0, 0), -1, false, "");
    all.insert(all.end(), e.begin(), e.end());
  }
  return all;
}

TEST_CASE("laps, splits, best lap and finish") {
  RaceManager r;
  r.configure(three_gates(), 0.15);
  double t = 0;
  fly(r, t, 0, -2, 25);                  // start (gate 0), gate 1, gate 2
  EXPECT_TRUE(r.stats().started);
  EXPECT_TRUE(r.stats().next_gate == 0);
  EXPECT_TRUE(r.stats().gates_passed == 2);
  fly(r, t, 0, -2, 25);                  // gate 0 closes lap 1, then 1, 2
  EXPECT_TRUE(r.stats().laps_completed == 1);
  EXPECT_TRUE(r.stats().lap_times.size() == 1);
  auto ev = fly(r, t, 0, -2, 2);         // gate 0 closes lap 2 = finish
  EXPECT_TRUE(r.stats().finished);
  bool finished_event = false;
  for (auto& e : ev) finished_event |= e.type == RaceEventType::RaceFinished;
  EXPECT_TRUE(finished_event);
  EXPECT_NEAR(r.stats().best_lap, r.stats().lap_times[0], 1e-12);
}

TEST_CASE("checkpoint validation: missed gates, wrong way and frame margins") {
  RaceManager r;
  r.configure(three_gates(), 0.15);
  double t = 0;
  fly(r, t, 0, -2, 1);                   // start through gate 0
  fly(r, t, 3.0, 1, 15);                 // fly beside gate 1 (y = 3 m): not credited
  EXPECT_TRUE(r.stats().next_gate == 1);
  auto ev = fly(r, t, 0, 15, 25);        // through gate 2 out of order
  EXPECT_TRUE(r.stats().missed_gates == 1);
  EXPECT_TRUE(r.stats().next_gate == 1);
  // a centre that clears the opening but whose body would clip the frame is not a pass
  fly(r, t, 0.75, 5, 12);                // 0.8 m half-width - 0.15 m radius = 0.65 < 0.75
  EXPECT_TRUE(r.stats().next_gate == 1);
  // backwards through gate 1
  std::vector<RaceEvent> back;
  for (double x = 12; x > 8; x -= 0.1) {
    t += 0.02;
    auto e = r.update(t, Vec3(x, 0, -2), Vec3(x - 0.1, 0, -2), Vec3(-5, 0, 0), -1, false, "");
    back.insert(back.end(), e.begin(), e.end());
  }
  bool wrong = false;
  for (auto& e : back) wrong |= e.type == RaceEventType::WrongWay;
  EXPECT_TRUE(wrong);
}

TEST_CASE("a collision ends the run when crash_on_collision is set") {
  TrackSpec tr = three_gates();
  RaceManager r;
  r.configure(tr, 0.15);
  double t = 0;
  fly(r, t, 0, -2, 1);
  auto e = r.update(1.0, Vec3(1, 0, -2), Vec3(1.1, 0, -2), Vec3(5, 0, 0), 7, false, "");
  EXPECT_TRUE(r.stats().dnf && r.stats().collisions == 1);
  tr.crash_on_collision = false;
  r.configure(tr, 0.15);
  r.update(1.0, Vec3(1, 0, -2), Vec3(1.1, 0, -2), Vec3(5, 0, 0), 7, false, "");
  r.update(1.1, Vec3(1, 0, -2), Vec3(1.1, 0, -2), Vec3(5, 0, 0), 7, false, "");   // same contact: counted once
  EXPECT_TRUE(!r.stats().dnf && r.stats().collisions == 1);
}

TEST_MAIN()
