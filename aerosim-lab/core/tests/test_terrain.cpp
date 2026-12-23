// Open world: terrain generation, ground contact, water / tree crashes, the camera's
// view of the terrain, generators standing on the ground, and full missions.
#include <string>

#include "aerosim/autopilot.hpp"
#include "aerosim/config.hpp"
#include "harness.hpp"

using namespace aerosim;

static TerrainParams small_world(uint64_t seed = 3) {
  TerrainParams p;
  p.size = 2000;
  p.resolution = 10;
  p.seed = seed;
  p.water_level = 5;
  TerrainFlat f;
  f.name = "field";
  f.center = Vec2(-300, -300);
  f.size = Vec2(300, 120);
  f.yaw = deg2rad(20);
  f.height = 30;
  f.surface = Surface::Paved;
  p.flats.push_back(f);
  TerrainLake l;
  l.center = Vec2(400, 400);
  l.radius = 200;
  l.depth = 8;
  p.lakes.push_back(l);
  TerrainMountain m;
  m.center = Vec2(-700, 600);
  m.radius = 600;
  m.height = 250;
  p.mountains.push_back(m);
  TerrainRoad r;
  r.points = {Vec2(-300, -150), Vec2(0, 200), Vec2(300, 150)};
  r.width = 8;
  p.roads.push_back(r);
  return p;
}

TEST_CASE("terrain is deterministic and the seed changes it") {
  const Terrain a(small_world()), b(small_world()), c(small_world(4));
  int diff_same = 0, diff_seed = 0;
  for (int i = 0; i < a.samples(); i += 7)
    for (int j = 0; j < a.samples(); j += 7) {
      diff_same += a.grid_ground(i, j) != b.grid_ground(i, j) || a.grid_surface(i, j) != b.grid_surface(i, j);
      diff_seed += std::abs(a.grid_ground(i, j) - c.grid_ground(i, j)) > 0.5;
    }
  EXPECT_TRUE(diff_same == 0);
  EXPECT_TRUE(diff_seed > 100);
  EXPECT_TRUE(a.samples() == 201);
  EXPECT_NEAR(value_noise(1, 3.0, 4.0), value_noise(1, 3.0, 4.0), 0.0);
}

TEST_CASE("flats are level, lakes hold water, roads are painted and gentle, mountains rise") {
  const Terrain t(small_world());
  // the rotated site is level and paved
  for (double a = -140; a <= 140; a += 35)
    for (double b = -55; b <= 55; b += 27) {
      const double n = -300 + std::cos(deg2rad(20)) * a - std::sin(deg2rad(20)) * b;
      const double e = -300 + std::sin(deg2rad(20)) * a + std::cos(deg2rad(20)) * b;
      EXPECT_NEAR(t.ground_height(n, e), 30.0, 1e-3);
    }
  EXPECT_TRUE(t.surface(-300, -300) == Surface::Paved);
  EXPECT_NEAR(t.flat_height("field"), 30.0, 0.0);
  // lake
  EXPECT_TRUE(t.is_water(400, 400));
  EXPECT_TRUE(t.surface(400, 400) == Surface::Water);
  EXPECT_NEAR(t.contact_height(400, 400), 5.0, 1e-9);
  EXPECT_TRUE(t.ground_height(400, 400) < 5.0 - 6.0);
  EXPECT_NEAR(t.canopy(400, 400), 0.0, 1e-9);
  // road: on the centreline, grade below 12 %
  EXPECT_TRUE(t.surface(0, 200) == Surface::Road);
  EXPECT_TRUE(t.road_distance(0, 200) < 0.0);
  double worst = 0.0;
  for (double s = 0.0; s < 450.0; s += 10.0) {
    const Vec2 A(-300, -150), B(0, 200);
    const Vec2 p = A + (B - A).normalized() * s, q = A + (B - A).normalized() * (s + 10.0);
    worst = std::max(worst, std::abs(t.ground_height(q.x(), q.y()) - t.ground_height(p.x(), p.y())) / 10.0);
  }
  std::printf("  steepest road grade %.1f %%, terrain %.0f..%.0f m\n", 100 * worst, t.min_height(), t.max_height());
  EXPECT_TRUE(worst < 0.12);
  std::printf("  mountain top %.0f m, middle %.0f m\n", t.ground_height(-700, 600), t.ground_height(0, 0));
  EXPECT_TRUE(t.ground_height(-700, 600) > t.ground_height(0, 0) + 100.0);
  // normals point up and have unit length
  const Vec3 n = t.normal(-700, 500);
  EXPECT_NEAR(n.norm(), 1.0, 1e-12);
  EXPECT_TRUE(n.z() < -0.3);
}

TEST_CASE("terrain ray casts land on the surface") {
  const Terrain t(small_world());
  Rng rng(5);
  int hits = 0;
  for (int k = 0; k < 400; ++k) {
    const Vec3 o(rng.uniform(-900, 900), rng.uniform(-900, 900), -(t.max_height() + rng.uniform(5, 200)));
    Vec3 d(rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(0.05, 1.0));
    d.normalize();
    TerrainHit h;
    if (!t.raycast(o, d, 5000, h)) continue;
    ++hits;
    EXPECT_NEAR(t.height_above(h.point), 0.0, 0.05);
    EXPECT_NEAR((h.point - (o + h.t * d)).norm(), 0.0, 1e-9);
  }
  EXPECT_TRUE(hits > 300);
  // straight down
  TerrainHit h;
  EXPECT_TRUE(t.raycast(Vec3(-300, -300, -100), Vec3(0, 0, 1), 1000, h));
  EXPECT_NEAR(h.t, 70.0, 0.02);
  EXPECT_TRUE(h.surface == Surface::Paved);
  // up into the sky misses
  EXPECT_TRUE(!t.raycast(Vec3(0, 0, -(t.max_height() + 10)), Vec3(0.3, 0, -1).normalized(), 5000, h));
}

static std::shared_ptr<const Terrain> shared(const TerrainParams& p) { return std::make_shared<const Terrain>(p); }

static VehicleSpec x500_at(const Vec3& p) {
  VehicleSpec v = load_vehicle_file(data_dir() + "/vehicles/x500.json");
  v.position = p;
  v.mode = FlightMode::Position;
  v.setpoint.position = p;
  return v;
}

TEST_CASE("vehicles sit on sloped terrain, take off and land on it") {
  Simulation sim;
  sim.set_terrain(shared(small_world()));
  const Terrain& t = *sim.terrain();
  // a hillside point outside forest
  Vec2 site(-500, 450);
  for (double a = 0; a < 2 * kPi; a += 0.2) {
    const Vec2 q = Vec2(-700, 600) + 280.0 * Vec2(std::cos(a), std::sin(a));
    if (t.canopy(q.x(), q.y()) < 0.01 && !t.is_water(q.x(), q.y())) { site = q; break; }
  }
  const double g = t.contact_height(site.x(), site.y());
  sim.add_vehicle(x500_at(Vec3(site.x(), site.y(), 0)));
  auto& s = sim.slot(0);
  EXPECT_NEAR(-s.vehicle->state.pos.z(), g, 1e-9);           // parked on the hillside
  EXPECT_TRUE(s.vehicle->on_ground);
  sim.step(500);
  EXPECT_NEAR(-s.vehicle->state.pos.z(), g, 1e-6);
  EXPECT_TRUE(!s.vehicle->crashed);
  s.setpoint.position = Vec3(site.x(), site.y(), -(g + 15));
  sim.step(500 * 10);
  EXPECT_NEAR(sim.height_above_ground(s.vehicle->state.pos), 15.0, 0.6);
  EXPECT_NEAR(sim.telemetry(0).agl, sim.height_above_ground(s.vehicle->state.pos), 1e-12);
  s.setpoint.position = Vec3(site.x(), site.y(), -(g - 0.3));  // just below the ground: the controller lands it
  sim.step(500 * 20);
  if (s.vehicle->crashed) std::printf("  landing: %s\n", s.vehicle->crash_reason.c_str());
  EXPECT_TRUE(s.vehicle->on_ground && !s.vehicle->crashed);
  EXPECT_NEAR(-s.vehicle->state.pos.z(), g, 0.05);
}

TEST_CASE("water and trees are crashes, and the camera sees both") {
  Simulation sim;
  TerrainParams p = small_world();
  p.forest_cover = 0.6;
  sim.set_terrain(shared(p));
  const Terrain& t = *sim.terrain();
  // ditching: descend onto the lake
  sim.add_vehicle(x500_at(Vec3(400, 400, -20)));
  sim.slot(0).spec.airborne = true;
  sim.reset();
  auto& s = sim.slot(0);
  s.setpoint.position = Vec3(400, 400, 10);
  sim.step(500 * 30);
  EXPECT_TRUE(s.vehicle->crashed);
  std::printf("  lake: %s\n", s.vehicle->crash_reason.c_str());
  EXPECT_TRUE(s.vehicle->crash_reason == "ditched in water");
  // a forest cell, well inside
  Vec2 forest(0, 0);
  bool found = false;
  for (int i = 20; i < t.samples() - 20 && !found; i += 3)
    for (int j = 20; j < t.samples() - 20; j += 3) {
      const Vec2 q = t.grid_point(i, j);
      bool all = true;
      for (double dn = -40; dn <= 40 && all; dn += 10)
        for (double de = -40; de <= 40; de += 10) all = all && t.canopy(q.x() + dn, q.y() + de) > 10.0;
      if (all) { forest = q; found = true; break; }
    }
  EXPECT_TRUE(found);
  const double top = t.surface_height(forest.x(), forest.y());
  // camera looking straight down from above the forest sees trees, depth = distance to the canopy
  sim.slot(0).spec.position = Vec3(forest.x(), forest.y(), -(top + 30));
  sim.reset();
  sim.slot(0).vehicle->state.q = quat_from_euler(0, deg2rad(-90), 0);
  CameraSpec cam;
  cam.width = 40;
  cam.height = 30;
  cam.hfov_deg = 30;
  cam.uptilt_deg = 0;
  cam.mount_position = Vec3::Zero();
  cam.max_depth = 500;
  CameraImage img;
  sim.render_camera(0, cam, img);
  int trees = 0;
  for (int id : img.object_id) trees += id == -3;
  EXPECT_TRUE(trees > 1100);
  EXPECT_NEAR(img.depth[15 * 40 + 20], 30.0, 1.5);
  // flying level into the forest below the canopy is a crash
  sim.slot(0).spec.position = Vec3(forest.x() - 60, forest.y(), -(t.contact_height(forest.x() - 60, forest.y()) + 4));
  sim.reset();
  auto& v = sim.slot(0);
  v.mode = FlightMode::Velocity;
  v.setpoint.velocity = Vec3(5, 0, 0);
  bool tree_crash = false;
  for (int k = 0; k < 500 * 20 && !v.vehicle->crashed; ++k) sim.step();
  tree_crash = v.vehicle->crash_reason == "flew into the trees";
  std::printf("  forest: %s\n", v.vehicle->crash_reason.c_str());
  EXPECT_TRUE(tree_crash);
  // camera over the lake sees water
  sim.slot(0).spec.position = Vec3(400, 400, -60);
  sim.reset();
  sim.slot(0).vehicle->state.q = quat_from_euler(0, deg2rad(-90), 0);
  sim.render_camera(0, cam, img);
  int water = 0;
  for (int id : img.object_id) water += id == -4;
  EXPECT_TRUE(water > 1100);
}

TEST_CASE("open world: scenario, generators on the ground, missions") {
  Simulation sim;
  std::string err;
  EXPECT_TRUE(sim.load_scenario_file(data_dir() + "/scenarios/general_open_world.json", &err));
  if (!err.empty()) std::printf("  %s\n", err.c_str());
  const Terrain* t = sim.terrain();
  EXPECT_TRUE(t != nullptr);
  if (!t) return;
  EXPECT_NEAR(t->params().size, 6000.0, 1e-9);
  int buildings = 0, floating = 0, turbines = 0;
  for (const auto& o : sim.scene.objects) {
    if (o.group == "town/buildings" || o.group == "countryside/farms") {
      ++buildings;
      const double bottom = -(o.center.z() + o.half_extents.z());
      if (bottom > t->ground_height(o.center.x(), o.center.y()) + 0.01) ++floating;
    }
    turbines += o.name.rfind("turbine_tower_", 0) == 0;
  }
  std::printf("  %zu objects, %d buildings, %d wind turbines\n", sim.scene.objects.size(), buildings, turbines);
  EXPECT_TRUE(buildings > 200);
  EXPECT_TRUE(floating == 0);
  EXPECT_TRUE(turbines == 6);
  // the town square helipad sits on the level town site
  EXPECT_NEAR(t->ground_height(947.5, 947.5), t->flat_height("town"), 1e-3);
  // parked vehicles are on the ground, the aircraft starts 120 m above it
  EXPECT_TRUE(sim.slot(1).vehicle->on_ground && sim.slot(2).vehicle->on_ground);
  EXPECT_NEAR(sim.height_above_ground(sim.slot(0).vehicle->state.pos), 120.0, 1e-6);
  // fly every mission for 10 minutes
  std::vector<WaypointPilot> pilots;
  for (size_t i = 0; i < sim.num_vehicles(); ++i) pilots.push_back(WaypointPilot::from_mission(sim, i));
  double min_agl[3] = {1e9, 1e9, 1e9};
  for (int k = 0; k < 600 * 50; ++k) {
    for (size_t i = 0; i < pilots.size(); ++i) pilots[i].update(sim, i);
    sim.step(10);
    if (sim.time() > 30)
      for (int i = 0; i < 3; ++i) min_agl[i] = std::min(min_agl[i], sim.height_above_ground(sim.slot(static_cast<size_t>(i)).vehicle->state.pos));
  }
  for (size_t i = 0; i < 3; ++i) {
    const auto& v = *sim.slot(i).vehicle;
    std::printf("  %s: %s, waypoint %zu, lowest %.1f m above ground\n", v.name.c_str(),
                v.crashed ? v.crash_reason.c_str() : "ok", pilots[i].current, min_agl[i]);
    EXPECT_TRUE(!v.crashed);
  }
  EXPECT_TRUE(min_agl[0] > 50.0);    // patrol aircraft kept clear of hills and trees
  EXPECT_TRUE(min_agl[2] > 15.0);    // survey drone too
  // the delivery drone landed on the town square
  const auto& d = *sim.slot(1).vehicle;
  EXPECT_TRUE(pilots[1].finished && d.on_ground);
  EXPECT_NEAR((Vec2(d.state.pos.x(), d.state.pos.y()) - Vec2(947.5, 947.5)).norm(), 0.0, 3.0);
  EXPECT_TRUE(pilots[0].current >= 4);   // the patrol is well into its loop
}

TEST_CASE("flat worlds are unchanged: no terrain, plane at zero") {
  Simulation sim;
  EXPECT_TRUE(sim.load_scenario_file(data_dir() + "/scenarios/general_airfield.json"));
  EXPECT_TRUE(sim.terrain() == nullptr);
  EXPECT_NEAR(sim.height_above_ground(Vec3(10, 10, -7)), 7.0, 1e-12);
  EXPECT_NEAR(sim.slot(1).vehicle->ground_z, 0.0, 0.0);
}

TEST_MAIN()
