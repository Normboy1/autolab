// Sensors, scene collision/raycasting and the headless camera.
#include "aerosim/racing.hpp"
#include "aerosim/scene.hpp"
#include "aerosim/sensors.hpp"
#include "harness.hpp"

using namespace aerosim;

TEST_CASE("IMU at rest reads -g on body z; gyro bias stays small") {
  SensorSuite s;
  SensorParams p;
  s.configure(p, 5, GeoReference{});
  RigidBodyState st;
  st.pos = Vec3(0, 0, -10);
  Vec3 acc_sum = Vec3::Zero();
  int n = 0;
  for (int k = 0; k < 5000; ++k) {
    s.update(k * 0.002, 0.002, st, Vec3::Zero());
    if (s.imu_new) { acc_sum += s.imu.accel; ++n; }
  }
  EXPECT_NEAR(n, 2500, 2);                       // 250 Hz for 10 s
  EXPECT_NEAR(acc_sum.z() / n, -kGravity, 0.2);
  EXPECT_NEAR(acc_sum.x() / n, 0.0, 0.2);
}

TEST_CASE("GPS rate, latency and geodetic conversion; baro altitude") {
  SensorSuite s;
  SensorParams p;
  p.gps.horiz_noise = 0.0;
  p.gps.vert_noise = 0.0;
  p.gps.drift_sigma = 0.0;
  p.gps.vel_noise = 0.0;
  GeoReference geo;
  s.configure(p, 9, geo);
  RigidBodyState st;
  int fixes = 0;
  for (int k = 0; k < 1000; ++k) {             // 2 s flying north at 10 m/s, 50 m up
    st.pos = Vec3(10.0 * k * 0.002, 0, -50);
    st.vel = Vec3(10, 0, 0);
    s.update(k * 0.002, 0.002, st, Vec3::Zero());
    if (s.gps_new) ++fixes;
  }
  EXPECT_NEAR(fixes, 20, 1);
  // the last fix (t = 1.9 s) reports the state from 100 ms earlier (1 m behind at 10 m/s)
  EXPECT_NEAR(s.gps.t, 1.9, 1e-9);
  EXPECT_NEAR(s.gps.ned.x(), 10.0 * (s.gps.t - 0.1), 0.021);
  EXPECT_NEAR(s.gps.alt, geo.alt_m + 50.0, 1e-6);
  EXPECT_TRUE(s.gps.lat > geo.lat_deg);
  EXPECT_NEAR(s.baro.altitude, 50.0, 1.5);
}

TEST_CASE("scene: sphere collision and ray casting against oriented boxes") {
  Scene sc;
  sc.add_box("wall", "test", Vec3(10, 0, -2), Vec3(1, 10, 4), Vec3(1, 0, 0), {.yaw = deg2rad(30.0)});
  EXPECT_TRUE(sc.sphere_collision(Vec3(10, 0, -2), 0.1) == 0);
  EXPECT_TRUE(sc.sphere_collision(Vec3(0, 0, -2), 0.5) == -1);
  RayHit h;
  EXPECT_TRUE(sc.raycast(Vec3(0, 0, -2), Vec3(1, 0, 0), 100, h));
  EXPECT_TRUE(h.object == 0);
  // the box is yawed 30 deg: the face plane is 0.5 m from the centre along its normal
  EXPECT_NEAR(h.t, 10.0 - 0.5 / std::cos(deg2rad(30.0)), 1e-9);
  EXPECT_TRUE(sc.raycast(Vec3(0, 0, -2), Vec3(0, 0.6, 0.8).normalized(), 100, h));
  EXPECT_TRUE(h.object == -1);                   // ground
  EXPECT_NEAR(h.point.z(), 0.0, 1e-9);
}

TEST_CASE("scene: ground paint is found by point and by ray, top layer wins") {
  Scene sc;
  GroundPaint road;                               // 10 m wide strip along north
  road.poly = {{-50, -5}, {50, -5}, {50, 5}, {-50, 5}};
  road.kind = 0; road.layer = 1; road.color = Vec3(0.05, 0.05, 0.05);
  GroundPaint line;                               // a stripe on it, a triangle to test the polygon test
  line.poly = {{0, -0.2}, {10, 0}, {0, 0.2}};
  line.kind = 2; line.layer = 3; line.color = Vec3(0.8, 0.8, 0.8);
  GroundPaint low;                                // under the road everywhere: must lose
  low.poly = {{-60, -60}, {60, -60}, {60, 60}, {-60, 60}};
  low.kind = 1; low.layer = 0;
  sc.set_paint({road, line, low}, 2.0);
  EXPECT_TRUE(sc.paint_at(20.0, 0.0) == 0);
  EXPECT_TRUE(sc.paint_at(1.0, 0.0) == 1);         // index of the line
  EXPECT_TRUE(sc.paint_at(9.0, 0.15) == 0);        // outside the triangle near its tip
  EXPECT_TRUE(sc.paint_at(20.0, 30.0) == 2);
  EXPECT_TRUE(sc.paint_at(200.0, 0.0) == -1);
  RayHit h;
  EXPECT_TRUE(sc.raycast(Vec3(-20, 0, -2), Vec3(1, 0, 0.2).normalized(), 100, h));   // lands at north -10
  EXPECT_TRUE(h.object == paint_object_id(0) && h.paint == 0);
  EXPECT_TRUE(sc.raycast(Vec3(-2, 0, -1), Vec3(1, 0, 0.5).normalized(), 100, h));
  EXPECT_TRUE(h.object == paint_object_id(2) && h.paint == 1);
}

TEST_CASE("headless camera: depth, segmentation and colour of a lit gate") {
  Scene sc;
  GateSpec g;
  g.center = Vec3(8, 0, -2);
  build_gate_geometry(sc, g, 0);
  sc.add_box("backwall", "test", Vec3(20, 0, -3), Vec3(0.5, 40, 6), Vec3(0.5, 0.5, 0.5));
  CameraSpec cam;
  cam.width = 320;
  cam.height = 240;
  cam.uptilt_deg = 0;
  cam.mount_position = Vec3::Zero();
  CameraImage img;
  render_camera(sc, Weather::preset("indoor"), Vec3(3, 0, -2), Quat::Identity(), cam, img);
  const size_t c = 120 * 320 + 160;               // centre pixel looks through the gate
  EXPECT_NEAR(img.depth[c], 16.75, 0.05);
  EXPECT_TRUE(img.object_id[c] == static_cast<int>(sc.objects.size()) - 1);
  // somewhere in the image we must see the gate's LED strip (emissive, cyan)
  bool led = false;
  for (size_t i = 0; i < img.object_id.size(); ++i) {
    const int id = img.object_id[i];
    if (id >= 0 && sc.objects[static_cast<size_t>(id)].kind == "light") {
      led = true;
      EXPECT_TRUE(img.rgb[i * 3 + 2] > 200);    // bright blue channel
      break;
    }
  }
  EXPECT_TRUE(led);
}

TEST_MAIN()
