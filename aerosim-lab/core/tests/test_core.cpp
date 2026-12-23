// Core engine: math, clock, rigid body integrator, environment.
#include "aerosim/clock.hpp"
#include "aerosim/environment.hpp"
#include "aerosim/rigid_body.hpp"
#include "harness.hpp"

using namespace aerosim;

TEST_CASE("euler <-> quaternion round trip") {
  for (double r : {-1.0, 0.0, 0.7})
    for (double p : {-0.6, 0.0, 0.4})
      for (double y : {-2.5, 0.0, 3.0}) {
        const Vec3 e = euler_from_quat(quat_from_euler(r, p, y));
        EXPECT_NEAR(e.x(), r, 1e-12);
        EXPECT_NEAR(e.y(), p, 1e-12);
        EXPECT_NEAR(e.z(), y, 1e-12);
      }
}

TEST_CASE("fixed-step clock is frame-rate independent") {
  SimClock a(0.002), b(0.002);
  int na = 0, nb = 0;
  for (int i = 0; i < 600; ++i) na += a.steps_for_frame(1.0 / 60.0);     // 10 s at 60 fps
  for (int i = 0; i < 1440; ++i) nb += b.steps_for_frame(1.0 / 144.0);   // 10 s at 144 fps
  EXPECT_TRUE(std::abs(na - 5000) <= 1);
  EXPECT_TRUE(std::abs(nb - 5000) <= 1);
  a.pause();
  EXPECT_TRUE(a.steps_for_frame(1.0) == 0);
  a.resume();
  a.set_time_scale(4.0);
  EXPECT_TRUE(a.steps_for_frame(0.01) == 20);
}

TEST_CASE("free fall matches the analytic solution") {
  RigidBodyState s;
  MassProperties m;
  m.mass = 2.0;
  auto none = [](const RigidBodyState&) { return Wrench{}; };
  for (int i = 0; i < 1000; ++i) rk4_step(s, m, none, 0.002);
  EXPECT_NEAR(s.pos.z(), 0.5 * kGravity * 4.0, 1e-9);
  EXPECT_NEAR(s.vel.z(), kGravity * 2.0, 1e-9);
}

TEST_CASE("torque-free tumbling conserves energy and angular momentum") {
  RigidBodyState s;
  s.omega = Vec3(0.1, 4.0, 0.05);      // near the intermediate axis: Dzhanibekov flips
  MassProperties m;
  m.inertia = Vec3(0.02, 0.03, 0.05).asDiagonal();
  auto none = [](const RigidBodyState&) { Wrench w; w.force_world = Vec3(0, 0, -kGravity); return w; };
  const Vec3 L0 = s.q * (m.inertia * s.omega);
  const double E0 = 0.5 * s.omega.dot(m.inertia * s.omega);
  for (int i = 0; i < 20000; ++i) rk4_step(s, m, none, 0.0005);
  const Vec3 L1 = s.q * (m.inertia * s.omega);
  const double E1 = 0.5 * s.omega.dot(m.inertia * s.omega);
  EXPECT_NEAR((L1 - L0).norm(), 0.0, 1e-6);
  EXPECT_NEAR(E1, E0, 1e-6);
  EXPECT_NEAR(s.q.norm(), 1.0, 1e-12);
}

TEST_CASE("ISA atmosphere and wind turbulence statistics") {
  EXPECT_NEAR(Atmosphere::density(0.0), 1.225, 0.001);
  EXPECT_NEAR(Atmosphere::altitude_from_pressure(Atmosphere::pressure(1500.0)), 1500.0, 0.01);
  Weather w = Weather::preset("windy");
  WindField f(w, 42);
  double sum = 0, sum2 = 0;
  const int n = 200000;
  for (int i = 0; i < n; ++i) {
    f.update(0.01);
    const double x = f.velocity().x() - w.wind.x();
    sum += x;
    sum2 += x * x;
  }
  const double sd = std::sqrt(sum2 / n - (sum / n) * (sum / n));
  EXPECT_NEAR(sd, w.turbulence, 0.25 * w.turbulence);
  EXPECT_TRUE(Weather::preset("indoor").indoor);
}

TEST_MAIN()
