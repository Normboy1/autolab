// Vehicle physics: cross-validation against flightsim, controllers, fixed wing.
#include <cmath>
#include <fstream>
#include <limits>
#include <nlohmann/json.hpp>

#include "aerosim/config.hpp"
#include "aerosim/control.hpp"
#include "aerosim/vehicle.hpp"
#include "harness.hpp"

using namespace aerosim;

static nlohmann::json reference() {
  std::ifstream f(data_dir() + "/validation/flightsim_reference.json");
  return nlohmann::json::parse(f);
}

static void crossval(const char* case_name, Multirotor& v) {
  const auto ref = reference();
  for (const auto& c : ref["cases"]) {
    if (c["name"] != case_name) continue;
    RigidBodyState s;
    s.pos = Vec3(0, 0, -30);
    s.q = quat_from_euler(0, 0, c["initial_yaw"].get<double>());
    v.reset(s, true);
    v.reset_actuator_state(false);        // flightsim starts with stopped rotors
    v.use_battery = false;
    const double uh = c["u_hover"].get<double>(), dt = c["dt"].get<double>();
    const Vec3 wind(c["wind"][0].get<double>(), c["wind"][1].get<double>(), c["wind"][2].get<double>());
    size_t k_s = 0;
    double max_err = 0.0;
    for (int k = 0; k < c["steps"].get<int>(); ++k) {
      std::vector<double> u(4);
      for (int i = 0; i < 4; ++i) u[static_cast<size_t>(i)] = clamp(uh + 0.02 * std::sin(k * 0.01 + i), 0.0, 1.0);
      v.set_actuators(u);
      v.step(dt, wind, 1.225);
      if ((k + 1) % 50 == 0) {
        const auto& sm = c["samples"][k_s++];
        for (int a = 0; a < 3; ++a) {
          max_err = std::max(max_err, std::abs(v.state.pos[a] - sm["pos"][static_cast<size_t>(a)].get<double>()));
          max_err = std::max(max_err, std::abs(v.state.vel[a] - sm["vel"][static_cast<size_t>(a)].get<double>()));
        }
      }
    }
    std::printf("  %s: max |error| vs flightsim over %zu samples = %.3g\n", case_name, k_s, max_err);
    EXPECT_TRUE(k_s == c["samples"].size());
    EXPECT_TRUE(max_err < 1e-8);
    return;
  }
  EXPECT_TRUE(false);
}

TEST_CASE("multirotor (ideal rotors) matches flightsim to machine precision") {
  MultirotorParams p;    // defaults equal flightsim's VehicleParams defaults
  p.ground_effect.enabled = false;   // flightsim has no ground effect
  Multirotor v(p);
  crossval("ideal_default", v);
}

TEST_CASE("X500 with measured UIUC prop table and rotor drag matches flightsim") {
  VehicleSpec spec = load_vehicle_file(data_dir() + "/vehicles/x500.json");
  spec.multirotor.ground_effect.enabled = false;
  Multirotor v(spec.multirotor);
  crossval("x500_measured_prop_rotor_drag", v);
}

TEST_CASE("ground effect: Cheeseman-Bennett and Sanchez-Cuevas thrust ratios") {
  GroundEffectParams g;
  const auto rotors = MultirotorParams::quad_x(0.25);
  const double R = 0.127;
  for (double zr : {0.75, 1.0, 1.5, 2.0, 3.0, 4.0}) {
    const double expect = 1.0 / (1.0 - 1.0 / (16.0 * zr * zr));
    EXPECT_NEAR(g.ratio(zr * R, R, rotors, 0), expect, 1e-12);
  }
  EXPECT_NEAR(g.ratio(std::numeric_limits<double>::infinity(), R, rotors, 0), 1.0, 0.0);
  EXPECT_NEAR(g.ratio(0.01, R, rotors, 0), 1.0 / (1.0 - 0.25), 1e-12);     // floored at z = R/2
  // Sanchez-Cuevas: quadrotor equation 4 with d the adjacent-rotor spacing and b the diagonal span
  GroundEffectParams sc;
  sc.model = "sanchez_cuevas";
  const double d = 0.25 * std::sqrt(2.0), b = 0.5;
  for (double zr : {1.0, 2.0, 3.0}) {
    const double z = zr * R;
    const double den = 1.0 - std::pow(R / (4 * z), 2) - R * R * z / std::pow(d * d + 4 * z * z, 1.5) -
                       0.5 * R * R * z / std::pow(2 * d * d + 4 * z * z, 1.5) -
                       2.0 * R * R * z / std::pow(b * b + 4 * z * z, 1.5) * 2.0;
    EXPECT_NEAR(sc.ratio(z, R, rotors, 0), 1.0 / den, 1e-12);
    EXPECT_TRUE(sc.ratio(z, R, rotors, 0) > g.ratio(z, R, rotors, 0));   // neighbours and body add lift
  }
  g.enabled = false;
  EXPECT_NEAR(g.ratio(0.2, R, rotors, 0), 1.0, 0.0);
}

TEST_CASE("ground effect raises thrust at the same rotor speed") {
  MultirotorParams p;
  p.ground_effect.gear_height = 0.0;          // clearance is then the rotor's height above the surface
  Multirotor v(p);
  RigidBodyState s;
  s.pos = Vec3(0, 0, -5);
  v.reset(s, true);
  v.reset_actuator_state(true);
  v.use_battery = false;
  v.set_actuators(std::vector<double>(4, 0.5));
  for (int k = 0; k < 2000; ++k) {           // let the motors reach steady speed (held in place)
    v.state.pos = s.pos;
    v.state.vel.setZero();
    v.step(0.002, Vec3::Zero(), 1.225);
  }
  const double t_far = v.thrusts()[0];
  const double R = 0.5 * p.prop_diameter;
  v.set_rotor_clearance(std::vector<double>(4, R));
  v.state.vel.setZero();
  v.step(0.002, Vec3::Zero(), 1.225);
  EXPECT_NEAR(v.thrusts()[0] / t_far, 1.0 / (1.0 - 1.0 / 16.0), 1e-3);
  EXPECT_NEAR(v.ground_effect_ratios()[0], 1.0 / (1.0 - 1.0 / 16.0), 1e-12);
}

static Multirotor make_x500() { return Multirotor(load_vehicle_file(data_dir() + "/vehicles/x500.json").multirotor); }

TEST_CASE("alt-hold hover holds altitude and attitude (X500)") {
  Multirotor v = make_x500();
  MultirotorController c(v);
  RigidBodyState s;
  s.pos = Vec3(0, 0, -10);
  v.reset(s, true);
  PilotInput in;
  in.throttle = 0.5;
  for (int k = 0; k < 5000; ++k) {
    v.set_actuators(c.update(v, FlightMode::AltHold, in, {}, 0.002));
    v.step(0.002, Vec3(3, 0, 0), 1.225);
  }
  EXPECT_NEAR(v.state.pos.z(), -10.0, 0.15);
  EXPECT_TRUE(rad2deg(tilt_of(v.state.q)) < 12.0);   // leaning into the 3 m/s wind
  EXPECT_TRUE(!v.crashed);
}

TEST_CASE("position mode flies to a target and settles (X500)") {
  Multirotor v = make_x500();
  MultirotorController c(v);
  RigidBodyState s;
  v.reset(s, false);
  Setpoint sp;
  sp.position = Vec3(20, -10, -8);
  sp.yaw = 1.0;
  for (int k = 0; k < 15000; ++k) {
    v.set_actuators(c.update(v, FlightMode::Position, {}, sp, 0.002));
    v.step(0.002, Vec3::Zero(), 1.225);
  }
  EXPECT_NEAR((v.state.pos - sp.position).norm(), 0.0, 0.1);
  EXPECT_NEAR(euler_from_quat(v.state.q).z(), 1.0, 0.05);
  EXPECT_TRUE(v.battery.soc() < 1.0 && v.battery.soc() > 0.9);
}

TEST_CASE("rate mode tracks a roll-rate command (racer5)") {
  Multirotor v(load_vehicle_file(data_dir() + "/vehicles/racer5.json").multirotor);
  MultirotorController c(v);
  c.gains.rate_expo = 0.0;
  RigidBodyState s;
  s.pos = Vec3(0, 0, -20);
  v.reset(s, true);
  PilotInput in;
  in.throttle = 0.3;
  in.roll = 0.5;                         // 270 deg/s
  for (int k = 0; k < 100; ++k) {        // 0.2 s
    v.set_actuators(c.update(v, FlightMode::Rate, in, {}, 0.002));
    v.step(0.002, Vec3::Zero(), 1.225);
  }
  EXPECT_NEAR(rad2deg(v.state.omega.x()), 270.0, 25.0);
}

TEST_CASE("landing on skids: gentle touchdown is safe, hard impact crashes") {
  Multirotor v = make_x500();
  RigidBodyState s;
  s.pos = Vec3(0, 0, -0.05);
  s.vel = Vec3(0, 0, 1.0);
  v.reset(s, true);
  v.set_actuators({0, 0, 0, 0});
  for (int k = 0; k < 200; ++k) v.step(0.002, Vec3::Zero(), 1.225);
  EXPECT_TRUE(!v.crashed && v.on_ground);
  s.pos = Vec3(0, 0, -20);
  s.vel = Vec3::Zero();
  v.reset(s, true);
  v.set_actuators({0, 0, 0, 0});
  for (int k = 0; k < 2000; ++k) v.step(0.002, Vec3::Zero(), 1.225);
  EXPECT_TRUE(v.crashed);
}

TEST_CASE("fixed wing: lift curve, stall and autopilot hold (Aerosonde)") {
  VehicleSpec spec = load_vehicle_file(data_dir() + "/vehicles/aerosonde.json");
  FixedWing v(spec.fixed_wing);
  double CL, CD, CLmax = 0, a_max = 0;
  for (double a = 0; a < 0.8; a += 0.005) {
    v.lift_drag(a, CL, CD);
    if (CL > CLmax) { CLmax = CL; a_max = a; }
  }
  EXPECT_TRUE(rad2deg(a_max) > 20 && rad2deg(a_max) < 30);   // stall near alpha0 = 27 deg
  FixedWingController c;
  c.gains = spec.fw_gains;
  RigidBodyState s;
  s.pos = Vec3(0, 0, -100);
  s.vel = Vec3(25, 0, 0);
  v.reset(s, true);
  Setpoint sp;
  sp.altitude = 100;
  sp.airspeed = 25;
  sp.heading = 0;
  const double dt = 0.002;
  double max_alt_err = 0;
  for (int k = 0; k < 60000; ++k) {        // 120 s
    if (k == 15000) sp.heading = deg2rad(90);
    if (k == 37500) sp.altitude = 130;
    v.set_actuators(c.update(v, FlightMode::Autopilot, {}, sp, Vec3::Zero(), dt));
    v.step(dt, Vec3::Zero(), 1.2);
    if (k < 37500 && k > 2500) max_alt_err = std::max(max_alt_err, std::abs(-v.state.pos.z() - 100));
  }
  const AirData a = air_data(v.state, Vec3::Zero());
  const double course = rad2deg(std::atan2(v.state.vel.y(), v.state.vel.x()));
  std::printf("  aerosonde: alt %.1f m, airspeed %.1f m/s, course %.1f deg, max alt error %.1f m\n", -v.state.pos.z(),
              a.airspeed, course, max_alt_err);
  EXPECT_TRUE(!v.crashed);
  EXPECT_NEAR(-v.state.pos.z(), 130.0, 3.0);
  EXPECT_NEAR(a.airspeed, 25.0, 2.0);
  EXPECT_NEAR(course, 90.0, 5.0);
  EXPECT_TRUE(max_alt_err < 8.0);
}

TEST_CASE("fixed wing takes off from a runway in stabilized mode") {
  VehicleSpec spec = load_vehicle_file(data_dir() + "/vehicles/aerosonde.json");
  FixedWing v(spec.fixed_wing);
  FixedWingController c;
  RigidBodyState s;
  v.reset(s, false);
  PilotInput in;
  in.throttle = 1.0;
  double max_alt = 0;
  for (int k = 0; k < 20000; ++k) {        // 40 s
    in.pitch = v.state.vel.x() > 22.0 ? 0.4 : 0.0;   // rotate at 22 m/s
    v.set_actuators(c.update(v, FlightMode::Stabilized, in, {}, Vec3::Zero(), 0.002));
    v.step(0.002, Vec3::Zero(), 1.225);
    max_alt = std::max(max_alt, -v.state.pos.z());
  }
  std::printf("  takeoff: altitude after 40 s %.1f m, ground speed %.1f m/s\n", -v.state.pos.z(), v.state.vel.norm());
  EXPECT_TRUE(!v.crashed);
  EXPECT_TRUE(max_alt > 30.0);
}

TEST_MAIN()
