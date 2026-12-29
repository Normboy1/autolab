#include <FGFDMExec.h>
#include <initialization/FGInitialCondition.h>
#include <models/FGPropagate.h>

#include <cmath>
#include <numbers>

#include "asp/orbit.hpp"
#include "common.hpp"

namespace {
using namespace asp;
constexpr double kPi = std::numbers::pi;
constexpr double kDeg = kPi / 180.0;
const Elements kStation{6778137.0, 0.001, 51.6 * kDeg, 30 * kDeg, 40 * kDeg, 50 * kDeg};

double period(double a) { return 2.0 * kPi * std::sqrt(a * a * a / earth::kMu); }
OrbitState fly(OrbitState s, double seconds, double dt, bool j2) {
  const auto n = static_cast<long>(std::llround(seconds / dt));
  for (long i = 0; i < n; ++i) s = rk4(s, dt, j2);
  return s;
}
}  // namespace

TEST(Orbit, MatchesTwoBodySolution) {
  VERIFIES("ORB-001");
  const OrbitState start = to_state(kStation);
  const double t = std::floor(10.0 * period(kStation.a));
  const double error = (fly(start, t, 1.0, false).r - kepler(start, t).r).norm();
  RecordProperty("error_m", std::to_string(error));
  EXPECT_LT(error, 1.0);
}

TEST(Orbit, IsFourthOrder) {
  VERIFIES("ORB-001");
  const OrbitState start = to_state(kStation);
  const auto error = [&](double dt) { return (fly(start, 4800, dt, false).r - kepler(start, 4800).r).norm(); };
  const double order = std::log2(error(40) / error(20));
  RecordProperty("order", std::to_string(order));
  EXPECT_NEAR(order, 4.0, 0.3);
}

TEST(Orbit, KeplerReturnsAfterOnePeriod) {
  for (const double e : {0.0, 0.1, 0.74, 0.94}) {
    Elements el = kStation;
    el.a = 60e6;
    el.e = e;
    const OrbitState s = to_state(el);
    EXPECT_LT((kepler(s, period(el.a)).r - s.r).norm(), 0.01) << e;
    EXPECT_LT((kepler(kepler(s, 1234.5), -1234.5).r - s.r).norm(), 0.01) << e;
  }
}

TEST(Orbit, NodeDriftMatchesTheory) {
  VERIFIES("ORB-002");
  // Averaged over whole orbits, because the node also wobbles within each one.
  const OrbitState start = to_state(kStation);
  const double n = std::sqrt(earth::kMu / std::pow(kStation.a, 3));
  const double p = kStation.a * (1 - kStation.e * kStation.e);
  // The mean semi-major axis is what the theory wants; it is taken from the time between crossings of the equator.
  OrbitState s = start;
  double first_t = -1, last_t = 0, first_node = 0, last_node = 0;
  int crossings = 0;
  for (int i = 0; i < 90000; ++i) {
    const OrbitState b = rk4(s, 1.0, true);
    if (s.r.z() < 0 && b.r.z() >= 0) {
      const double part = s.r.z() / (s.r.z() - b.r.z());
      last_t = i + part;
      last_node = to_elements(b).raan;
      if (crossings++ == 0) {
        first_t = last_t;
        first_node = last_node;
      }
    }
    s = b;
  }
  const double measured = (last_node - first_node) / (last_t - first_t);
  const double theory = -1.5 * n * earth::kJ2 * std::pow(earth::kA / p, 2) * std::cos(kStation.i);
  RecordProperty("measured_deg_per_day", std::to_string(measured * 86400 / kDeg));
  RecordProperty("theory_deg_per_day", std::to_string(theory * 86400 / kDeg));
  EXPECT_GT(crossings, 10);
  EXPECT_NEAR(measured / theory, 1.0, 0.01);
}

TEST(Orbit, ConservesEnergy) {
  VERIFIES("ORB-003");
  const OrbitState start = to_state(kStation);
  const OrbitState end = fly(start, std::floor(10 * period(kStation.a)), 1.0, true);
  const double change = std::abs(energy(end, true) / energy(start, true) - 1.0);
  std::ostringstream o;
  o << change;
  RecordProperty("relative_change", o.str());
  EXPECT_LT(change, 1e-9);
}

TEST(Orbit, GravityIsTheSlopeOfTheEnergy) {
  VERIFIES("ORB-003");
  const Vec3 r(4.1e6, -3.2e6, 4.4e6);
  Vec3 slope;
  for (int i = 0; i < 3; ++i) {
    const Vec3 d = 10.0 * Vec3::Unit(i);
    slope[i] = -(energy({r + d, Vec3::Zero()}, true) - energy({r - d, Vec3::Zero()}, true)) / 20.0;
  }
  EXPECT_LT((gravity(r, true) - slope).norm(), 1e-7);
}

TEST(Orbit, AgreesWithJsbsim) {
  VERIFIES("ORB-004");
  // JSBSim's "ball" in the same orbit: other code, other integrator, same physics. Started from JSBSim's own state.
  JSBSim::FGFDMExec f;
  f.SetDebugLevel(0);
  f.SetRootDir(SGPath(kData));
  f.SetAircraftPath(SGPath("aircraft"));
  f.SetEnginePath(SGPath("engine"));
  f.SetSystemsPath(SGPath("systems"));
  ASSERT_TRUE(f.LoadModel("ball"));
  f.DisableOutput();
#ifdef _WIN32
  f.SetOutputFileName(0, "NUL");
#else
  f.SetOutputFileName(0, "/dev/null");
#endif
  f.Setdt(0.05);
  const auto ic = f.GetIC();
  ic->SetAltitudeASLFtIC(800000.0 / 0.3048);  // high enough for JSBSim's air drag not to matter
  ic->SetGeodLatitudeDegIC(10.0);
  ic->SetPsiDegIC(40.0);
  ic->SetUBodyFpsIC(7100.0 / 0.3048);
  ASSERT_TRUE(f.RunIC());
  const auto state = [&] {
    OrbitState s;
    for (int i = 0; i < 3; ++i) {
      s.r[i] = f.GetPropagate()->GetInertialPosition(i + 1) * 0.3048;
      s.v[i] = f.GetPropagate()->GetInertialVelocity(i + 1) * 0.3048;
    }
    return s;
  };
  OrbitState mine = state();
  const Vec3 origin = mine.r;
  for (int i = 0; i < 30000; ++i) {
    ASSERT_TRUE(f.Run());
    mine = rk4(mine, 0.05, true);
  }
  const double difference = (state().r - mine.r).norm();
  RecordProperty("difference_m", std::to_string(difference));
  EXPECT_GT((mine.r - origin).norm(), 5e6);
  EXPECT_LT(difference, 100.0);
}

TEST(Orbit, ElementsThereAndBack) {
  for (const Elements& e : {kStation, Elements{26600e3, 0.74, 63.4 * kDeg, 100 * kDeg, 270 * kDeg, 10 * kDeg}, Elements{42164e3, 0, 0, 0, 0, 1.0},
                            Elements{7000e3, 0.01, 0, 0, 1.0, 2.0}, Elements{7000e3, 0, 1.0, 2.0, 0, 3.0}}) {
    const OrbitState s = to_state(e);
    const OrbitState b = to_state(to_elements(s));
    EXPECT_LT((s.r - b.r).norm(), 0.01);
    EXPECT_LT((s.v - b.v).norm(), 1e-5);
  }
}

TEST(Orbit, GeodeticThereAndBack) {
  VERIFIES("ORB-005");
  double worst = 0;
  for (double lat = -90; lat <= 90; lat += 2.5) {
    for (const double lon : {-180.0, -83.0, 0.0, 145.0}) {
      for (const double alt : {-100.0, 0.0, 12000.0, 400e3, 2000e3}) {
        const Geodetic g{lat * kDeg, lon * kDeg, alt};
        const Geodetic b = to_geodetic(to_ecef(g));
        worst = std::max(worst, (to_ecef(b) - to_ecef(g)).norm());
        EXPECT_NEAR(b.alt, alt, 1e-3) << lat << " " << alt;
        EXPECT_NEAR(b.lat, g.lat, 1e-10);
      }
    }
  }
  std::ostringstream o;
  o << worst;
  RecordProperty("worst_m", o.str());
  EXPECT_LT(worst, 1e-3);
  EXPECT_NEAR(to_ecef({0, 0, 0}).x(), 6378137.0, 1e-6);
  EXPECT_NEAR(to_ecef({kPi / 2, 0, 0}).z(), 6356752.3142, 1e-3);  // published polar radius
}

TEST(Orbit, SpacecraftFacesTheEarth) {
  SpacecraftSpec spec;
  spec.a_km = 6778.137;
  spec.e = 0.001;
  spec.i_deg = 51.6;
  Spacecraft s(spec);
  for (int i = 0; i < 2000; ++i) s.step();
  const VehicleState x = s.state();
  EXPECT_DOUBLE_EQ(x.t, 100.0);
  const Eigen::Quaterniond eci_to_body = Eigen::Quaterniond(x.qw, x.qx, x.qy, x.qz).conjugate();
  const Vec3 down = eci_to_body * Vec3(-x.rx, -x.ry, -x.rz).normalized();
  const Vec3 ahead = eci_to_body * Vec3(x.vx, x.vy, x.vz).normalized();
  EXPECT_NEAR(down.z(), 1.0, 1e-12);
  EXPECT_GT(ahead.x(), 0.9999);
}
