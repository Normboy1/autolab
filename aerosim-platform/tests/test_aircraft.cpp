#include <FGFDMExec.h>
#include <models/FGAtmosphere.h>

#include <Eigen/Geometry>
#include <array>
#include <cmath>
#include <numbers>

#include "asp/aircraft.hpp"
#include "asp/orbit.hpp"
#include "common.hpp"

namespace {
using namespace asp;
void fly(Aircraft& a, double seconds) {
  const auto n = static_cast<long>(std::llround(seconds * a.rate_hz()));
  for (long i = 0; i < n; ++i) a.step();
}
}  // namespace

TEST(Aircraft, StartsInSteadyFlight) {
  VERIFIES("AIR-001,AIR-002");
  for (const std::array<double, 3>& wind : {std::array<double, 3>{0, 0, 0}, {5, 0, 0}, {-12, 9, 0}, {0, -15, 0}}) {
    AircraftSpec spec = cessna();
    spec.wind_mps = wind;
    Aircraft a(spec, kData);
    EXPECT_NEAR(a.state().tas, 55.0, 0.05);
    for (int i = 0; i < 10; ++i) {
      fly(a, 1.0);
      const VehicleState s = a.state();
      EXPECT_NEAR(s.alt, 1500.0, 5.0) << "wind " << wind[0] << " " << wind[1];
      EXPECT_NEAR(s.tas, 55.0, 0.5) << "wind " << wind[0] << " " << wind[1];
    }
  }
}

TEST(Aircraft, IsCarriedByTheWind) {
  VERIFIES("AIR-004");
  AircraftSpec spec = cessna();
  spec.wind_mps = {10, 0, 0};  // from the south, flying east
  Aircraft windy(spec, kData), calm(cessna(), kData);
  fly(windy, 20);
  fly(calm, 20);
  EXPECT_NEAR((windy.state().lat - calm.state().lat) * 6.37e6, 200.0, 4.0);
  EXPECT_NEAR(windy.state().wind_n, 10.0, 1e-9);
}

TEST(Aircraft, AnswersTheControls) {
  VERIFIES("AIR-001");
  const auto after = [](Controls c, double seconds = 1.0) {
    Aircraft a(cessna(), kData);
    a.set_controls(c);
    fly(a, seconds);
    return a.state();
  };
  const VehicleState still = after({});
  EXPECT_GT(after({-0.2, 0, 0, 0}).pitch, still.pitch + 0.03);  // stick back: nose up
  EXPECT_LT(after({-0.2, 0, 0, 0}).elevator_pos, still.elevator_pos - 0.03);
  EXPECT_GT(after({0, 0.2, 0, 0}).roll, still.roll + 0.05);     // stick right: right wing down
  EXPECT_LT(after({0, 0, 0, -0.5}, 3.0).tas, still.tas - 0.3);
  EXPECT_LE(after({0, 0, 0, 1.0}).throttle, 1.0);
}

TEST(Aircraft, StateIsConsistent) {
  VERIFIES("AIR-001");
  // JSBSim gives position and attitude in several forms. They must describe the same thing under this project's frame definitions.
  bool turned = false, unturned = false;  // JSBSim's quaternion comes with either sign; both must have been seen
  for (const double heading : {0.0, 60.0, 90.0, 150.0, 200.0, 270.0, 330.0}) {
    AircraftSpec spec = cessna();
    spec.heading_deg = heading;
    Aircraft a(spec, kData);
    a.set_controls({-0.2, 0.15, 0, 0});
    fly(a, 3.0);
    const VehicleState s = a.state();
    const Geodetic g = to_geodetic(eci_to_ecef({s.rx, s.ry, s.rz}, s.t));
    EXPECT_NEAR(g.lat, s.lat, 1e-9);
    EXPECT_NEAR(g.lon, s.lon, 1e-9);
    EXPECT_NEAR(g.alt, s.alt, 0.01);
    const auto turn = [](double angle, const Vec3& axis) { return Eigen::AngleAxisd(angle, axis); };
    const double sidereal = s.lon + earth::kOmega * s.t;
    const Eigen::Quaterniond ned = turn(sidereal, Vec3::UnitZ()) * turn(-s.lat - std::numbers::pi / 2, Vec3::UnitY());
    const Eigen::Quaterniond body = ned * turn(s.yaw, Vec3::UnitZ()) * turn(s.pitch, Vec3::UnitY()) * turn(s.roll, Vec3::UnitX());
    EXPECT_LT(body.angularDistance(Eigen::Quaterniond(s.qw, s.qx, s.qy, s.qz)), 1e-6);
    EXPECT_GE(s.qw, 0.0);
    EXPECT_NEAR(std::remainder(s.yaw - heading * std::numbers::pi / 180, 2 * std::numbers::pi), 0.0, 0.5);  // it is banking, so it has turned a little
    (body.w() < 0 ? turned : unturned) = true;
  }
  EXPECT_TRUE(turned);
  EXPECT_TRUE(unturned);
}

TEST(Aircraft, AirMatchesStandardAtmosphere) {
  VERIFIES("AIR-003");
  // US Standard Atmosphere, 1976, table I: geometric height m, K, Pa, kg/m3. Read through an aircraft that can fly there.
  struct Row {
    double h, temperature, pressure, rho;
    const char* model;
    double speed;
  };
  const Row table[] = {{1000, 281.651, 8.9876e4, 1.1117, "c172x", 54},     {2000, 275.154, 7.9501e4, 1.0066, "c172x", 57},
                       {5000, 255.676, 5.4048e4, 7.3643e-1, "737", 200},   {10000, 223.252, 2.6499e4, 4.1351e-1, "737", 230},
                       {15000, 216.650, 1.2111e4, 1.9476e-1, "B747", 250}, {20000, 216.650, 5.5293e3, 8.8910e-2, "", 0}};
  double worst = 0;
  for (const Row& row : table) {
    VehicleState s;
    if (row.speed > 0) {
      AircraftSpec spec = cessna();
      spec.model = row.model;
      spec.alt_m = row.h;
      spec.airspeed_mps = row.speed;
      s = Aircraft(spec, kData).state();
    } else {  // no civilian aircraft here can hold level flight at 20 km, so ask JSBSim's atmosphere itself
      JSBSim::FGFDMExec f;
      const double feet = row.h / 0.3048;
      s.temperature = f.GetAtmosphere()->GetTemperature(feet) / 1.8;
      s.pressure = f.GetAtmosphere()->GetPressure(feet) * 47.88025898;
      s.rho = f.GetAtmosphere()->GetDensity(feet) * 515.378818393;
    }
    worst = std::max({worst, std::abs(s.temperature / row.temperature - 1), std::abs(s.pressure / row.pressure - 1), std::abs(s.rho / row.rho - 1)});
    EXPECT_NEAR(s.temperature / row.temperature, 1.0, 0.002) << row.h;
    EXPECT_NEAR(s.pressure / row.pressure, 1.0, 0.002) << row.h;
    EXPECT_NEAR(s.rho / row.rho, 1.0, 0.002) << row.h;
  }
  RecordProperty("worst_percent", std::to_string(100 * worst));
}

TEST(Aircraft, TurbulenceFollowsTheSeed) {
  VERIFIES("AIR-004");
  const auto after = [](int seed, int severity) {
    AircraftSpec spec = cessna();
    spec.turbulence = severity;
    spec.seed = seed;
    Aircraft a(spec, kData);
    fly(a, 5.0);
    return a.state();
  };
  const VehicleState a = after(1, 3), same = after(1, 3), other = after(2, 3), calm = after(1, 0);
  for (const Field& f : kFields) EXPECT_EQ(a.*f.value, same.*f.value) << f.name;
  EXPECT_NE(a.rx, other.rx);
  EXPECT_NE(a.wind_n, 0.0);
  EXPECT_EQ(calm.wind_n, 0.0);
}

TEST(Aircraft, SmallerStepsConverge) {
  VERIFIES("AIR-005");
  const auto at = [](std::uint32_t rate) {
    AircraftSpec spec = cessna();
    spec.rate_hz = rate;
    Aircraft a(spec, kData);
    a.set_controls({-0.3, 0, 0, 0});
    fly(a, 10.0);
    return a.state();
  };
  const VehicleState a = at(60), b = at(120), c = at(240);
  const double coarse = std::abs(a.alt - b.alt), fine = std::abs(b.alt - c.alt);
  RecordProperty("altitude_60_120_m", std::to_string(coarse));
  RecordProperty("altitude_120_240_m", std::to_string(fine));
  EXPECT_LT(fine, coarse);
  EXPECT_LT(fine, 1.0);
}

TEST(Aircraft, StopsAtTheGround) {
  VERIFIES("AIR-006");
  Scenario s = mixed(60);
  AircraftSpec low = cessna();
  low.alt_m = 30;
  low.inputs = {{0.0, {0.3, 0, 0, -1}}};
  s.vehicles = {{"low", low}};
  Engine e(s, kData, 1);
  Sample last;
  e.run_to(s.moments(), [&](const Sample& x) { last = x; });
  EXPECT_EQ(last.status, Status::Ended);
  EXPECT_LT(last.state.alt, 3.0);
  EXPECT_GT(last.state.alt, -2.0);
  EXPECT_LT(last.state.t, 30.0);
}

TEST(Aircraft, LeavesNoFilesBehind) {
  namespace fs = std::filesystem;
  const fs::path before = fs::current_path(), empty = fs::temp_directory_path() / ("asp_no_files_" + std::to_string(std::random_device{}()));
  fs::remove_all(empty);
  fs::create_directory(empty);
  fs::current_path(empty);
  AircraftSpec spec = cessna();
  spec.model = "c172p";  // its file asks JSBSim for a CSV
  fly(*std::make_unique<Aircraft>(spec, kData), 1.0);
  const bool clean = fs::is_empty(empty);
  fs::current_path(before);
  fs::remove_all(empty);
  EXPECT_TRUE(clean);
}

TEST(Aircraft, SaysWhatIsWrong) {
  AircraftSpec none = cessna(), slow = cessna();
  none.model = "no_such_aircraft";
  slow.airspeed_mps = 10;
  EXPECT_THROW(Aircraft(none, kData), Error);
  EXPECT_THROW(Aircraft(slow, kData), Error);
  EXPECT_THROW(Aircraft(cessna(), "/nowhere"), Error);
}
