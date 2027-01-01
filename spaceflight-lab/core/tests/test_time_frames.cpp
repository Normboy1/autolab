#include <random>

#include "common.hpp"
#include "spacelab/sky.hpp"

using namespace spacelab;
using namespace spacelab::test;

TEST(Time, ReadsWritesAndRefuses) {
  verifies("TIM-001");
  EXPECT_EQ(parse_time("1970-01-01T00:00:00").us, 0);
  EXPECT_EQ(parse_time("2000-01-01T12:00:00Z").us, 946'728'000'000'000);
  EXPECT_EQ(to_string(parse_time("2026-12-29T12:09:18.632160")), "2026-12-29T12:09:18.632160Z");
  EXPECT_EQ(to_string(parse_time("2024-02-29T23:59:59.999999") + 1e-6), "2024-03-01T00:00:00.000000Z");
  EXPECT_EQ(to_string(parse_time("1969-12-31T23:59:59.5")), "1969-12-31T23:59:59.500000Z");
  for (const char* bad : {"", "2026-12-29", "2026-02-29T00:00:00", "2026-13-01T00:00:00", "2026-01-01T24:00:00", "2026-01-01T00:00:60",
                          "2026-01-01 00:00:00", "2026-01-01T00:00:00.", "2026-01-01T00:00:00x", "2026-0a-01T00:00:00", "-026-01-01T00:00:00"}) {
    EXPECT_THROW((void)parse_time(bad), std::invalid_argument) << bad;
  }
}

TEST(Time, LeapSeconds) {
  verifies("TIM-001");
  EXPECT_EQ(leap_seconds(parse_time("2016-12-31T23:59:59")), 36);
  EXPECT_EQ(leap_seconds(parse_time("2017-01-01T00:00:00")), 37);
  EXPECT_EQ(leap_seconds(parse_time("2005-12-31T23:59:59")), 32);
}

TEST(Time, TerrestrialTimeAndUt1) {
  verifies("TIM-001");
  const Time j2000 = parse_time("2000-01-01T11:58:55.816");  // the moment J2000: noon in terrestrial time
  EXPECT_NEAR(centuries_tt(j2000) * 36525 * 86400, 0.0, 1e-6);
  EXPECT_NEAR(centuries_ut1(parse_time("2000-01-01T12:00:00"), 0.25) * 36525 * 86400, 0.25, 1e-9);
}

// The Earth's axis, seen from the ground, stands at (xp, -yp): that is how the published pole position is defined.
TEST(Frames, PositionOfThePole) {
  verifies("FRM-002");
  const Vec3 axis = teme_to_ecef(parse_time("2026-12-29T00:00:00"), {0.0, 1e-6, 2e-6}) * Vec3::UnitZ();
  EXPECT_NEAR(axis.x(), 1e-6, 1e-12);
  EXPECT_NEAR(axis.y(), -2e-6, 1e-12);
}

TEST(Frames, AgreeWithTheStandardLibrary) {
  verifies("FRM-001,SKY-001");
  auto f = open("reference/sky.csv");
  std::string line;
  std::getline(f, line);
  int rows = 0;
  double worst_gmst = 0, worst_frame = 0, worst_sun = 0, worst_moon = 0;
  while (std::getline(f, line)) {
    std::istringstream s(line);
    std::string cell;
    std::getline(s, cell, ',');
    const Time t = parse_time(cell);
    std::vector<double> v;
    while (std::getline(s, cell, ',')) v.push_back(std::stod(cell));
    ASSERT_EQ(v.size(), 17u);
    worst_gmst = std::max(worst_gmst, std::abs(std::remainder(gmst(t, v[0]) - v[1], 2 * kPi)));
    Mat3 m;
    m << v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10];
    worst_frame = std::max(worst_frame, Eigen::AngleAxisd(Mat3(j2000_to_teme(t) * m.transpose())).angle());
    const auto apart = [](const Vec3& a, const Vec3& b) { return std::atan2(a.cross(b).norm(), a.dot(b)); };
    const Vec3 sun(v[11], v[12], v[13]), moon(v[14], v[15], v[16]);
    worst_sun = std::max(worst_sun, apart(sun_position(t), sun));
    worst_moon = std::max(worst_moon, apart(moon_position(t), moon));
    EXPECT_NEAR(sun_position(t).norm() / sun.norm(), 1.0, 2e-4);
    EXPECT_NEAR(moon_position(t).norm() / moon.norm(), 1.0, 5e-3);
    ++rows;
  }
  EXPECT_EQ(rows, 30);
  EXPECT_LT(worst_gmst, 1e-9);                      // 7 mm on the ground
  EXPECT_LT(worst_frame, 0.02 / 3600 * kDeg);       // 0.7 m at the space station
  EXPECT_LT(worst_sun, 0.02 * kDeg);
  EXPECT_LT(worst_moon, 0.2 * kDeg);
  measured("frame error, arcseconds", worst_frame / kDeg * 3600);
  measured("Sun direction error, degrees", worst_sun / kDeg);
  measured("Moon direction error, degrees", worst_moon / kDeg);
}

TEST(Frames, EarthRotationTable) {
  verifies("FRM-002");
  const auto table = rotation();
  const Time t = parse_time("2026-12-29T00:00:00");
  EXPECT_DOUBLE_EQ(table.at(t).dut1, -0.1207915);
  EXPECT_NEAR(table.at(t).yp, 0.359510 / 3600 * kDeg, 1e-15);
  const double next = table.at(t + 86400).dut1;
  EXPECT_NEAR(table.at(t + 43200).dut1, 0.5 * (-0.1207915 + next), 1e-12);
  EXPECT_FALSE(table.covers(parse_time("2020-01-01T00:00:00")));
  EXPECT_EQ(table.at(parse_time("2020-01-01T00:00:00")).dut1, 0.0);
  for (const char* bad : {"", "DATE,MJD,X,Y,UT1\n", "2026-01-01,1,0,0,x\n2026-01-02,2,0,0,0\n", "2026-01-01,1,0,0,0\n2026-01-03,3,0,0,0\n",
                          "2026-01-01,1,0\n2026-01-02,1,0\n"}) {
    std::istringstream in(bad);
    EXPECT_THROW((void)EarthRotationTable::read(in), std::runtime_error) << bad;
  }
  std::istringstream leap("2016-12-31,57753,0,0,-0.4\n2017-01-01,57754,0,0,0.6\n2017-01-02,57755,0,0,0.6\n");
  EXPECT_NEAR(EarthRotationTable::read(leap).at(parse_time("2016-12-31T12:00:00")).dut1, -0.4, 1e-12);
}

TEST(Frames, GeodeticThereAndBack) {
  verifies("FRM-003");
  EXPECT_NEAR(to_geodetic({earth::kA, 0, 0}).alt, 0.0, 1e-6);
  EXPECT_NEAR(to_geodetic({0, 0, 6356752.314245}).alt, 0.0, 1e-5);
  EXPECT_NEAR(to_geodetic({0, 0, -7000000}).lat, -90 * kDeg, 1e-12);
  std::mt19937_64 rng(1);
  std::uniform_real_distribution<double> u(-1.0, 1.0);
  for (int i = 0; i < 2000; ++i) {
    const Geodetic g{u(rng) * kPi / 2, u(rng) * kPi, (u(rng) + 1.0) * 1e6};
    const Vec3 r = to_ecef(g);
    EXPECT_LT((to_ecef(to_geodetic(r)) - r).norm(), 1e-6);
  }
}

TEST(Sky, ShadowOfTheEarth) {
  verifies("SKY-002");
  const Vec3 sun(1.496e11, 0, 0);
  EXPECT_EQ(sunlight({7e6, 0, 0}, sun), 1.0);
  EXPECT_EQ(sunlight({-7e6, 0, 0}, sun), 0.0);
  EXPECT_EQ(sunlight({0, 7e6, 0}, sun), 1.0);
  EXPECT_NEAR(sunlight({-3.85e8, 0, 0}, sun), 0.0, 1e-12);  // the Moon in a lunar eclipse
  EXPECT_GT(sunlight({-1.6e9, 0, 0}, sun), 0.0);             // past the tip of the full shadow
  // The edge of the full and of the half shadow, from similar triangles.
  const double x = 7e6, Rs = 6.957e8, Re = earth::kA, D = 1.496e11;
  const double umbra = Re / std::cos(std::asin((Rs - Re) / D)) - x * std::tan(std::asin((Rs - Re) / D));
  const double penumbra = Re / std::cos(std::asin((Rs + Re) / D)) + x * std::tan(std::asin((Rs + Re) / D));
  EXPECT_EQ(sunlight({-x, umbra - 50, 0}, sun), 0.0);
  EXPECT_GT(sunlight({-x, umbra + 50, 0}, sun), 0.0);
  EXPECT_LT(sunlight({-x, penumbra - 50, 0}, sun), 1.0);
  EXPECT_EQ(sunlight({-x, penumbra + 50, 0}, sun), 1.0);
  double last = 0;
  for (double y = umbra; y < penumbra; y += 100) {
    const double now = sunlight({-x, y, 0}, sun);
    EXPECT_GE(now, last);
    last = now;
  }
}

TEST(Sky, AirDensity) {
  verifies("ATM-001");
  EXPECT_DOUBLE_EQ(air_density(400e3), 3.725e-12);
  EXPECT_NEAR(air_density(449.999e3) / air_density(450e3), 1.0, 0.03);
  double last = 1;
  for (double h = 150e3; h < 1500e3; h += 1e3) {
    EXPECT_LT(air_density(h), last * 1.01) << h;
    last = air_density(h);
  }
  EXPECT_EQ(air_density(2000e3), 0.0);
  EXPECT_THROW((void)air_density(149e3), std::domain_error);
  EXPECT_THROW((void)air_density(std::nan("")), std::domain_error);
}
