#include <map>

#include "common.hpp"
#include "spacelab/sky.hpp"

using namespace spacelab;
using namespace spacelab::test;

namespace {

Time tle_epoch(const std::string& line) {
  const int yy = std::stoi(line.substr(18, 2));
  return make_time(yy < 57 ? 2000 + yy : 1900 + yy, 1, 1, 0, 0, 0) + (std::stod(line.substr(20, 12)) - 1.0) * 86400.0;
}

double exponent_field(const std::string& s) {  // " 12345-3" means 0.12345e-3
  const std::string digits = s.substr(1, 5);
  return (s[0] == '-' ? -1.0 : 1.0) * std::stod("0." + digits) * std::pow(10.0, std::stoi(s.substr(6, 2)));
}

struct Difference {
  double total = 0, along = 0;
};
Difference compare(const State& a, const State& b) {
  const Vec3 d = a.r - b.r;
  return {d.norm(), d.dot(b.v.normalized())};
}

}  // namespace

// The published test set of the SGP4 model: 33 satellites, near and deep space, with some that must fail.
TEST(Sgp4, MatchesThePublishedResults) {
  verifies("ORB-001");
  std::map<int, std::pair<std::string, std::string>> tles;
  auto f = open("reference/SGP4-VER.TLE");
  std::string line, first;
  while (std::getline(f, line)) {
    if (line.starts_with("1 ")) first = line;
    if (line.starts_with("2 ")) tles[std::stoi(line.substr(2, 5))] = {first, line};
  }
  auto results = open("reference/tcppver.out");
  std::unique_ptr<Sgp4> model;
  int satellites = 0, points = 0, refused = 0;
  double worst = 0, worst_v = 0;
  while (std::getline(results, line)) {
    std::istringstream s(line);
    if (line.find("xx") != std::string::npos) {
      int id = 0;
      s >> id;
      const auto& [a, b] = tles.at(id);
      MeanElements e;
      e.epoch = tle_epoch(a);
      e.bstar = exponent_field(a.substr(53, 8));
      e.inclination = std::stod(b.substr(8, 8));
      e.raan = std::stod(b.substr(17, 8));
      std::string ecc = b.substr(26, 7);
      for (char& c : ecc) c = c == ' ' ? '0' : c;
      e.eccentricity = std::stod("0." + ecc);
      e.argp = std::stod(b.substr(34, 8));
      e.mean_anomaly = std::stod(b.substr(43, 8));
      e.mean_motion = std::stod(b.substr(52, 11));
      ++satellites;
      try {
        model = std::make_unique<Sgp4>(e);
      } catch (const std::runtime_error&) {
        model.reset();
        ++refused;
      }
      continue;
    }
    double minutes = 0, r[3] = {}, v[3] = {};
    if (!(s >> minutes >> r[0] >> r[1] >> r[2] >> v[0] >> v[1] >> v[2]) || !model) continue;
    const State now = model->at(model->epoch() + minutes * 60.0);
    worst = std::max(worst, (now.r - 1000.0 * Vec3(r[0], r[1], r[2])).norm());
    worst_v = std::max(worst_v, (now.v - 1000.0 * Vec3(v[0], v[1], v[2])).norm());
    ++points;
  }
  EXPECT_EQ(satellites, 33);
  EXPECT_GT(points, 600);
  EXPECT_LE(refused, 1);
  EXPECT_LT(worst, 0.05);  // m
  EXPECT_LT(worst_v, 1e-4);
  measured("points", points);
  measured("largest position error, m", worst);
}

TEST(Sgp4, ReportsDecayAndBadElements) {
  verifies("ORB-002");
  auto els = read_elements(read_all("snapshot/elements.json"));
  ASSERT_EQ(els.size(), 3u);
  EXPECT_EQ(els[0].name, "ISS (ZARYA)");
  EXPECT_EQ(els[0].catalog_number, 25544);
  els[0].bstar = 0.05;  // heavy drag
  EXPECT_THROW((void)Sgp4(els[0]).at(els[0].epoch + 60 * 86400.0), std::runtime_error);
  for (const char* bad : {"", "{}", "[{}]", "[1]", R"([{"OBJECT_NAME":"X"}])",
                          R"([{"OBJECT_NAME":"X","NORAD_CAT_ID":1,"EPOCH":"2026-01-01T00:00:00","MEAN_MOTION":0,"ECCENTRICITY":0,"INCLINATION":0,"RA_OF_ASC_NODE":0,"ARG_OF_PERICENTER":0,"MEAN_ANOMALY":0,"BSTAR":0}])"}) {
    EXPECT_THROW((void)read_elements(bad), std::runtime_error) << bad;
  }
}

TEST(Ephemeris, ReadsAndInterpolatesNasasFile) {
  verifies("ORB-003");
  const Ephemeris e = nasa();
  EXPECT_EQ(e.mass, 477610.0);
  EXPECT_EQ(e.drag_area, 1791.80);
  EXPECT_EQ(e.drag_coefficient, 1.20);
  EXPECT_EQ(to_string(e.start()), "2026-12-28T12:00:00.000000Z");
  EXPECT_LT((e.at(e.start()).r - e.states().front().r).norm(), 1e-6);
  EXPECT_LT((e.at(e.stop()).r - e.states().back().r).norm(), 1e-6);
  EXPECT_THROW((void)e.at(e.start() + -1), std::out_of_range);
  EXPECT_THROW((void)e.at(e.stop() + 1), std::out_of_range);
}

// Leaves out every second point of the published file and finds it again.
TEST(Ephemeris, InterpolationError) {
  verifies("ORB-003");
  const Ephemeris e = nasa();
  std::string half = "META_START\nREF_FRAME = EME2000\nTIME_SYSTEM = UTC\nMETA_STOP\n";
  char row[256];
  std::size_t used = 0;
  for (std::size_t i = 0; i < 400; i += 2) {
    const State& s = e.states()[i];
    const std::string t = to_string(e.times()[i]);
    std::snprintf(row, sizeof row, "%s %.12f %.12f %.12f %.14f %.14f %.14f\n", t.c_str(), s.r.x() / 1e3, s.r.y() / 1e3, s.r.z() / 1e3, s.v.x() / 1e3,
                  s.v.y() / 1e3, s.v.z() / 1e3);
    half += row;
    used = i;
  }
  std::istringstream in(half);
  const Ephemeris h = Ephemeris::read(in);
  double worst = 0;
  for (std::size_t i = 9; i < used - 8; i += 2) worst = std::max(worst, (h.at(e.times()[i]).r - e.states()[i].r).norm());
  EXPECT_LT(worst, 100.0);  // with 8 minutes between points; the published file has 4, for which the error is some 400 times less
  measured("error with twice the published spacing, m", worst);
}

TEST(Ephemeris, RefusesWhatItDoesNotUnderstand) {
  verifies("ORB-003");
  const std::string head = "META_START\nREF_FRAME = EME2000\nTIME_SYSTEM = UTC\n";
  const auto refuse = [](const std::string& text) {
    std::istringstream in(text);
    EXPECT_THROW((void)Ephemeris::read(in), std::runtime_error) << text;
  };
  refuse("");
  refuse("META_START\nREF_FRAME = ITRF\n");
  refuse("META_START\nTIME_SYSTEM = TDB\n");
  refuse("META_START\nCENTER_NAME = Moon\n");
  refuse("2026-01-01T00:00:00 1 2 3 4 5 6\n");
  refuse(head + "2026-01-01T00:00:00 1 2 3 4 5\n");
  refuse(head + "2026-01-01T00:00:00 1 2 3 4 5 6\n2026-01-01T00:00:00 1 2 3 4 5 6\n");
  refuse(head + "2026-01-01T00:00:01 1 2 3 4 5 6\n2026-01-01T00:00:00 1 2 3 4 5 6\n");
}

TEST(Propagator, TwoBodyOrbitClosesOnItself) {
  verifies("ORB-004");
  const State s = to_state({7e6, 0.01, 0.9, 1.0, 2.0, 0.5});
  const double period = 2 * kPi * std::sqrt(std::pow(7e6, 3) / earth::kMu);
  const Propagator p({.degree = 0, .sun_and_moon = false});
  const Time t0 = parse_time("2026-12-29T00:00:00");
  const auto miss = [&](double step) { return (p.advance(t0, s, t0 + period, step).r - s.r).norm(); };
  const double coarse = miss(40), fine = miss(20);
  EXPECT_LT(miss(10), 0.02);
  EXPECT_NEAR(std::log2(coarse / fine), 4.0, 0.3);  // fourth order: half the step, a sixteenth of the error
  measured("closing error after one orbit at 10 s, m", miss(10));
}

TEST(Propagator, GravityIsTheSlopeOfItsPotential) {
  verifies("ORB-005");
  // Work done around a closed loop is zero, whatever the terms: a wrong sign or index in the recursion breaks this.
  Vec3 sum = Vec3::Zero();
  double work = 0;
  constexpr int n = 4000;
  const Vec3 centre(4e6, 3e6, 4.5e6), u(1e5, 2e5, 0), v(0, 1e5, 2.5e5);
  for (int i = 0; i < n; ++i) {
    const double a = 2 * kPi * i / n;
    const Vec3 r = centre + std::cos(a) * u + std::sin(a) * v, dr = (-std::sin(a) * u + std::cos(a) * v) * (2 * kPi / n);
    const Vec3 g = gravity(r, 20);
    work += g.dot(dr);
    sum += g.cwiseProduct(dr);
  }
  EXPECT_LT(std::abs(work), 1e-6 * sum.cwiseAbs().sum());
  // And it has no sources outside the Earth.
  const double h = 100;
  double div = 0;
  for (int k = 0; k < 3; ++k) div += (gravity(centre + h * Vec3::Unit(k), 20)[k] - gravity(centre - h * Vec3::Unit(k), 20)[k]) / (2 * h);
  EXPECT_LT(std::abs(div), 1e-12);
  // The flattening alone, against its textbook formula.
  const Vec3 r(5e6, -2e6, 4e6);
  const double d = r.norm(), j2 = 1.0826266835e-3, z2 = 5 * r.z() * r.z() / (d * d);
  const double k = 1.5 * j2 * earth::kMu * earth::kRe * earth::kRe / std::pow(d, 5);
  const Vec3 book = -earth::kMu / (d * d * d) * r + k * Vec3(r.x() * (z2 - 1), r.y() * (z2 - 1), r.z() * (z2 - 3));
  Vec3 even = Vec3::Zero();  // averaged over four quarter turns about the axis, which cancels every term but the flattening
  for (int q = 0; q < 4; ++q) {
    const Mat3 turn = Eigen::AngleAxisd(q * kPi / 2, Vec3::UnitZ()).toRotationMatrix();
    even += turn.transpose() * gravity(turn * r, 2) / 4.0;
  }
  EXPECT_LT((even - book).norm(), 1e-9);
  EXPECT_THROW((void)gravity(r, 21), std::invalid_argument);
}

TEST(Propagator, DragTakesHeightAway) {
  verifies("ORB-006");
  const Time t0 = parse_time("2026-12-29T00:00:00");
  const State s = to_state({earth::kA + 400e3, 1e-4, 0.9, 0, 0, 0});
  const double cd_a_m = 0.0045;
  const Propagator p({.degree = 0, .sun_and_moon = false, .drag = cd_a_m});
  const Vec3 a = p.acceleration(t0, s) - Propagator({.degree = 0, .sun_and_moon = false}).acceleration(t0, s);
  EXPECT_LT(a.dot(s.v), 0.0);
  const double air = air_density(to_geodetic(j2000_to_ecef(t0, {}) * s.r).alt);
  const double relative = (s.v - j2000_to_ecef(t0, {}).transpose() * Vec3(0, 0, earth::kOmega).cross(j2000_to_ecef(t0, {}) * s.r)).norm();
  EXPECT_NEAR(a.norm(), 0.5 * air * cd_a_m * relative * relative, 1e-3 * a.norm());
  EXPECT_THROW((void)p.acceleration(t0, to_state({earth::kA + 100e3, 0, 0, 0, 0, 0})), std::domain_error);
  EXPECT_THROW((void)Propagator({.drag = -1.0}), std::invalid_argument);
  EXPECT_THROW((void)Propagator({.degree = 30}), std::invalid_argument);
  EXPECT_THROW((void)p.advance(t0, s, t0 + 10, 0.0), std::invalid_argument);
}

// The main check: start from one state vector published by NASA and predict the next day, with NASA's own mass, area and drag coefficient.
TEST(Propagator, PredictsTheSpaceStation) {
  verifies("ORB-007");
  const Ephemeris e = nasa();
  const auto table = rotation();
  const Forces full{.drag = e.drag_area * e.drag_coefficient / e.mass};
  const Time t0 = parse_time("2026-12-29T00:00:00"), t1 = t0 + 86400;
  const State truth = e.at(t1);
  const auto miss = [&](Forces f, double step = 10.0) { return compare(Propagator(f, table).advance(t0, e.at(t0), t1, step), truth); };
  const Difference best = miss(full);
  EXPECT_LT(best.total, 5000.0);
  measured("all forces, after 24 h, m", best.total);
  measured("all forces, along the track, m", best.along);
  Forces f = full;
  f.drag = 0;
  measured("without drag, m", miss(f).total);
  f = full;
  f.sun_and_moon = false;
  measured("without Sun and Moon, m", miss(f).total);
  f = full;
  f.degree = 2;
  measured("only the Earth's flattening, m", miss(f).total);
  f.degree = 0;
  measured("a round Earth, m", miss(f).total);
  EXPECT_LT(std::abs(miss(full, 5.0).total - best.total), 1.0);  // the step is small enough
}

TEST(Sgp4, AgreesWithNasaOnTheSpaceStation) {
  verifies("ORB-008");
  const Ephemeris e = nasa();
  const Sgp4 iss(read_elements(read_all("snapshot/elements.json"))[0]);
  for (const int hours : {0, 6, 12, 24, 48, 72, 96}) {
    double worst = 0;
    for (int m = 0; m < 95; m += 5) {
      const Time t = iss.epoch() + hours * 3600.0 + m * 60.0;
      const State s = rotate(j2000_to_teme(t).transpose(), iss.at(t));
      worst = std::max(worst, compare(s, e.at(t)).total);
    }
    measured("largest difference in the orbit after " + std::to_string(hours) + " h, m", worst);
    if (hours <= 24) {
      EXPECT_LT(worst, 5000.0) << hours;
    }
  }
}
