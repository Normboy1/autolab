#include <algorithm>
#include <map>
#include <nlohmann/json.hpp>

#include "common.hpp"
#include "spacelab/passes.hpp"

using namespace spacelab;
using namespace spacelab::test;

TEST(Passes, LookAngles) {
  verifies("PAS-001");
  const Geodetic here{30 * kDeg, 40 * kDeg, 100};
  EXPECT_NEAR(look_at(here, to_ecef({30 * kDeg, 40 * kDeg, 400e3})).elevation, kPi / 2, 1e-6);
  EXPECT_NEAR(look_at(here, to_ecef({30 * kDeg, 40 * kDeg, 400e3})).range, 399900, 1e-3);
  EXPECT_NEAR(look_at(here, to_ecef({31 * kDeg, 40 * kDeg, 400e3})).azimuth, 0.0, 1e-9);
  EXPECT_NEAR(look_at(here, to_ecef({30 * kDeg, 39 * kDeg, 400e3})).azimuth, 270 * kDeg, 0.01);
}

TEST(Passes, AgreeWithSkyfield) {
  verifies("PAS-001");
  const auto els = read_elements(read_all("snapshot/elements.json"));
  const auto stations = nlohmann::json::parse(read_all("stations.json")).at("stations");
  const auto table = rotation();
  auto f = open("reference/passes.csv");
  std::string line;
  std::getline(f, line);
  int count = 0;
  double worst_time = 0, worst_angle = 0;
  std::map<std::pair<int, std::size_t>, std::vector<Pass>> found;
  while (std::getline(f, line)) {
    std::vector<std::string> c;
    std::istringstream s(line);
    for (std::string x; std::getline(s, x, ',');) c.push_back(x);
    const int id = std::stoi(c[0]);
    const auto st = static_cast<std::size_t>(std::stoi(c[1]));
    const Sgp4 sat(els[id == 25544 ? 0 : 1]);
    auto& list = found[{id, st}];
    if (list.empty()) {
      const auto& j = stations[st];
      const Geodetic g{j["lat"].get<double>() * kDeg, j["lon"].get<double>() * kDeg, j["alt"].get<double>()};
      const Time t0 = parse_time("2026-12-30T00:00:00");
      list = find_passes(g, [&](Time t) -> Vec3 { return teme_to_ecef(t, table.at(t)) * sat.at(t).r; }, t0, t0 + 86400, 5 * kDeg);
    }
    const Time rise = parse_time(c[2]), set = parse_time(c[4]);
    const auto p = std::ranges::min_element(list, {}, [&](const Pass& x) { return std::abs(x.rise - rise); });
    ASSERT_NE(p, list.end());
    worst_time = std::max({worst_time, std::abs(p->rise - rise), std::abs(p->set - set)});
    worst_angle = std::max(worst_angle, std::abs(p->max_elevation / kDeg - std::stod(c[5])));
    ++count;
  }
  EXPECT_GT(count, 25);
  EXPECT_LT(worst_time, 1.0);
  EXPECT_LT(worst_angle, 0.1);
  measured("passes compared", count);
  measured("largest time difference, s", worst_time);
  measured("largest elevation difference, degrees", worst_angle);
}

TEST(Passes, CutAtTheEnds) {
  verifies("PAS-001");
  const Geodetic here{0, 0, 0};
  const Time t0{0};
  const auto overhead = [](Time) -> Vec3 { return to_ecef({0, 0, 400e3}); };
  const auto p = find_passes(here, overhead, t0, t0 + 100, 0.1);
  ASSERT_EQ(p.size(), 1u);
  EXPECT_EQ(p[0].rise, t0);
  EXPECT_EQ(p[0].set, t0 + 100);
  EXPECT_TRUE(find_passes(here, [](Time) -> Vec3 { return to_ecef({0, kPi, 400e3}); }, t0, t0 + 100, 0.1).empty());
}
