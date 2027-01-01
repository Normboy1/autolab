#include "spacelab/passes.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>

namespace spacelab {

Look look_at(const Geodetic& g, const Vec3& satellite) {
  const Vec3 d = satellite - to_ecef(g);
  const double sl = std::sin(g.lat), cl = std::cos(g.lat), so = std::sin(g.lon), co = std::cos(g.lon);
  const double east = -so * d.x() + co * d.y(), north = -sl * co * d.x() - sl * so * d.y() + cl * d.z();
  const double up = cl * co * d.x() + cl * so * d.y() + sl * d.z();
  const double azimuth = std::atan2(east, north);
  return {std::atan2(up, std::hypot(east, north)), azimuth < 0 ? azimuth + 2 * std::numbers::pi : azimuth, d.norm()};
}

std::vector<Pass> find_passes(const Geodetic& station, const std::function<Vec3(Time)>& position, Time from, Time to, double min_elevation) {
  constexpr double kStep = 30.0;
  const auto height = [&](Time t) { return look_at(station, position(t)).elevation - min_elevation; };
  const auto crossing = [&](Time a, Time b, bool rising) {
    while (b - a > 0.05) {
      const Time m = a + 0.5 * (b - a);
      ((height(m) > 0) == rising ? b : a) = m;
    }
    return b;
  };
  const auto summit = [&](Time a, Time b) {  // golden section would save calls; thirds are plainer
    while (b - a > 0.1) {
      const double third = (b - a) / 3.0;
      if (height(a + third) < height(b + -third)) a = a + third;
      else b = b + -third;
    }
    return a + 0.5 * (b - a);
  };
  std::vector<Pass> out;
  bool up = height(from) > 0;
  Time rise = from;
  for (Time t = from; t < to;) {
    const Time next = std::min(t + kStep, to);
    const bool now = height(next) > 0;
    if (now && !up) rise = crossing(t, next, true);
    if (up && (!now || next == to)) {
      const Time set = now ? to : crossing(t, next, false);
      const Time top = summit(rise, set);
      out.push_back({rise, top, set, height(top) + min_elevation});
    }
    up = now;
    t = next;
  }
  return out;
}

}  // namespace spacelab
