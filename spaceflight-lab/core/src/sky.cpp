#include "spacelab/sky.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>

namespace spacelab {
namespace {

constexpr double kPi = std::numbers::pi;
constexpr double kTurn = 2.0 * kPi;
constexpr double kArcs = 648000.0 / kPi;
constexpr double kObliquity = 23.43929111 * kPi / 180.0;

double turns(double x) { return kTurn * (x - std::floor(x)); }

Vec3 from_ecliptic(double lon, double lat, double r) {
  const double x = r * std::cos(lon) * std::cos(lat), y = r * std::sin(lon) * std::cos(lat), z = r * std::sin(lat);
  const double c = std::cos(kObliquity), s = std::sin(kObliquity);
  return {x, c * y - s * z, s * y + c * z};
}

struct Layer {
  double km, density, scale;
};
constexpr Layer kLayers[] = {{150, 2.070e-9, 22.523},  {180, 5.464e-10, 29.740}, {200, 2.789e-10, 37.105}, {250, 7.248e-11, 45.546},
                             {300, 2.418e-11, 53.628}, {350, 9.518e-12, 53.298}, {400, 3.725e-12, 58.515}, {450, 1.585e-12, 60.828},
                             {500, 6.967e-13, 63.822}, {600, 1.454e-13, 71.835}, {700, 3.614e-14, 88.667}, {800, 1.170e-14, 124.64},
                             {900, 5.245e-15, 181.05}, {1000, 3.019e-15, 268.00}};

}  // namespace

Vec3 sun_position(Time time) {
  const double t = centuries_tt(time);
  const double m = turns(0.9931267 + 99.9973583 * t);
  // The book keeps the perihelion still. It moves by 1162 arcseconds a century, which by 2027 is 0.09 degrees.
  const double l = turns(0.7859444 + m / kTurn + (6892.0 * std::sin(m) + 72.0 * std::sin(2.0 * m) + 1162.0 * t) / 1296.0e3);
  return from_ecliptic(l, 0.0, 149.619e9 - 2.499e9 * std::cos(m) - 0.021e9 * std::cos(2.0 * m));
}

Vec3 moon_position(Time time) {
  using std::cos, std::sin;
  const double t = centuries_tt(time);
  const double l0 = 0.606433 + 1336.851344 * t;
  const double l = turns(0.374897 + 1325.552410 * t), lp = turns(0.993133 + 99.997361 * t);
  const double d = turns(0.827361 + 1236.853086 * t), f = turns(0.259086 + 1342.227825 * t);
  const double dl = 22640 * sin(l) - 4586 * sin(l - 2 * d) + 2370 * sin(2 * d) + 769 * sin(2 * l) - 668 * sin(lp) - 412 * sin(2 * f) -
                    212 * sin(2 * l - 2 * d) - 206 * sin(l + lp - 2 * d) + 192 * sin(l + 2 * d) - 165 * sin(lp - 2 * d) - 125 * sin(d) -
                    110 * sin(l + lp) + 148 * sin(l - lp) - 55 * sin(2 * f - 2 * d);
  const double lon = turns(l0 + dl / 1296.0e3);
  const double s = f + (dl + 412 * sin(2 * f) + 541 * sin(lp)) / kArcs;
  const double h = f - 2 * d;
  const double n = -526 * sin(h) + 44 * sin(l + h) - 31 * sin(-l + h) - 23 * sin(lp + h) + 11 * sin(-lp + h) - 25 * sin(-2 * l + f) +
                   21 * sin(-l + f);
  const double lat = (18520.0 * sin(s) + n) / kArcs;
  const double r = 385000e3 - 20905e3 * cos(l) - 3699e3 * cos(2 * d - l) - 2956e3 * cos(2 * d) - 570e3 * cos(2 * l) +
                   246e3 * cos(2 * l - 2 * d) - 205e3 * cos(lp - 2 * d) - 171e3 * cos(l + 2 * d) - 152e3 * cos(l + lp - 2 * d);
  return from_ecliptic(lon, lat, r);
}

double sunlight(const Vec3& r, const Vec3& sun) {
  constexpr double kSunRadius = 6.957e8;
  const Vec3 to_sun = sun - r;
  const double a = std::asin(kSunRadius / to_sun.norm());                      // half width of the Sun
  const double b = std::asin(std::min(1.0, earth::kA / r.norm()));              // of the Earth
  const double c = std::acos(std::clamp(-r.dot(to_sun) / (r.norm() * to_sun.norm()), -1.0, 1.0));  // between their centres
  if (c >= a + b) return 1.0;
  if (c <= b - a) return 0.0;
  if (c <= a - b) return 1.0 - b * b / (a * a);  // the Earth in front of the Sun, only from far away
  const double x = (c * c + a * a - b * b) / (2.0 * c), y = std::sqrt(std::max(0.0, a * a - x * x));
  const double covered = a * a * std::acos(std::clamp(x / a, -1.0, 1.0)) + b * b * std::acos(std::clamp((c - x) / b, -1.0, 1.0)) - c * y;
  return std::clamp(1.0 - covered / (kPi * a * a), 0.0, 1.0);
}

double air_density(double height) {
  const double km = height / 1000.0;
  if (!(km >= 150.0)) throw std::domain_error("the air density model starts at 150 km");
  if (km > 1500.0) return 0.0;
  const Layer* layer = kLayers;
  for (const Layer& l : kLayers) {
    if (km >= l.km) layer = &l;
  }
  return layer->density * std::exp(-(km - layer->km) / layer->scale);
}

}  // namespace spacelab
