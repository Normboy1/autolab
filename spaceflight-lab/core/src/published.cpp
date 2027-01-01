// The two published sources: mean elements with their SGP4 model, and trajectories.
#include <SGP4.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <nlohmann/json.hpp>
#include <numbers>
#include <sstream>
#include <stdexcept>
#include <string>

#include "spacelab/orbit.hpp"

namespace spacelab {

std::vector<MeanElements> read_elements(const std::string& text) {
  std::vector<MeanElements> out;
  try {
    const nlohmann::json all = nlohmann::json::parse(text);
    if (!all.is_array()) throw std::runtime_error("expected a list");
    for (const auto& j : all) {
      MeanElements e;
      e.name = j.at("OBJECT_NAME").get<std::string>();
      e.catalog_number = j.at("NORAD_CAT_ID").get<int>();
      e.epoch = parse_time(j.at("EPOCH").get<std::string>());
      e.mean_motion = j.at("MEAN_MOTION").get<double>();
      e.eccentricity = j.at("ECCENTRICITY").get<double>();
      e.inclination = j.at("INCLINATION").get<double>();
      e.raan = j.at("RA_OF_ASC_NODE").get<double>();
      e.argp = j.at("ARG_OF_PERICENTER").get<double>();
      e.mean_anomaly = j.at("MEAN_ANOMALY").get<double>();
      e.bstar = j.at("BSTAR").get<double>();
      if (!(e.mean_motion > 0.0 && e.mean_motion < 20.0) || !(e.eccentricity >= 0.0 && e.eccentricity < 1.0) ||
          !(e.inclination >= 0.0 && e.inclination <= 180.0)) {
        throw std::runtime_error("impossible orbit for " + e.name);
      }
      out.push_back(e);
    }
  } catch (const std::exception& e) {
    throw std::runtime_error(std::string("orbital elements: ") + e.what());
  }
  return out;
}

struct Sgp4::Record {
  elsetrec rec{};
};

Sgp4::Sgp4(const MeanElements& el) : record_(std::make_unique<Record>()), epoch_(el.epoch) {
  constexpr double rad = std::numbers::pi / 180.0, per_minute = 2.0 * std::numbers::pi / 1440.0;
  constexpr std::int64_t k1950 = -631'238'400'000'000;  // 1949-12-31T00:00:00, day 0 of the model
  const double days = static_cast<double>(el.epoch.us - k1950) / 86.4e9;
  // WGS 72 constants, whatever newer ones say: the published elements were fitted with them.
  SGP4Funcs::sgp4init(wgs72, 'i', "0", days, el.bstar, 0.0, 0.0, el.eccentricity, el.argp * rad, el.inclination * rad, el.mean_anomaly * rad,
                      el.mean_motion * per_minute, el.raan * rad, record_->rec);
  if (record_->rec.error != 0) throw std::runtime_error("SGP4 cannot use the elements of " + el.name);
}

Sgp4::~Sgp4() = default;
Sgp4::Sgp4(Sgp4&&) noexcept = default;
Sgp4& Sgp4::operator=(Sgp4&&) noexcept = default;

State Sgp4::at(Time t) const {
  elsetrec rec = record_->rec;  // the model writes to its record; a copy keeps this function free of side effects
  double r[3], v[3];
  if (!SGP4Funcs::sgp4(rec, (t - epoch_) / 60.0, r, v) || rec.error != 0) {
    throw std::runtime_error("SGP4 error " + std::to_string(rec.error) + (rec.error == 6 ? ": the satellite has decayed" : ""));
  }
  return {1000.0 * Vec3(r[0], r[1], r[2]), 1000.0 * Vec3(v[0], v[1], v[2])};
}

Ephemeris Ephemeris::read(std::istream& in) {
  Ephemeris e;
  std::string line;
  const auto fail = [](const std::string& why) { throw std::runtime_error("ephemeris: " + why); };
  const auto value = [](const std::string& s) {
    const std::size_t a = s.find_first_not_of(" \t", s.find('=') + 1), b = s.find_last_not_of(" \t\r");
    return a == std::string::npos ? std::string() : s.substr(a, b - a + 1);
  };
  int segments = 0;
  bool frame = false, scale = false;
  while (std::getline(in, line)) {
    if (line.starts_with("META_START") && ++segments > 1) fail("more than one segment");
    if (line.starts_with("REF_FRAME") && !(frame = value(line) == "EME2000")) fail("frame " + value(line) + " is not supported");
    if (line.starts_with("TIME_SYSTEM") && !(scale = value(line) == "UTC")) fail("time system " + value(line) + " is not supported");
    if (line.starts_with("CENTER_NAME") && value(line) != "Earth" && value(line) != "EARTH") fail("centre " + value(line) + " is not supported");
    if (line.starts_with("COVARIANCE_START")) break;
    if (line.starts_with("COMMENT MASS=")) e.mass = std::stod(value(line));
    if (line.starts_with("COMMENT DRAG_AREA=")) e.drag_area = std::stod(value(line));
    if (line.starts_with("COMMENT DRAG_COEFF=")) e.drag_coefficient = std::stod(value(line));
    if (line.empty() || line[0] < '0' || line[0] > '9') continue;
    if (!frame || !scale) fail("data before its frame and time system");
    std::istringstream row(line);
    std::string when;
    State s;
    if (!(row >> when >> s.r.x() >> s.r.y() >> s.r.z() >> s.v.x() >> s.v.y() >> s.v.z())) fail("bad line: " + line);
    const Time t = parse_time(when);
    if (!e.times_.empty() && t == e.times_.back()) fail("the same time twice, " + when + ": a manoeuvre, which is not supported");
    if (!e.times_.empty() && t < e.times_.back()) fail("times go backwards at " + when);
    e.times_.push_back(t);
    e.states_.push_back({1000.0 * s.r, 1000.0 * s.v});
  }
  if (e.times_.size() < 9) fail("too few points");
  return e;
}

State Ephemeris::at(Time t) const {
  if (t < start() || t > stop()) throw std::out_of_range("outside the published ephemeris");
  constexpr std::size_t kPoints = 9;
  const auto after = static_cast<std::size_t>(std::upper_bound(times_.begin(), times_.end(), t) - times_.begin());
  const std::size_t first = std::min(after > kPoints / 2 ? after - kPoints / 2 - 1 : 0, times_.size() - kPoints);
  State s;
  for (std::size_t i = first; i < first + kPoints; ++i) {
    double w = 1.0;
    for (std::size_t j = first; j < first + kPoints; ++j) {
      if (j != i) w *= (t - times_[j]) / (times_[i] - times_[j]);
    }
    s.r += w * states_[i].r;
    s.v += w * states_[i].v;
  }
  return s;
}

}  // namespace spacelab
