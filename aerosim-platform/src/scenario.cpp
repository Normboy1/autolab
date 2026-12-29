#include "asp/scenario.hpp"

#include <cmath>
#include <fstream>
#include <nlohmann/json.hpp>
#include <set>
#include <sstream>

#include "asp/orbit.hpp"

namespace asp {

namespace {

using nlohmann::json;

std::string show(double x) {
  std::ostringstream o;
  o << x;
  return o.str();
}

// Reads one JSON object, remembers what was asked for, and rejects anything else that is in it.
class Reader {
 public:
  Reader(const json& j, std::string where) : j_(j), where_(std::move(where)) {
    if (!j.is_object()) throw Error(where_ + ": must be an object {...}");
  }

  [[noreturn]] void fail(const std::string& key, const std::string& why) const { throw Error(where_ + "." + key + ": " + why); }

  const json* find(const std::string& key) {
    known_.insert(key);
    const auto it = j_.find(key);
    return it == j_.end() ? nullptr : &*it;
  }

  double number(const std::string& key, double low, double high) {
    const json* v = find(key);
    if (v == nullptr) fail(key, "is missing");
    return in_range(key, *v, low, high);
  }
  double number(const std::string& key, double low, double high, double otherwise) {
    const json* v = find(key);
    return v == nullptr ? otherwise : in_range(key, *v, low, high);
  }
  int whole(const std::string& key, int low, int high, int otherwise) {
    const json* v = find(key);
    if (v == nullptr) return otherwise;
    if (!v->is_number_integer()) fail(key, "must be a whole number");
    return static_cast<int>(in_range(key, *v, low, high));
  }
  std::string text(const std::string& key) {
    const json* v = find(key);
    if (v == nullptr) fail(key, "is missing");
    if (!v->is_string() || v->get<std::string>().empty()) fail(key, "must be text");
    return v->get<std::string>();
  }
  bool yes(const std::string& key, bool otherwise) {
    const json* v = find(key);
    if (v == nullptr) return otherwise;
    if (!v->is_boolean()) fail(key, "must be true or false");
    return v->get<bool>();
  }
  double in_range(const std::string& key, const json& v, double low, double high) const {
    if (!v.is_number()) fail(key, "must be a number");
    const double x = v.get<double>();
    if (!(x >= low && x <= high)) fail(key, "is " + show(x) + ", but must be from " + show(low) + " to " + show(high));
    return x;
  }
  void done() const {
    for (const auto& [key, value] : j_.items()) {
      if (!known_.contains(key)) fail(key, "is not a known key");
    }
  }
  [[nodiscard]] const std::string& where() const { return where_; }

 private:
  const json& j_;
  std::string where_;
  std::set<std::string> known_;
};

AircraftSpec aircraft(Reader& r) {
  AircraftSpec a;
  a.model = r.text("model");
  // The name becomes part of a path, so only plain names are accepted.
  if (a.model.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-") != std::string::npos) {
    r.fail("model", "may only have letters, digits, - and _");
  }
  a.rate_hz = static_cast<std::uint32_t>(r.whole("rate_hz", 1, 2000, 120));
  a.lat_deg = r.number("lat_deg", -89.9, 89.9, 0.0);
  a.lon_deg = r.number("lon_deg", -180, 180, 0.0);
  a.alt_m = r.number("alt_m", 0, 25000);
  a.airspeed_mps = r.number("airspeed_mps", 10, 400);
  a.heading_deg = r.number("heading_deg", 0, 360, 0.0);
  if (const json* w = r.find("wind_mps")) {
    if (!w->is_array() || w->size() != 3) r.fail("wind_mps", "must be three numbers: north, east, down");
    for (std::size_t i = 0; i < 3; ++i) a.wind_mps[i] = r.in_range("wind_mps", (*w)[i], -100, 100);
  }
  a.turbulence = r.whole("turbulence", 0, 7, 0);
  a.seed = r.whole("seed", 0, 2147483647, 0);
  if (const json* list = r.find("inputs")) {
    if (!list->is_array()) r.fail("inputs", "must be a list");
    double before = 0.0;
    Controls held;
    for (std::size_t i = 0; i < list->size(); ++i) {
      Reader in((*list)[i], r.where() + ".inputs[" + std::to_string(i) + "]");
      TimedInput x;
      x.t = in.number("t", 0, 1e6);
      if (x.t < before) in.fail("t", "is earlier than the one before");
      before = x.t;
      held.elevator = in.number("elevator", -2, 2, held.elevator);
      held.aileron = in.number("aileron", -2, 2, held.aileron);
      held.rudder = in.number("rudder", -2, 2, held.rudder);
      held.throttle = in.number("throttle", -1, 1, held.throttle);
      in.done();
      x.controls = held;
      a.inputs.push_back(x);
    }
  }
  return a;
}

SpacecraftSpec spacecraft(Reader& r) {
  SpacecraftSpec s;
  s.rate_hz = static_cast<std::uint32_t>(r.whole("rate_hz", 1, 2000, 20));
  s.j2 = r.yes("j2", true);
  s.a_km = r.number("a_km", 6000, 500000);
  s.e = r.number("e", 0, 0.95);
  s.i_deg = r.number("i_deg", 0, 180);
  s.raan_deg = r.number("raan_deg", 0, 360, 0.0);
  s.argp_deg = r.number("argp_deg", 0, 360, 0.0);
  s.nu_deg = r.number("nu_deg", 0, 360, 0.0);
  const double low = s.a_km * (1.0 - s.e) - earth::kA / 1000.0;
  if (low < 120.0) r.fail("a_km", "with this e, the lowest point is " + show(low) + " km up, but must be at least 120 km");
  return s;
}

}  // namespace

std::uint64_t Scenario::moments() const { return static_cast<std::uint64_t>(std::llround(duration_s * record_hz)); }

Scenario parse_scenario(const std::string& text) {
  json j;
  try {
    j = json::parse(text);
  } catch (const json::exception& e) {
    throw Error(std::string("scenario: not valid JSON: ") + e.what());
  }
  Reader r(j, "scenario");
  Scenario s;
  s.name = r.text("name");
  s.duration_s = r.number("duration_s", 0, 1e6);
  s.record_hz = static_cast<std::uint32_t>(r.whole("record_hz", 1, 1000, 20));
  const double moments = s.duration_s * s.record_hz;
  if (moments < 1 || std::abs(moments - std::round(moments)) > 1e-6) {
    r.fail("duration_s", "must be a whole number of recorded moments (duration_s x record_hz)");
  }
  const json* list = r.find("vehicles");
  if (list == nullptr || !list->is_array() || list->empty()) r.fail("vehicles", "must be a list with at least one vehicle");
  std::set<std::string> names;
  for (std::size_t i = 0; i < list->size(); ++i) {
    Reader v((*list)[i], "scenario.vehicles[" + std::to_string(i) + "]");
    VehicleSpec spec;
    spec.name = v.text("name");
    if (!names.insert(spec.name).second) v.fail("name", "\"" + spec.name + "\" is used twice");
    const std::string type = v.text("type");
    std::uint32_t rate = 0;
    if (type == "aircraft") {
      const AircraftSpec a = aircraft(v);
      rate = a.rate_hz;
      spec.spec = a;
    } else if (type == "spacecraft") {
      const SpacecraftSpec a = spacecraft(v);
      rate = a.rate_hz;
      spec.spec = a;
    } else {
      v.fail("type", "must be \"aircraft\" or \"spacecraft\"");
    }
    if (rate % s.record_hz != 0) v.fail("rate_hz", "must be a multiple of record_hz (" + std::to_string(s.record_hz) + ")");
    v.done();
    s.vehicles.push_back(std::move(spec));
  }
  r.done();
  s.json = j.dump();
  return s;
}

Scenario load_scenario(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw Error("cannot open " + path);
  std::ostringstream text;
  text << in.rdbuf();
  return parse_scenario(text.str());
}

}  // namespace asp
