#include "asp/scenario.hpp"

#include <cmath>
#include <fstream>
#include <nlohmann/json.hpp>
#include <set>
#include <sstream>

#include "asp/orbit.hpp"
#include "fsw/computer.hpp"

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

// The items of a list, each with its own name for messages.
template <typename F>
void each(Reader& r, const std::string& key, const F& item) {
  const json* list = r.find(key);
  if (list == nullptr) return;
  if (!list->is_array()) r.fail(key, "must be a list");
  for (std::size_t i = 0; i < list->size(); ++i) {
    Reader one((*list)[i], r.where() + "." + key + "[" + std::to_string(i) + "]");
    item(one);
    one.done();
  }
}

template <typename Names>
int index_of(const Names& names, const std::string& name, std::size_t count) {
  for (std::size_t i = 0; i < count; ++i) {
    if (names[i] == name) return static_cast<int>(i);
  }
  return -1;
}

FaultSpec fault(Reader& r) {
  FaultSpec f;
  f.t = r.number("t", 0, 1e6);
  f.until = r.number("until", f.t, 1e6, f.until);
  const std::string where = r.text("where"), kind = r.text("kind");
  f.unit = index_of(fsw::kPortNames, where, fsw::kUnits);
  f.task = index_of(fsw::kJobNames, where, fsw::kJobs);
  if (f.unit < 0 && f.task < 0) r.fail("where", "must be air1 to air3, iru1 to iru3, gps, or a task: MONITOR, INPUTS, TELEMETRY, CONTROL, GUIDANCE");
  if (f.task >= 0) {
    if (kind != "hang" && kind != "slow") r.fail("kind", "of a task must be hang or slow");
    f.kind = kind == "hang" ? FaultKind::Hang : FaultKind::Slow;
    if (kind == "slow") f.value = r.number("value", 0.01, 1000);
    return f;
  }
  constexpr std::array kinds{"bias", "drift", "noise", "frozen", "silent", "invalid"};
  const int k = index_of(kinds, kind, kinds.size());
  if (k < 0) r.fail("kind", "of a sensor must be bias, drift, noise, frozen, silent or invalid");
  f.kind = static_cast<FaultKind>(k);
  if (k <= static_cast<int>(FaultKind::Noise)) f.value = r.number("value", -1e6, 1e6);
  if (r.find("signal") != nullptr) {
    const auto& names = signal_names(static_cast<std::size_t>(f.unit));
    f.signal = index_of(names, r.text("signal"), names.size());
    if (f.signal < 0) {
      std::string all;
      for (const std::string& n : names) all += (all.empty() ? "" : ", ") + n;
      r.fail("signal", "of " + where + " must be one of " + all);
    }
  } else if (k <= static_cast<int>(FaultKind::Noise)) {
    r.fail("signal", "is missing");
  }
  return f;
}

FlightSpec flight(Reader& r) {
  FlightSpec f;
  each(r, "route", [&f](Reader& w) {
    f.route.push_back({w.number("lat_deg", -89.9, 89.9), w.number("lon_deg", -180, 180), w.number("alt_m", 50, 10000), w.number("airspeed_mps", 20, 120)});
  });
  if (f.route.empty() || f.route.size() > fsw::Route::kMax) r.fail("route", "must have 1 to " + std::to_string(fsw::Route::kMax) + " waypoints");
  each(r, "faults", [&f](Reader& x) { f.faults.push_back(fault(x)); });
  each(r, "links", [&f](Reader& x) {
    const std::string where = x.text("where");
    const int one = index_of(fsw::kPortNames, where, fsw::kPorts);
    if (one < 0 && where != "all") x.fail("where", "must be all, air1 to air3, iru1 to iru3, gps, command or telemetry");
    const LinkSpec l{x.number("delay_ms", 0, 1000, 0.0), x.number("jitter_ms", 0, 1000, 0.0), x.number("loss", 0, 1, 0.0), x.number("damage", 0, 1, 0.0)};
    for (std::size_t i = 0; i < fsw::kPorts; ++i) {
      if (one < 0 || static_cast<std::size_t>(one) == i) f.links.at(i) = l;
    }
  });
  return f;
}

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
  if (const json* fc = r.find("flight_computer")) {
    if (!a.inputs.empty()) r.fail("inputs", "cannot be used together with flight_computer");
    Reader in(*fc, r.where() + ".flight_computer");
    a.flight = flight(in);
    in.done();
    // Sensors are read 50 times a second, and the flight computer counts whole microseconds.
    if (r.find("rate_hz") == nullptr) a.rate_hz = 200;
    if (a.rate_hz % 50 != 0 || 1000000 % a.rate_hz != 0) r.fail("rate_hz", "with a flight_computer must be 50, 100, 200, 250, 500, 1000 or 2000");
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
