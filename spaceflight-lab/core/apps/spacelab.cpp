// spacelab: the physics as a program. The ground software runs it; so can you.
//
//   spacelab tracks --elements F --rotation F --start TIME --minutes N [--step S] [--ephemeris F] [--state x,y,z,vx,vy,vz]
//       Positions of every object as JSON, in TEME kilometres, with the turning Earth and the Sun for the same times.
//   spacelab passes --elements F --rotation F --stations F --start TIME --hours N [--elevation DEG] [--state ...]
//       When each object passes over each ground station, as JSON.
//   spacelab telemetry --rotation F [--start TIME] [--seed N] [--rate R] [--seconds N]
//       The simulated satellite. Writes packets to standard output in step with the clock, R times as fast. Reads lines from standard input:
//       "rate R" (0 pauses), "fault NAME on|off", "quit"; the end of the input also ends it. With --seconds it runs flat out and stops.
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <fstream>
#include <iostream>
#include <map>
#include <mutex>
#include <nlohmann/json.hpp>
#include <numbers>
#include <sstream>
#include <thread>

#include "spacelab/passes.hpp"
#include "spacelab/sky.hpp"
#include "spacelab/spacecraft.hpp"

namespace {

using namespace spacelab;
using json = nlohmann::json;
constexpr double kDeg = std::numbers::pi / 180.0;

class Options {
 public:
  Options(int argc, char** argv, std::initializer_list<std::string_view> known) {
    for (int i = 2; i < argc; i += 2) {
      const std::string key = argv[i];
      if (std::ranges::find(known, key) == known.end()) throw std::invalid_argument("unknown option " + key);
      if (i + 1 >= argc) throw std::invalid_argument(key + " needs a value");
      values_[key] = argv[i + 1];
    }
  }
  [[nodiscard]] bool has(const std::string& key) const { return values_.contains(key); }
  [[nodiscard]] const std::string& text(const std::string& key) const {
    const auto it = values_.find(key);
    if (it == values_.end()) throw std::invalid_argument(key + " is missing");
    return it->second;
  }
  [[nodiscard]] double number(const std::string& key, double fallback, double low, double high) const {
    if (!has(key)) return fallback;
    std::size_t used = 0;
    double v = std::nan("");
    try {
      v = std::stod(text(key), &used);
    } catch (const std::logic_error&) {
      used = 0;
    }
    if (used != text(key).size() || !(v >= low && v <= high)) throw std::invalid_argument(key + " must be a number from " + std::to_string(low) + " to " + std::to_string(high));
    return v;
  }

 private:
  std::map<std::string, std::string> values_;
};

std::ifstream open(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + path);
  return f;
}
std::string read_all(const std::string& path) {
  std::ostringstream s;
  s << open(path).rdbuf();
  return s.str();
}
EarthRotationTable rotation(const Options& o) {
  auto f = open(o.text("--rotation"));
  return EarthRotationTable::read(f);
}

// Something that moves: its name, where its orbit comes from, and its state in TEME.
struct Mover {
  std::string id, name, source;
  std::function<State(Time)> at;
};

std::vector<Mover> movers(const Options& o, Time start, double seconds, const EarthRotationTable& table) {
  std::vector<Mover> out;
  for (const MeanElements& e : read_elements(read_all(o.text("--elements")))) {
    auto model = std::make_shared<Sgp4>(e);
    out.push_back({std::to_string(e.catalog_number), e.name, "elements", [model](Time t) { return model->at(t); }});
  }
  if (o.has("--state")) {
    std::istringstream in(o.text("--state"));
    State s;
    char comma = 0;
    in >> s.r.x() >> comma >> s.r.y() >> comma >> s.r.z() >> comma >> s.v.x() >> comma >> s.v.y() >> comma >> s.v.z();
    if (!in || s.r.norm() < earth::kA) throw std::invalid_argument("--state needs x,y,z,vx,vy,vz in J2000, metres, above the ground");
    // The orbit once, at even steps; between them one short step.
    const Propagator p({.degree = 8, .drag = 2.2 * 3.0 / 150.0}, table);
    constexpr double kStep = 20.0;
    auto points = std::make_shared<std::vector<State>>(1, s);
    for (double t = 0; t < seconds; t += kStep) points->push_back(p.step(start + t, points->back(), kStep));
    out.push_back({"labsat", "LabSat-1", "simulated", [=](Time t) {
                     const double dt = t - start;
                     if (dt < 0) throw std::out_of_range("before the state");
                     const auto i = std::min(static_cast<std::size_t>(dt / kStep), points->size() - 1);
                     const Time base = start + kStep * static_cast<double>(i);
                     return rotate(j2000_to_teme(t), p.advance(base, (*points)[i], t, kStep));
                   }});
  }
  return out;
}

double round_to(double v, double unit) { return std::round(v / unit) * unit; }

void tracks(const Options& o) {
  const Time start = parse_time(o.text("--start"));
  const double seconds = 60.0 * o.number("--minutes", 100, 1, 3000), step = o.number("--step", 60, 1, 600);
  const EarthRotationTable table = rotation(o);
  std::unique_ptr<Ephemeris> nasa;
  if (o.has("--ephemeris")) {
    auto f = open(o.text("--ephemeris"));
    nasa = std::make_unique<Ephemeris>(Ephemeris::read(f));
  }
  std::vector<Time> times;
  for (double t = 0; t <= seconds; t += step) times.push_back(start + t);
  json out{{"start_ms", start.us / 1000}, {"step_s", step}, {"frame", "TEME, km"}, {"rotation_known", table.covers(start)}, {"objects", json::array()}};
  json turn = json::array(), suns = json::array();
  for (const Time t : times) {
    turn.push_back(gmst(t, table.at(t).dut1));
    const Vec3 s = (j2000_to_teme(t) * sun_position(t)).normalized();
    suns.push_back({s.x(), s.y(), s.z()});
  }
  out["gmst"] = turn;
  out["sun"] = suns;
  for (const Mover& m : movers(o, start, seconds, table)) {
    json points = json::array(), ground = json::array(), light = json::array(), apart = json::array();
    std::string trouble;
    for (const Time t : times) {
      State s;
      try {
        s = m.at(t);
      } catch (const std::runtime_error& e) {
        trouble = e.what();
        break;
      }
      const Geodetic g = to_geodetic(teme_to_ecef(t, table.at(t)) * s.r);
      points.push_back({round_to(s.r.x() / 1e3, 1e-6), round_to(s.r.y() / 1e3, 1e-6), round_to(s.r.z() / 1e3, 1e-6), round_to(s.v.x() / 1e3, 1e-9),
                        round_to(s.v.y() / 1e3, 1e-9), round_to(s.v.z() / 1e3, 1e-9)});
      ground.push_back({round_to(g.lat / kDeg, 1e-5), round_to(g.lon / kDeg, 1e-5), round_to(g.alt / 1e3, 1e-4)});
      light.push_back(round_to(sunlight(j2000_to_teme(t).transpose() * s.r, sun_position(t)), 1e-3));
      if (nasa && m.id == "25544" && t >= nasa->start() && t <= nasa->stop()) {
        apart.push_back(round_to((j2000_to_teme(t).transpose() * s.r - nasa->at(t).r).norm() / 1e3, 1e-4));
      }
    }
    json object{{"id", m.id}, {"name", m.name}, {"source", m.source}, {"points", points}, {"ground", ground}, {"sunlight", light}};
    if (!apart.empty() && apart.size() == times.size()) object["km_from_nasa"] = apart;
    if (!trouble.empty()) object["trouble"] = trouble;
    out["objects"].push_back(object);
  }
  std::cout << out.dump() << '\n';
}

void passes(const Options& o) {
  const Time start = parse_time(o.text("--start"));
  const double seconds = 3600.0 * o.number("--hours", 24, 0.1, 240), low = o.number("--elevation", 5, 0, 89) * kDeg;
  const EarthRotationTable table = rotation(o);
  const json stations = json::parse(read_all(o.text("--stations")));
  json out = json::array();
  for (const Mover& m : movers(o, start, seconds, table)) {
    for (const json& s : stations.at("stations")) {
      const Geodetic g{s.at("lat").get<double>() * kDeg, s.at("lon").get<double>() * kDeg, s.at("alt").get<double>()};
      const auto where = [&](Time t) -> Vec3 { return teme_to_ecef(t, table.at(t)) * m.at(t).r; };
      for (const Pass& p : find_passes(g, where, start, start + seconds, low)) {
        out.push_back({{"object", m.id}, {"name", m.name}, {"station", s.at("name")}, {"rise_ms", p.rise.us / 1000}, {"top_ms", p.top.us / 1000},
                       {"set_ms", p.set.us / 1000}, {"max_elevation", round_to(p.max_elevation / kDeg, 0.01)}});
      }
    }
  }
  std::sort(out.begin(), out.end(), [](const json& a, const json& b) { return a["rise_ms"] < b["rise_ms"]; });
  std::cout << out.dump() << '\n';
}

void write(const std::vector<std::uint8_t>& bytes) {
  if (std::fwrite(bytes.data(), 1, bytes.size(), stdout) != bytes.size()) throw std::runtime_error("the reader has gone");
}

int telemetry(const Options& o) {
#ifdef _WIN32
  (void)_setmode(_fileno(stdout), _O_BINARY);
#endif
  using Clock = std::chrono::steady_clock;
  const auto now = std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count();
  const Time start = o.has("--start") ? parse_time(o.text("--start")) : Time{now * 1'000'000};
  Spacecraft craft(start, static_cast<std::uint64_t>(o.number("--seed", 1, 0, 1e15)), rotation(o));
  if (o.has("--seconds")) {
    for (double i = 0; i < o.number("--seconds", 0, 0, 1e7); ++i) write(craft.step());
    return 0;
  }
  constexpr double kFastest = 600.0;
  double rate = o.number("--rate", 1, 0, kFastest);

  // Commands arrive on their own thread, because reading a line waits. It is left behind at the end: nothing can interrupt a wait for input.
  struct Mailbox {
    std::mutex m;
    std::condition_variable news;
    std::deque<std::string> lines;
    bool closed = false;
  };
  auto box = std::make_shared<Mailbox>();
  std::thread([box] {
    std::string line;
    while (std::getline(std::cin, line)) {
      const std::lock_guard lock(box->m);
      box->lines.push_back(line);
      box->news.notify_one();
    }
    const std::lock_guard lock(box->m);
    box->closed = true;
    box->news.notify_one();
  }).detach();

  auto due = Clock::now();
  while (true) {
    std::deque<std::string> lines;
    {
      std::unique_lock lock(box->m);
      const auto ready = [&] { return box->closed || !box->lines.empty(); };
      if (rate > 0) box->news.wait_until(lock, due, ready);
      else box->news.wait(lock, ready);
      lines.swap(box->lines);
      if (box->closed && lines.empty()) return 0;
    }
    for (const std::string& line : lines) {
      std::istringstream in(line);
      std::string word, name, state;
      in >> word;
      double r = -1;
      if (word == "quit") return 0;
      if (word == "rate" && in >> r && r >= 0 && r <= kFastest) {
        rate = r;
        due = Clock::now();
        continue;
      }
      const auto fault = word == "fault" && in >> name >> state ? std::ranges::find(tlm::kFaultNames, name) : tlm::kFaultNames.end();
      if (fault != tlm::kFaultNames.end() && (state == "on" || state == "off")) {
        craft.set(static_cast<tlm::Fault>(fault - tlm::kFaultNames.begin()), state == "on");
      } else {
        std::cerr << "not understood: " << line << '\n';
      }
    }
    if (rate <= 0 || Clock::now() < due) continue;
    // If the computer cannot keep up, or slept, simulated time slips rather than running to catch up.
    due = std::max(due, Clock::now() - std::chrono::milliseconds(200));
    while (due <= Clock::now()) {
      write(craft.step());
      due += std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(1.0 / rate));
    }
    std::fflush(stdout);
  }
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const std::string what = argc > 1 ? argv[1] : "";
    if (what == "tracks") {
      tracks({argc, argv, {"--elements", "--rotation", "--start", "--minutes", "--step", "--ephemeris", "--state"}});
    } else if (what == "passes") {
      passes({argc, argv, {"--elements", "--rotation", "--stations", "--start", "--hours", "--elevation", "--state"}});
    } else if (what == "telemetry") {
      const int code = telemetry({argc, argv, {"--rotation", "--start", "--seed", "--rate", "--seconds"}});
      std::fflush(stdout);
      std::_Exit(code);  // the thread that waits for input is still there
    } else {
      std::cerr << "usage: spacelab tracks|passes|telemetry ...  (see docs/icd.md)\n";
      return 2;
    }
  } catch (const std::exception& e) {
    std::cerr << "spacelab: " << e.what() << '\n';
    return 1;
  }
}
