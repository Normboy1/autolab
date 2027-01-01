// The command line: run a scenario, replay and check a recording, export it, measure speed.
#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <iomanip>
#include <iostream>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "asp/engine.hpp"
#include "asp/log.hpp"
#include "asp/scenario.hpp"

namespace {

constexpr const char* kUsage = R"(aerosim: civilian aircraft and spacecraft simulation

  aerosim run SCENARIO.json [--out FILE.asp] [--threads N]   simulate and record
  aerosim replay FILE.asp [--threads N]                      simulate again and compare bit for bit
  aerosim export FILE.asp [--out FILE.csv]                   recording to CSV
  aerosim info FILE.asp                                      what is in a recording, and is it whole
  aerosim bench SCENARIO.json [--copies N]                   speed for 1, 2, 4 ... threads

  --data DIR   JSBSim's folder with aircraft/, engine/ and systems/ (built in: the copy used by the build)
)";

struct Args {
  std::string command, file, out, data = ASP_JSBSIM_DATA;
  unsigned threads = 0;
  int copies = 32;
};

int whole(const std::string& flag, const std::string& text, int low, int high) {
  std::size_t used = 0;
  int n = 0;
  try {
    n = std::stoi(text, &used);
  } catch (const std::exception&) {
    used = 0;
  }
  if (used == 0 || used != text.size() || n < low || n > high) {
    throw asp::Error(flag + " must be a whole number from " + std::to_string(low) + " to " + std::to_string(high));
  }
  return n;
}

Args parse(const std::vector<std::string>& in) {
  Args a;
  for (std::size_t i = 0; i < in.size(); ++i) {
    const std::string& s = in[i];
    if (s.starts_with("--")) {
      if (i + 1 >= in.size()) throw asp::Error(s + " needs a value");
      const std::string& v = in[++i];
      if (s == "--out") a.out = v;
      else if (s == "--data") a.data = v;
      else if (s == "--threads") a.threads = static_cast<unsigned>(whole(s, v, 1, 64));
      else if (s == "--copies") a.copies = whole(s, v, 1, 1000);
      else throw asp::Error("unknown option " + s);
    } else if (a.command.empty()) {
      a.command = s;
    } else if (a.file.empty()) {
      a.file = s;
    } else {
      throw asp::Error("unexpected \"" + s + "\"");
    }
  }
  return a;
}

double seconds_since(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

int run(const Args& a) {
  const asp::Scenario s = asp::load_scenario(a.file);
  const std::string path = a.out.empty() ? s.name + ".asp" : a.out;
  asp::Engine engine(s, a.data, a.threads);
  asp::LogWriter log(path, asp::make_header(s, a.data));
  const auto start = std::chrono::steady_clock::now();
  std::vector<asp::Sample> last(s.vehicles.size());
  engine.run_to(s.moments(), [&](const asp::Sample& x) {
    log.add(x);
    last[x.vehicle] = x;
  });
  log.finish();
  const double wall = seconds_since(start);
  std::cout << std::fixed;
  bool fault = false;
  for (const asp::Sample& x : last) {
    std::cout << std::left << std::setw(16) << s.vehicles[x.vehicle].name << std::setw(6) << to_string(x.status) << std::right
              << "  t " << std::setprecision(1) << x.state.t << " s   altitude " << x.state.alt << " m   "
              << engine.reason(x.vehicle) << "\n";
    fault = fault || x.status == asp::Status::Fault;
  }
  for (std::size_t i = 0; i < s.vehicles.size(); ++i) {
    for (const asp::Event& e : engine.events(i)) {
      std::cout << std::setprecision(2) << std::setw(9) << e.t << " s  " << s.vehicles[i].name << ": " << e.text << "\n";
    }
  }
  std::cout << std::setprecision(2) << s.duration_s << " s simulated in " << wall << " s (" << std::setprecision(0)
            << s.duration_s / wall << "x real time) with " << engine.threads() << " threads\n"
            << log.records() << " records in " << path << ", hash " << std::hex << log.hash() << "\n";
  return fault ? 1 : 0;
}

int replay(const Args& a) {
  asp::LogReader log(a.file);
  const auto header = nlohmann::json::parse(log.header());
  const asp::Scenario s = asp::parse_scenario(header.at("scenario").dump());
  const auto now = nlohmann::json::parse(asp::make_header(s, a.data));
  if (header.at("build") != now.at("build")) {
    std::cout << "note: recorded by another build, so the last digits may differ\n  then " << header.at("build") << "\n  now  "
              << now.at("build") << "\n";
  }
  if (header.at("model_hash") != now.at("model_hash")) std::cout << "note: the aircraft files have changed since this was recorded\n";
  asp::Engine engine(s, a.data, a.threads);
  std::string difference;
  std::uint64_t compared = 0;
  engine.run_to(s.moments(), [&](const asp::Sample& x) {
    if (!difference.empty()) return;
    const std::optional<asp::Sample> y = log.next();
    const std::string at = "vehicle " + s.vehicles[x.vehicle].name + ", t = " + std::to_string(x.state.t) + " s: ";
    if (!y) {
      difference = at + "the recording ends here";
      return;
    }
    if (y->vehicle != x.vehicle || y->moment != x.moment || y->status != x.status) difference = at + "vehicle, moment or status";
    for (const asp::Field& f : asp::kFields) {
      const double then = y->state.*f.value, again = x.state.*f.value;
      if (difference.empty() && std::bit_cast<std::uint64_t>(then) != std::bit_cast<std::uint64_t>(again)) {
        std::ostringstream o;
        o << std::setprecision(17) << at << f.name << " was " << then << ", now " << again << " " << f.unit;
        difference = o.str();
      }
    }
    ++compared;
  });
  if (difference.empty() && log.next()) difference = "the recording goes on after the scenario ends";
  if (!difference.empty()) {
    std::cout << "DIFFERENT  first at " << difference << "\n";
    return 1;
  }
  std::cout << "IDENTICAL  " << compared << " records, bit for bit, with " << engine.threads() << " threads\n";
  return 0;
}

int export_csv(const Args& a) {
  asp::LogReader log(a.file);
  const auto header = nlohmann::json::parse(log.header());
  const asp::Scenario s = asp::parse_scenario(header.at("scenario").dump());
  const std::string path = a.out.empty() ? a.file + ".csv" : a.out;
  std::ofstream out(path);
  if (!out) throw asp::Error("cannot write " + path);
  out << "vehicle,status";
  for (const asp::Field& f : asp::kFields) out << "," << f.name << " [" << f.unit << "]";
  out << "\n" << std::setprecision(17);
  while (const auto x = log.next()) {
    if (x->vehicle >= s.vehicles.size()) throw asp::Error(a.file + ": a record names a vehicle that is not in the scenario");
    std::string name = s.vehicles[x->vehicle].name;
    for (std::size_t i = 0; (i = name.find('"', i)) != std::string::npos; i += 2) name.insert(i, 1, '"');
    out << '"' << name << "\"," << to_string(x->status);
    for (const asp::Field& f : asp::kFields) out << "," << x->state.*f.value;
    out << "\n";
  }
  out.close();
  if (!out) throw asp::Error("could not write all of " + path);
  std::cout << log.records() << " rows in " << path << "\n";
  return 0;
}

int info(const Args& a) {
  asp::LogReader log(a.file);
  const auto h = nlohmann::json::parse(log.header());
  std::cout << "scenario  " << h.at("scenario").at("name").get<std::string>() << ", " << h.at("scenario").at("duration_s") << " s\n"
            << "build     " << h.at("build") << "\n";
  for (const auto& v : h.at("scenario").at("vehicles")) std::cout << "vehicle   " << v.at("name").get<std::string>() << " (" << v.at("type").get<std::string>() << ")\n";
  while (log.next()) {
  }
  std::cout << "records   " << log.records() << ", whole and undamaged, hash " << std::hex << log.hash() << "\n";
  return 0;
}

int bench(const Args& a) {
  asp::Scenario s = asp::load_scenario(a.file);
  const std::vector<asp::VehicleSpec> one = s.vehicles;
  s.vehicles.clear();
  for (int i = 0; i < a.copies; ++i) s.vehicles.insert(s.vehicles.end(), one.begin(), one.end());
  double steps = 0.0;
  for (const asp::VehicleSpec& v : s.vehicles) steps += std::visit([](const auto& x) { return static_cast<double>(x.rate_hz); }, v.spec) * s.duration_s;
  const unsigned cores = std::max(1U, std::thread::hardware_concurrency());
  std::cout << s.vehicles.size() << " vehicles, " << s.duration_s << " s, " << cores << " processors\n"
            << "threads   seconds   x real time   steps/s      speed-up\n" << std::fixed;
  double first = 0.0;
  std::vector<unsigned> counts;
  for (unsigned n = 1; n < cores; n *= 2) counts.push_back(n);
  counts.push_back(cores);
  for (const unsigned n : counts) {
    double best = 1e300;
    for (int repeat = 0; repeat < 3; ++repeat) {
      asp::Engine engine(s, a.data, n);
      const auto start = std::chrono::steady_clock::now();
      engine.run_to(s.moments(), nullptr);
      best = std::min(best, seconds_since(start));
      for (std::size_t i = 0; i < s.vehicles.size(); ++i) {  // a vehicle that stops early would flatter the result
        if (engine.status(i) != asp::Status::Ok) throw asp::Error("vehicle " + s.vehicles[i].name + " did not last the whole time: nothing to measure");
      }
    }
    if (n == 1) first = best;
    std::cout << std::setw(7) << n << std::setw(10) << std::setprecision(3) << best << std::setw(14) << std::setprecision(0) << s.duration_s / best
              << std::setw(10) << steps / best << std::setw(14) << std::setprecision(2) << first / best << "\n";
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Args a = parse({argv + 1, argv + argc});
    if (a.command.empty() || a.command == "help" || a.file.empty()) {
      std::cout << kUsage;
      return a.command.empty() || a.command == "help" ? 0 : 2;
    }
    if (a.command == "run") return run(a);
    if (a.command == "replay") return replay(a);
    if (a.command == "export") return export_csv(a);
    if (a.command == "info") return info(a);
    if (a.command == "bench") return bench(a);
    throw asp::Error("unknown command \"" + a.command + "\"");
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 2;
  }
}
