#include "asp/flight.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <optional>

#include "asp/aircraft.hpp"
#include "asp/link.hpp"
#include "asp/sensors.hpp"
#include "asp/sim_os.hpp"
#include "fsw/computer.hpp"

namespace asp {

namespace {
fsw::Config config(const FlightSpec& f, double throttle) {
  fsw::Config c;
  for (const WaypointSpec& w : f.route) {
    c.route.points.at(c.route.count++) = {static_cast<std::int32_t>(std::llround(w.lat_deg * 1e7)), static_cast<std::int32_t>(std::llround(w.lon_deg * 1e7)),
                                          static_cast<float>(w.alt_m), static_cast<float>(w.airspeed_mps)};
  }
  c.throttle = static_cast<float>(throttle);
  return c;
}

std::string describe(fsw::Code c) {
  constexpr std::array<const char*, fsw::kUnitFaults> kinds{"silent", "damaged packets", "impossible values", "frozen", "disagrees with the others"};
  if (c < fsw::kAirDataLost) return std::string(fsw::kPortNames.at(c / fsw::kUnitFaults)) + " " + kinds.at(c % fsw::kUnitFaults);
  switch (c) {
    case fsw::kAirDataLost: return "no air data: holding attitude and power";
    case fsw::kAttitudeLost: return "no attitude: controls neutral";
    case fsw::kPositionLost: return "no GPS position";
    case fsw::kControlLate: return "CONTROL missed a deadline";
    case fsw::kControlStopped: return "CONTROL stopped: the monitor has taken over";
    case fsw::kTaskLate: return "a task missed a deadline";
    default: return "unknown code " + std::to_string(c);
  }
}
}  // namespace

struct PilotedAircraft::Impl final : fsw::Io {
  std::vector<FaultSpec> faults;
  Aircraft aircraft;
  Sensors sensors;
  std::vector<Link> links;
  SimOs os;
  fsw::Computer computer;
  std::uint64_t steps = 0, step_us;
  std::uint32_t command_seq = 0, telemetry_seq = 0;
  bool commanded = false, heard = false;
  double delay_s = 0.0;  // from measuring to moving the controls
  fsw::Packet telemetry;
  std::map<std::uint32_t, Event> journal;

  Impl(const AircraftSpec& s, const FlightSpec& flight, const std::string& data)
      : faults(flight.faults), aircraft(s, data), sensors(flight.faults, static_cast<std::uint64_t>(s.seed)),
        computer(config(flight, aircraft.state().throttle), os, *this), step_us(1000000U / s.rate_hz) {
    for (std::size_t i = 0; i < fsw::kPorts; ++i) links.emplace_back(flight.links.at(i), (static_cast<std::uint64_t>(s.seed) * 7919U) + 100U + i);
    if (!computer.start()) throw Error("the flight computer did not start");
  }

  std::size_t read(fsw::Port port, fsw::Buffer& into) override { return links.at(static_cast<std::size_t>(port)).receive(into, os.now_us()); }
  void write(fsw::Port port, std::span<const std::uint8_t> bytes) override { links.at(static_cast<std::size_t>(port)).send(bytes, os.now_us()); }

  void measure(std::uint64_t now) {
    if (now % (1000000U / Sensors::kRate) != 0) return;
    const VehicleState truth = aircraft.state();
    fsw::Buffer b{};
    for (std::size_t i = 0; i < fsw::kUnits; ++i) {
      const auto port = static_cast<fsw::Port>(i);
      if (port == fsw::Port::Gps && now % (1000000U / Sensors::kGpsRate) != 0) continue;
      const std::size_t n = sensors.measure(port, truth, b);
      if (n > 0) links[i].send(std::span<const std::uint8_t>(b).first(n), now);
    }
  }

  // The servos: they take the newest command, and hold it if no more come.
  void obey(std::uint64_t now) {
    fsw::Buffer b{};
    fsw::Packet p;
    Link& link = links[static_cast<std::size_t>(fsw::Port::Command)];
    while (const std::size_t n = link.receive(b, now)) {
      if (!fsw::decode(std::span<const std::uint8_t>(b).first(n), p) || p.port != fsw::Port::Command || p.count != 4) continue;
      if (commanded && static_cast<std::int32_t>(p.seq - command_seq) <= 0) continue;
      commanded = true;
      command_seq = p.seq;
      delay_s = static_cast<double>(static_cast<std::uint32_t>(now) - p.time_us) * 1e-6;
      aircraft.set_controls({static_cast<double>(p.real(0)), static_cast<double>(p.real(1)), static_cast<double>(p.real(2)), static_cast<double>(p.real(3))});
    }
  }

  void listen(std::uint64_t now) {
    fsw::Buffer b{};
    fsw::Packet p;
    Link& link = links[static_cast<std::size_t>(fsw::Port::Telemetry)];
    while (const std::size_t n = link.receive(b, now)) {
      if (!fsw::decode(std::span<const std::uint8_t>(b).first(n), p) || p.port != fsw::Port::Telemetry || p.count < 13) continue;
      if (heard && static_cast<std::int32_t>(p.seq - telemetry_seq) <= 0) continue;
      heard = true;
      telemetry_seq = p.seq;
      telemetry = p;
      if (p.count == 16) {
        const bool active = (p.words[15] & 0x100U) != 0U;
        const auto code = static_cast<fsw::Code>(p.words[15] & 0xFFU);
        journal.try_emplace(p.words[13], Event{p.words[14] * 1e-3, (active ? "" : "over: ") + describe(code)});
      }
    }
  }

  void load(std::uint64_t now) {
    const double t = static_cast<double>(now) * 1e-6;
    for (std::size_t task = 0; task < fsw::kJobs; ++task) {
      double factor = 1.0;
      for (const FaultSpec& f : faults) {
        if (f.task != static_cast<int>(task) || t < f.t || t >= f.until) continue;
        factor = f.kind == FaultKind::Hang ? 0.0 : f.value;
      }
      os.slow_down(task, factor);
    }
  }
};

PilotedAircraft::PilotedAircraft(const AircraftSpec& spec, const std::string& data) {
  if (!spec.flight) throw Error("has no flight_computer");
  impl_ = std::make_unique<Impl>(spec, *spec.flight, data);
}
PilotedAircraft::~PilotedAircraft() = default;

std::uint32_t PilotedAircraft::rate_hz() const { return impl_->aircraft.rate_hz(); }
bool PilotedAircraft::ended() const { return impl_->aircraft.ended(); }

void PilotedAircraft::step() {
  Impl& i = *impl_;
  const std::uint64_t now = i.steps * i.step_us;
  i.obey(now);
  i.load(now);
  i.measure(now);
  i.os.run_to(now + i.step_us);
  i.listen(now + i.step_us);
  i.aircraft.step();
  ++i.steps;
}

VehicleState PilotedAircraft::state() const {
  const Impl& i = *impl_;
  VehicleState s = i.aircraft.state();
  if (!i.heard) return s;
  const auto real = [&i](std::size_t k) { return static_cast<double>(i.telemetry.real(k)); };
  s.fc_mode = i.telemetry.words[0] & 0xFFU;
  s.fc_waypoint = (i.telemetry.words[0] >> 8U) & 0xFFU;
  s.fc_faults = i.telemetry.words[1] + (4294967296.0 * i.telemetry.words[2]);  // 41 bits: a double holds them exactly
  s.fc_eas = real(3);
  s.fc_alt = real(4);
  s.fc_roll = real(5);
  s.fc_pitch = real(6);
  s.fc_heading = real(7);
  s.fc_eas_cmd = real(8);
  s.fc_alt_cmd = real(9);
  s.fc_roll_cmd = real(10);
  s.fc_off_track = real(11);
  s.fc_delay = i.delay_s;
  return s;
}

std::vector<Event> PilotedAircraft::events() const {
  std::vector<Event> out;
  for (const auto& [n, e] : impl_->journal) out.push_back(e);
  return out;
}

}  // namespace asp
