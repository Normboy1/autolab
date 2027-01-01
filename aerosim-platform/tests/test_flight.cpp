// The flight computer flying a JSBSim aircraft.
#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>

#include "asp/orbit.hpp"
#include "asp/sensors.hpp"
#include "common.hpp"
#include "fsw/computer.hpp"

namespace {

using namespace asp;
using fsw::Port;

#ifdef ASP_SHORT
constexpr bool kShort = true;
#else
constexpr bool kShort = false;
#endif
constexpr double kDeg = std::numbers::pi / 180.0;
constexpr double kInTurn = 136.0;  // s; the first turn, banked about 25 degrees and climbing. Tests check that it is so
constexpr double kSettled = 70.0;  // s after a new waypoint; a change of 150 m takes 50 s

AircraftSpec mission(int turbulence, int seed) {
  AircraftSpec a;
  a.model = "c172p";
  a.rate_hz = 200;
  a.lat_deg = 40.0;
  a.lon_deg = -83.0;
  a.alt_m = 1000.0;
  a.airspeed_mps = 55.0;
  a.heading_deg = 90.0;
  a.wind_mps = {6.0, -5.3, 0.0};  // 8 m/s
  a.turbulence = turbulence;
  a.seed = seed;
  a.flight = FlightSpec{};
  a.flight->route = {{40.00, -82.92, 1000, 52}, {40.06, -82.92, 1150, 50}, {40.06, -83.00, 1150, 50}, {40.00, -83.00, 1000, 52}};
  return a;
}

struct Result {
  double bank = 0, alt = 0, eas = 0;  // the largest of each; all but bank only once settled
  double bank_at_fault = 0;            // when the first fault began
  double min_eas = 1e9, delay = 0, pitching = 0;  // pitching: RMS pitch rate, degrees a second. High when a control loop is unstable, even if height and speed look right
  std::uint64_t faults = 0;  // any that were ever active
  std::array<double, fsw::kCodes> found{};  // when each fault first showed
  VehicleState first, last;
  Status status = Status::Ok;
  double since = 0, before_alt = -1, count = 0;
};

std::uint64_t bits(const VehicleState& s) { return static_cast<std::uint64_t>(s.fc_faults); }

std::vector<Result> fly(const std::vector<AircraftSpec>& all, double seconds) {
  Scenario s;
  s.name = "test";
  s.duration_s = seconds;
  s.record_hz = 20;
  for (const AircraftSpec& a : all) s.vehicles.push_back({"a" + std::to_string(s.vehicles.size()), a});
  std::vector<Result> out(all.size());
  for (Result& r : out) r.found.fill(1e9);
  Engine engine(s, kData, 0);
  engine.run_to(s.moments(), [&](const Sample& x) {
    Result& r = out[x.vehicle];
    const VehicleState& v = x.state;
    if (x.moment == 0) r.first = v;
    const bool turned = v.fc_waypoint != r.last.fc_waypoint;
    r.last = v;
    r.status = x.status;
    r.bank = std::max(r.bank, std::abs(v.roll) / kDeg);
    const auto& faults = all[x.vehicle].flight->faults;
    if (!faults.empty() && std::abs(v.t - faults[0].t) < 0.01) r.bank_at_fault = std::abs(v.roll) / kDeg;
    r.delay = std::max(r.delay, v.fc_delay);
    for (std::size_t c = 0; c < fsw::kCodes; ++c) {
      if (((bits(v) >> c) & 1U) != 0U) r.found[c] = std::min(r.found[c], v.t);
    }
    r.faults |= bits(v);
    const double eas = v.tas * std::sqrt(v.rho / 1.225);
    r.min_eas = std::min(r.min_eas, eas);
    if (turned || v.fc_alt_cmd != r.before_alt) r.since = v.t;
    r.before_alt = v.fc_alt_cmd;
    if (v.t - r.since < kSettled) return;
    r.alt = std::max(r.alt, std::abs(v.alt - v.fc_alt_cmd));
    r.eas = std::max(r.eas, std::abs(eas - v.fc_eas_cmd));
    r.pitching += v.q * v.q;
    ++r.count;
  });
  for (Result& r : out) {
    EXPECT_EQ(r.status, Status::Ok);
    r.pitching = std::sqrt(r.pitching / std::max(r.count, 1.0)) / kDeg;
  }
  return out;
}

// Distance from the line between two waypoints, from the true position. Worked out on the ellipsoid, not on a flat Earth as in Guidance.
double off_line(const VehicleState& s, const WaypointSpec& a, const WaypointSpec& b) {
  const auto place = [](double lat, double lon) { return to_ecef({lat, lon, 0.0}); };
  const Vec3 p = place(a.lat_deg * kDeg, a.lon_deg * kDeg), q = place(b.lat_deg * kDeg, b.lon_deg * kDeg), x = place(s.lat, s.lon);
  const Vec3 up = (p + q).normalized();
  return std::abs((x - p).dot((q - p).cross(up).normalized()));
}

TEST(Flight, FollowsTheRoute) {
  VERIFIES("FSW-007");
  const AircraftSpec a = mission(0, 1);
  const auto& route = a.flight->route;
  Scenario s;
  s.name = "route";
  s.duration_s = 800;
  s.record_hz = 10;
  s.vehicles.push_back({"a", a});
  Engine engine(s, kData, 1);
  double off = 0, alt = 0, eas = 0, since = 0;
  std::size_t leg = 0, legs = 0;
  engine.run_to(s.moments(), [&](const Sample& x) {
    const VehicleState& v = x.state;
    const auto now = static_cast<std::size_t>(v.fc_waypoint);
    if (now != leg) {
      leg = now;
      since = v.t;
      ++legs;
    }
    if (v.t - since < kSettled || legs == 0) return;  // the first line starts wherever the first position was
    off = std::max(off, off_line(v, route[(leg + route.size() - 1) % route.size()], route[leg]));
    alt = std::max(alt, std::abs(v.alt - route[leg].alt_m));
    eas = std::max(eas, std::abs((v.tas * std::sqrt(v.rho / 1.225)) - route[leg].airspeed_mps));
  });
  EXPECT_GE(legs, 5U);  // once around, and on
  EXPECT_LT(off, 50.0);
  EXPECT_LT(alt, 15.0);
  EXPECT_LT(eas, 3.0);
  RecordProperty("off_line_m", std::to_string(off));
  RecordProperty("altitude_m", std::to_string(alt));
  RecordProperty("airspeed_mps", std::to_string(eas));
}

TEST(Flight, HoldsHeightInTurns) {
  VERIFIES("FSW-007");
  AircraftSpec a = mission(0, 1);
  for (WaypointSpec& w : a.flight->route) w.alt_m = 1000;
  Scenario s;
  s.name = "turns";
  s.duration_s = 420;
  s.record_hz = 10;
  s.vehicles.push_back({"a", a});
  Engine engine(s, kData, 1);
  double off = 0, bank = 0;
  engine.run_to(s.moments(), [&](const Sample& x) {
    if (x.state.t < 60) return;
    off = std::max(off, std::abs(x.state.alt - 1000));
    bank = std::max(bank, std::abs(x.state.roll) / kDeg);
  });
  EXPECT_GT(bank, 20.0);
  EXPECT_LT(off, 8.0);
  RecordProperty("altitude_m", std::to_string(off));
}

struct Case {
  FaultSpec fault;
  double expect_after = 0;  // seconds after which the error is beyond the limit; negative: need not be reported
};

// Every signal of a unit with every kind of fault, and the whole unit with those that take all of it.
std::vector<Case> cases(int unit, double t) {
  static const std::array<std::vector<double>, 3> limits{{{5, 30, 4}, {4 * kDeg, 4 * kDeg, 10 * kDeg, 0.15, 0.15, 0.15}, {25, 25, 25, 25}}};
  const auto& limit = limits.at(unit < 3 ? 0U : unit < 6 ? 1U : 2U);
  std::vector<Case> out;
  const auto add = [&](int signal, FaultKind kind, double value, double after) {
    FaultSpec f;
    f.t = t;
    f.unit = unit;
    f.signal = signal;
    f.kind = kind;
    f.value = value;
    out.push_back({f, after});
  };
  for (const FaultKind k : {FaultKind::Silent, FaultKind::Invalid, FaultKind::Frozen}) add(-1, k, 0, 0);
  for (std::size_t s = 0; s < limit.size(); ++s) {
    const double big = 4 * limit[s];
    const auto i = static_cast<int>(s);
    const bool gps_speed = unit == 6 && s >= 2;
    // One receiver cannot show that it has been wrong by the same distance since its first position: there is nothing to compare it with.
    const double after = unit == 6 && s < 2 && t == 0.0 ? -1 : gps_speed ? 25.0 / big : 0;
    add(i, FaultKind::Bias, big, after);
    add(i, FaultKind::Bias, -big, after);
    add(i, FaultKind::Bias, 0.7 * limit[s], -1);           // too small to be sure of
    add(i, FaultKind::Drift, limit[s] / 5, gps_speed ? -1 : 8);  // reaches the limit after 5 s, and 1.6 times that after 8 s
    add(i, FaultKind::Noise, big, -1);                     // often within the limit by chance
    add(i, FaultKind::Frozen, 0, 0);
  }
  return out;
}

TEST(Flight, SurvivesAnySingleSensorFault) {
  VERIFIES("FSW-003,FSW-004,FSW-006");
  std::vector<Case> what;
  std::size_t n = 0;
  for (const double t : {0.0, 60.0, kInTurn}) {  // from the start, in level flight, in a climbing turn
    for (const int unit : {0, 2, 3, 4, 6}) {
      for (const Case& c : cases(unit, t)) {
        if (!kShort || n++ % 23 == 0) what.push_back(c);
      }
    }
  }
  std::vector<AircraftSpec> all;
  for (const Case& c : what) {
    all.push_back(mission(3, 11));
    all.back().flight->faults = {c.fault};
  }
  const std::vector<Result> r = fly(all, 240.0);
  Result worst;
  double slowest = 0;
  for (std::size_t i = 0; i < r.size(); ++i) {
    const FaultSpec& f = what[i].fault;
    const auto label = testing::Message() << fsw::kPortNames.at(static_cast<std::size_t>(f.unit)) << " signal " << f.signal << " kind " << static_cast<int>(f.kind)
                                          << " value " << f.value << " at " << f.t;
    EXPECT_LT(r[i].bank, 45.0) << label;
    if (f.t == kInTurn) {
      EXPECT_GT(r[i].bank_at_fault, 20.0) << label;
    }
    EXPECT_LT(r[i].alt, 40.0) << label;
    EXPECT_LT(r[i].eas, 10.0) << label;
    EXPECT_LT(r[i].pitching, 5.0) << label;
    worst.bank = std::max(worst.bank, r[i].bank);
    worst.alt = std::max(worst.alt, r[i].alt);
    worst.eas = std::max(worst.eas, r[i].eas);
    const auto first = static_cast<std::size_t>(f.unit) * fsw::kUnitFaults;
    double found = 1e9;
    for (std::size_t c = 0; c < fsw::kCodes; ++c) {
      if (c >= first && c < first + fsw::kUnitFaults) {
        found = std::min(found, r[i].found[c]);
      } else if (c != fsw::kPositionLost || f.unit != 6) {
        EXPECT_EQ(r[i].found[c], 1e9) << label << " also gave code " << c;  // nothing else is blamed
      }
    }
    if (what[i].expect_after >= 0) {
      EXPECT_LT(found, f.t + what[i].expect_after + 2.0) << label;
      slowest = std::max(slowest, found - f.t - what[i].expect_after);
      // And it must be the right name for the fault.
      const auto kind = f.kind == FaultKind::Silent    ? fsw::UnitFault::Silent
                        : f.kind == FaultKind::Invalid ? fsw::UnitFault::Range
                        : f.kind == FaultKind::Frozen  ? fsw::UnitFault::Frozen
                                                       : fsw::UnitFault::Disagrees;
      EXPECT_EQ(found, r[i].found[fsw::code(static_cast<Port>(f.unit), kind)]) << label;
    }
  }
  RecordProperty("flights", std::to_string(r.size()));
  RecordProperty("bank_deg", std::to_string(worst.bank));
  RecordProperty("altitude_m", std::to_string(worst.alt));
  RecordProperty("airspeed_mps", std::to_string(worst.eas));
  RecordProperty("slowest_report_s", std::to_string(slowest));
}

TEST(Flight, NoFalseAlarms) {
  VERIFIES("FSW-006");
  // 75 minutes, because the time in the packets wraps after 71.
  const std::vector<Result> r = fly({mission(3, 21), mission(3, 22), mission(3, 23)}, kShort ? 300.0 : 4500.0);
  for (const Result& x : r) {
    EXPECT_EQ(x.faults, 0U);
    EXPECT_LT(x.bank, 45.0);
    EXPECT_LT(x.alt, 40.0);
    EXPECT_LT(x.pitching, 5.0);
    EXPECT_LT(x.delay, 0.02);
  }
}

TEST(Flight, ToleratesBadLinks) {
  VERIFIES("FSW-005,FSW-009");
  std::vector<AircraftSpec> all;
  for (int seed = 31; seed < (kShort ? 33 : 37); ++seed) {
    all.push_back(mission(3, seed));
    all.back().flight->links.fill({100.0, 50.0, 0.2, 0.0});
    all.push_back(mission(3, seed));
    all.back().flight->links.fill({0.0, 0.0, 0.0, 0.05});  // one packet in twenty damaged
  }
  std::uint64_t damaged = 0;
  for (std::size_t i = 0; i < fsw::kUnits; ++i) damaged |= std::uint64_t{1} << fsw::code(static_cast<Port>(i), fsw::UnitFault::Damaged);
  Result worst;
  for (const Result& r : fly(all, 360.0)) {
    EXPECT_LT(r.bank, 45.0);
    EXPECT_LT(r.alt, 40.0);
    EXPECT_LT(r.eas, 10.0);
    EXPECT_LT(r.pitching, 5.0);
    EXPECT_EQ(r.faults & ~damaged, 0U);  // damage may be reported, but no sensor may be blamed
    worst.pitching = std::max(worst.pitching, r.pitching);
    worst.bank = std::max(worst.bank, r.bank);
    worst.alt = std::max(worst.alt, r.alt);
    worst.eas = std::max(worst.eas, r.eas);
    worst.delay = std::max(worst.delay, r.delay);
  }
  EXPECT_GT(worst.delay, 0.25);  // there and back
  RecordProperty("bank_deg", std::to_string(worst.bank));
  RecordProperty("altitude_m", std::to_string(worst.alt));
  RecordProperty("airspeed_mps", std::to_string(worst.eas));
  RecordProperty("pitch_rate_rms_dps", std::to_string(worst.pitching));
  RecordProperty("longest_delay_s", std::to_string(worst.delay));
}

AircraftSpec stuck(fsw::Job job, FaultKind kind, double value, double t) {
  AircraftSpec a = mission(3, 41);
  FaultSpec f;
  f.t = t;
  f.task = static_cast<int>(job);
  f.kind = kind;
  f.value = value;
  a.flight->faults = {f};
  return a;
}

TEST(Flight, MonitorTakesOverFromAStuckTask) {
  VERIFIES("FSW-003,FSW-010");
  // In level flight, and in the middle of a turn.
  const std::vector<Result> r = fly({stuck(fsw::Job::Control, FaultKind::Hang, 0, 60.0), stuck(fsw::Job::Control, FaultKind::Hang, 0, kInTurn),
                                     stuck(fsw::Job::Telemetry, FaultKind::Hang, 0, 60.0), stuck(fsw::Job::Control, FaultKind::Slow, 3.0, 60.0)}, 200.0);
  EXPECT_LE(r[0].found[fsw::kControlStopped], 60.1501);  // 100 ms, and up to 50 until the next telemetry
  EXPECT_LE(r[1].found[fsw::kControlStopped], kInTurn + 0.1501);
  EXPECT_GT(r[1].bank_at_fault, 20.0);
  for (std::size_t i = 0; i < 2; ++i) EXPECT_EQ(r[i].last.fc_mode, static_cast<double>(fsw::Mode::Backup));
  for (const Result& x : r) {
    EXPECT_LT(x.bank, 45.0);
    EXPECT_GT(x.min_eas, 30.0);
  }
  EXPECT_LT(r[3].found[fsw::kControlLate], 60.2);  // slow, but alive: reported and not taken over
  EXPECT_EQ(r[3].found[fsw::kControlStopped], 1e9);
  RecordProperty("bank_deg", std::to_string(std::max(r[0].bank, r[1].bank)));

  // A task that comes back after the monitor took over must not fight it for the controls.
  AircraftSpec back = stuck(fsw::Job::Control, FaultKind::Slow, 40.0, 60.0);
  back.flight->faults[0].until = 61.0;
  EXPECT_EQ(fly({back}, 70.0)[0].last.fc_mode, static_cast<double>(fsw::Mode::Backup));
}

TEST(Flight, DegradesInSteps) {
  VERIFIES("FSW-011");
  AircraftSpec air = mission(2, 51), attitude = mission(2, 51);
  for (int i = 0; i < 3; ++i) {
    FaultSpec f;
    f.t = 60.0 + (5.0 * i);
    f.kind = FaultKind::Silent;
    f.unit = i;
    air.flight->faults.push_back(f);
    f.unit = 3 + i;
    attitude.flight->faults.push_back(f);
  }
  const std::vector<Result> r = fly({air, attitude}, 110.0);
  EXPECT_EQ(r[0].last.fc_mode, static_cast<double>(fsw::Mode::Hold));
  EXPECT_NEAR(r[0].found[fsw::kAirDataLost], 70.2, 0.1);
  EXPECT_LT(r[0].bank, 45.0);
  EXPECT_GT(r[0].min_eas, 40.0);
  EXPECT_EQ(r[1].last.fc_mode, static_cast<double>(fsw::Mode::Neutral));
  EXPECT_LT(r[1].bank, 45.0);
  EXPECT_EQ(r[1].last.elevator, r[1].first.elevator);
  EXPECT_EQ(r[1].last.aileron, r[1].first.aileron);
  EXPECT_EQ(r[1].last.rudder, r[1].first.rudder);
  EXPECT_EQ(r[1].last.throttle, r[1].first.throttle);
}

TEST(Sensors, FaultsAreAsLargeAsAsked) {
  VERIFIES("FSW-004");
  VehicleState truth;
  truth.t = 70.0;
  truth.rx = earth::kA;
  truth.tas = 50.0;
  truth.rho = 1.225;
  const auto airspeed = [&truth](std::vector<FaultSpec> faults) {
    Sensors sensors(std::move(faults), 1);
    fsw::Buffer b{};
    fsw::Packet p;
    const std::size_t n = sensors.measure(Port::Air1, truth, b);
    EXPECT_TRUE(fsw::decode(std::span<const std::uint8_t>(b).first(n), p));
    return static_cast<double>(p.real(0));
  };
  FaultSpec f;
  f.t = 60.0;
  f.unit = 0;
  f.signal = 0;
  f.value = 2.0;
  EXPECT_NEAR(airspeed({f}) - airspeed({}), 2.0, 1e-4);
  f.kind = FaultKind::Drift;
  EXPECT_NEAR(airspeed({f}) - airspeed({}), 20.0, 1e-4);  // 2 a second for 10 s
  f.until = 65.0;
  EXPECT_EQ(airspeed({f}), airspeed({}));
}

TEST(Flight, ObeysOnlyTheNewestCommand) {
  VERIFIES("FSW-008");
  Scenario s;
  s.name = "overtaking";
  s.duration_s = 20;
  s.record_hz = 200;
  s.vehicles.push_back({"a", mission(0, 1)});
  std::get<AircraftSpec>(s.vehicles[0].spec).flight->links[static_cast<std::size_t>(Port::Command)].jitter_ms = 100.0;
  Engine engine(s, kData, 1);
  double newest = 0, longest = 0, before = 0;
  int obeyed = 0;
  engine.run_to(s.moments(), [&](const Sample& x) {
    const double delay = x.state.fc_delay;
    if (delay == before) return;  // no new command in this step
    before = delay;
    const double measured = x.state.t - 0.005 - delay;  // obeyed at the start of the step
    EXPECT_GT(measured, newest - 1e-9);
    newest = measured;
    longest = std::max(longest, delay);
    ++obeyed;
  });
  EXPECT_GT(obeyed, 100);
  EXPECT_GT(longest, 0.03);  // so there was something to overtake
}

TEST(Sensors, GroundVelocityMatchesTheTrack) {
  VERIFIES("FSW-002");
  const Scenario s = mixed(20.0);
  Engine engine(s, kData, 1);
  VehicleState before;
  engine.run_to(s.moments(), [&](const Sample& x) {
    if (x.vehicle != 0) return;
    if (x.moment > 0) {
      const Velocity a = ground_velocity(before), b = ground_velocity(x.state);
      const double dt = x.state.t - before.t;
      EXPECT_NEAR((x.state.alt - before.alt) / dt, -(a.d + b.d) / 2, 0.02);
      const Vec3 step = to_ecef({x.state.lat, x.state.lon, before.alt}) - to_ecef({before.lat, before.lon, before.alt});
      EXPECT_NEAR(step.norm() / dt, std::hypot((a.n + b.n) / 2, (a.e + b.e) / 2), 0.05);
      const double east = std::remainder(x.state.lon - before.lon, 2 * std::numbers::pi) * earth::kA * std::cos(before.lat);
      EXPECT_NEAR(east / dt, (a.e + b.e) / 2, 0.3);
    }
    before = x.state;
  });
}

}  // namespace
