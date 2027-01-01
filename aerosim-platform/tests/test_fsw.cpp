// The flight software and the simulated parts around it, without an aircraft.
#include <array>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <new>

#include "asp/link.hpp"
#include "asp/sim_os.hpp"
#include "common.hpp"
#include "fsw/computer.hpp"
#include "fsw/math.hpp"

namespace {
std::atomic<long> allocations{0};
}

// Counts every use of the heap in this program.
void* operator new(std::size_t n) {
  ++allocations;
  if (void* p = std::malloc(n == 0 ? 1 : n)) return p;  // NOLINT
  throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }               // NOLINT
void operator delete(void* p, std::size_t) noexcept { std::free(p); }  // NOLINT

namespace {

using fsw::Port;

fsw::Packet packet(Port port, std::uint32_t seq, std::initializer_list<float> values) {
  fsw::Packet p;
  p.port = port;
  p.seq = seq;
  p.time_us = seq * 20000;
  for (const float v : values) p.add(v);
  return p;
}

TEST(Packet, SurvivesTheTrip) {
  VERIFIES("FSW-008");
  fsw::Buffer b{};
  fsw::Packet p = packet(Port::Iru2, 77, {1.5F, -2.25F, 0.0F});
  p.add(std::int32_t{-5});
  const std::size_t n = fsw::encode(p, b);
  EXPECT_EQ(n, 32U);
  fsw::Packet q;
  ASSERT_TRUE(fsw::decode(std::span<const std::uint8_t>(b).first(n), q));
  EXPECT_EQ(q.port, Port::Iru2);
  EXPECT_EQ(q.seq, 77U);
  EXPECT_EQ(q.time_us, 1540000U);
  EXPECT_EQ(q.count, 4U);
  EXPECT_EQ(q.real(1), -2.25F);
  EXPECT_EQ(q.whole(3), -5);
}

TEST(Packet, RejectsAnyDamage) {
  VERIFIES("FSW-008");
  fsw::Buffer b{};
  fsw::Packet q;
  const std::size_t n = fsw::encode(packet(Port::Air1, 1, {50.0F, 1000.0F, 0.0F}), b);
  for (std::size_t bit = 0; bit < n * 8; ++bit) {
    fsw::Buffer bad = b;
    bad[bit / 8] = static_cast<std::uint8_t>(bad[bit / 8] ^ (1U << (bit % 8)));
    EXPECT_FALSE(fsw::decode(std::span<const std::uint8_t>(bad).first(n), q)) << "bit " << bit;
  }
  for (std::size_t k = 0; k < n; ++k) EXPECT_FALSE(fsw::decode(std::span<const std::uint8_t>(b).first(k), q)) << k << " bytes";
  // A whole packet whose length byte lies.
  for (const std::uint8_t words : {std::uint8_t{2}, std::uint8_t{4}, std::uint8_t{255}}) {
    fsw::Buffer lie = b;
    lie[3] = words;
    const std::uint32_t sum = fsw::crc32(std::span<const std::uint8_t>(lie).first(n - 4));
    for (std::size_t i = 0; i < 4; ++i) lie[n - 4 + i] = static_cast<std::uint8_t>(sum >> (8 * i));
    EXPECT_FALSE(fsw::decode(std::span<const std::uint8_t>(lie).first(n), q));
  }
  asp::Random random(1);
  for (int i = 0; i < 100000; ++i) {
    for (auto& x : b) x = static_cast<std::uint8_t>(random.bits());
    EXPECT_FALSE(fsw::decode(std::span<const std::uint8_t>(b).first(random.bits() % (b.size() + 1)), q));
  }
}

// Seven sensors that say whatever a test wants.
class Bench final : public fsw::Io {
 public:
  std::array<std::array<float, 6>, fsw::kUnits> say{};
  std::array<bool, fsw::kUnits> speaks{};
  std::array<std::uint32_t, fsw::kUnits> seq{};
  std::array<fsw::Buffer, fsw::kUnits> waiting{};
  std::array<std::size_t, fsw::kUnits> size{};
  std::uint32_t commands = 0;
  fsw::Packet command, telemetry;

  Bench() {
    speaks.fill(true);
    for (std::size_t i = 0; i < 3; ++i) say[i] = {53.0F, 1000.0F, 0.0F};
    for (std::size_t i = 3; i < 6; ++i) say[i] = {0.0F, 0.02F, 1.0F, 0.0F, 0.0F, 0.0F};
  }
  std::size_t read(Port port, fsw::Buffer& into) override {
    const auto i = static_cast<std::size_t>(port);
    into = waiting[i];
    const std::size_t n = size[i];
    size[i] = 0;
    return n;
  }
  void write(Port port, std::span<const std::uint8_t> bytes) override {
    fsw::Packet& p = port == Port::Command ? command : telemetry;
    EXPECT_TRUE(fsw::decode(bytes, p));
    if (port == Port::Command) ++commands;
  }
  void measure(std::uint64_t now_us) {
    for (std::size_t i = 0; i < fsw::kUnits; ++i) {
      if (!speaks[i]) continue;
      fsw::Packet p;
      p.port = static_cast<Port>(i);
      p.seq = ++seq[i];
      p.time_us = static_cast<std::uint32_t>(now_us);
      const float hum = (seq[i] % 2 == 0) ? 1e-3F : -1e-3F;  // real sensors are never perfectly still
      if (i < 6) {
        for (std::size_t k = 0; k < (i < 3 ? 3U : 6U); ++k) p.add(say[i][k] + hum);
      } else {
        const auto wobble = static_cast<std::int32_t>(seq[i] % 2);
        p.add(400000000 + wobble);
        p.add(-830000000 + wobble);
        p.add(hum);
        p.add(hum);
      }
      size[i] = fsw::encode(p, waiting[i]);
    }
  }
  [[nodiscard]] std::uint64_t faults() const { return telemetry.words[1] + (std::uint64_t{telemetry.words[2]} << 32U); }
  [[nodiscard]] bool has(fsw::Code c) const { return ((faults() >> c) & 1U) != 0; }
};

fsw::Config north() {
  fsw::Config c;
  c.route.points[0] = {410000000, -830000000, 1100.0F, 55.0F};
  c.route.count = 1;
  c.throttle = 0.7F;
  return c;
}

struct Lab {
  Bench bench;
  asp::SimOs os;
  fsw::Computer computer{north(), os, bench};
  std::uint64_t now = 0;
  Lab() { EXPECT_TRUE(computer.start()); }
  void run(double seconds) {
    const std::uint64_t end = now + static_cast<std::uint64_t>(std::llround(seconds * 1e6));
    for (; now < end; now += 20000) {
      bench.measure(now);
      os.run_to(now + 20000);
    }
  }
};

TEST(FlightComputer, NeedsOnlyPackets) {
  VERIFIES("FSW-002");
  Lab lab;
  lab.run(5.0);
  EXPECT_NEAR(lab.bench.commands, 250, 3);
  EXPECT_EQ(lab.bench.telemetry.words[0], static_cast<std::uint32_t>(fsw::Mode::Route));
  EXPECT_EQ(lab.bench.faults(), 0U);
  // It is below and to the right of where it should be, and says so in the right directions.
  EXPECT_LT(lab.bench.command.real(0), 0.0F);  // nose up
  EXPECT_LT(lab.bench.command.real(1), 0.0F);  // roll left, from heading 57 to north
  EXPECT_GT(lab.bench.command.real(3), 0.0F);  // more power
}

TEST(FlightComputer, SaysNothingWithoutSensors) {
  VERIFIES("FSW-002,FSW-003");
  Lab lab;
  lab.bench.speaks.fill(false);
  lab.run(3.0);
  EXPECT_EQ(lab.bench.commands, 0U);
  for (std::size_t i = 0; i < fsw::kUnits; ++i) EXPECT_TRUE(lab.bench.has(fsw::code(static_cast<Port>(i), fsw::UnitFault::Silent))) << i;
  EXPECT_TRUE(lab.bench.has(fsw::kAirDataLost));
  EXPECT_TRUE(lab.bench.has(fsw::kAttitudeLost));
  EXPECT_TRUE(lab.bench.has(fsw::kPositionLost));
}

TEST(FlightComputer, NamesImpossibleValuesAndForgivesThem) {
  VERIFIES("FSW-003");
  constexpr fsw::Code kRange = fsw::code(Port::Air3, fsw::UnitFault::Range);
  Lab lab;
  lab.run(2.0);
  lab.bench.say[2][1] = std::nanf("");
  lab.run(0.3);
  EXPECT_EQ(lab.bench.faults(), std::uint64_t{1} << kRange);
  lab.bench.say[2][1] = 1000.0F;
  lab.run(0.8);
  EXPECT_TRUE(lab.bench.has(kRange));  // not at the first good value
  lab.run(0.5);
  EXPECT_EQ(lab.bench.faults(), 0U);
}

TEST(FlightComputer, UsesNoHeap) {
  VERIFIES("FSW-012");
  Lab lab;
  const long before = allocations;
  lab.run(2.0);
  lab.bench.say[0][0] = 90.0F;
  lab.bench.speaks[4] = false;
  lab.run(4.0);
  EXPECT_EQ(allocations - before, 0);
  EXPECT_TRUE(lab.bench.has(fsw::code(Port::Air1, fsw::UnitFault::Disagrees)));
  EXPECT_TRUE(lab.bench.has(fsw::code(Port::Iru2, fsw::UnitFault::Silent)));
}

TEST(Inputs, IgnoresLateAndRepeatedPackets) {
  VERIFIES("FSW-008");
  Bench bench;
  fsw::Inputs inputs;
  const auto give = [&](std::uint32_t seq, float speed) {
    for (std::size_t i = 0; i < 3; ++i) bench.size[i] = fsw::encode(packet(static_cast<Port>(i), seq, {speed, 1000.0F, 0.0F}), bench.waiting[i]);
  };
  give(10, 50.0F);
  inputs.step(bench, 0);
  EXPECT_EQ(inputs.estimate().eas, 50.0F);
  give(10, 51.0F);
  inputs.step(bench, 20000);
  EXPECT_EQ(inputs.estimate().eas, 50.0F);
  give(9, 52.0F);
  inputs.step(bench, 40000);
  EXPECT_EQ(inputs.estimate().eas, 50.0F);
  give(11, 53.0F);
  inputs.step(bench, 60000);
  EXPECT_EQ(inputs.estimate().eas, 53.0F);
}

TEST(Inputs, VotesAcrossNorth) {
  VERIFIES("FSW-004");
  Bench bench;
  bench.say[3][2] = 6.27F;
  bench.say[4][2] = 0.01F;
  bench.say[5][2] = 0.03F;
  fsw::Inputs inputs;
  bench.measure(0);
  inputs.step(bench, 0);
  EXPECT_NEAR(inputs.estimate().heading, 0.01F, 2e-3);
}

TEST(Inputs, WithTwoLeftThatArgueTrustsNeither) {
  VERIFIES("FSW-011");
  Lab lab;
  lab.bench.speaks[0] = false;
  lab.run(2.0);
  EXPECT_FALSE(lab.bench.has(fsw::kAirDataLost));
  lab.bench.say[1][0] = 80.0F;
  lab.run(2.0);
  EXPECT_TRUE(lab.bench.has(fsw::kAirDataLost));
  EXPECT_EQ(lab.bench.telemetry.words[0] & 0xFFU, static_cast<std::uint32_t>(fsw::Mode::Hold));
}

TEST(Guidance, ComesBackToTheLine) {
  VERIFIES("FSW-007");
  fsw::Route route;
  route.points[0] = {401000000, -830000000, 1000.0F, 50.0F};  // 11 km north
  route.count = 1;
  fsw::Guidance guidance(route);
  fsw::Estimate e;
  e.started = e.air = e.attitude = true;
  e.eas = 50.0F;
  // Flies east for 12 s, 600 m, and has the line on its left then.
  e.heading = fsw::kPi / 2;
  const float tas = 50.0F * fsw::tas_ratio(0.0F);
  for (std::uint32_t i = 0; i <= 120; ++i) {
    const double east = static_cast<double>(tas) * 0.1 * i / (0.0111320 * std::cos(40.0 * std::numbers::pi / 180.0));
    guidance.step(e, {true, i + 1, i * 100000, 400000000, static_cast<std::int32_t>(-830000000 + std::lround(east)), 0.0F, tas});
  }
  EXPECT_NEAR(guidance.steering().off_track, 600.0F, 15.0F);
  EXPECT_NEAR(guidance.steering().course, -fsw::kPi / 4, 0.03F);
  EXPECT_NEAR(guidance.steering().drift, 0.0F, 0.01F);
}

TEST(Guidance, NoticesADriftWheneverItBegins) {
  VERIFIES("FSW-006");
  for (std::uint32_t begin = 100; begin < 320; begin += 10) {  // over a whole round of the check, which takes 200 steps
    fsw::Route route;
    route.points[0] = {401000000, -830000000, 1000.0F, 50.0F};
    route.count = 1;
    fsw::Guidance guidance(route);
    fsw::FaultLog log;
    fsw::Estimate e;
    e.started = e.air = e.attitude = true;
    std::uint32_t found = 0;
    for (std::uint32_t i = 0; i < 500 && found == 0; ++i) {  // standing still, while the position creeps away at 5 m/s
      const double metres = i > begin ? 0.5 * (i - begin) : 0.0;
      guidance.step(e, {true, i + 1, i * 100000, static_cast<std::int32_t>(400000000 + std::lround(metres / 0.0111)), -830000000, 0.0F, 0.0F});
      guidance.report(log, i * 100000);
      if (log.active() != 0) found = i;
    }
    EXPECT_GT(found, begin + 45) << begin;
    EXPECT_LT(found, begin + 70) << begin;
  }
}

struct Trace {
  const asp::SimOs* os = nullptr;
  std::vector<std::pair<std::uint64_t, std::uint64_t>> jobs;  // begin and end
};
void note_begin(void* p) {
  auto& t = *static_cast<Trace*>(p);
  t.jobs.emplace_back(t.os->now_us(), 0);
}
void note_end(void* p) {
  auto& t = *static_cast<Trace*>(p);
  t.jobs.back().second = t.os->now_us();
}

TEST(SimOs, RunsTheMostImportantJobFirst) {
  VERIFIES("FSW-001");
  asp::SimOs os;
  Trace low{&os, {}}, high{&os, {}};
  EXPECT_TRUE(os.add({"low", 1, 10000, 0, 10000, 5000, note_begin, note_end, &low}));
  EXPECT_TRUE(os.add({"high", 2, 4000, 1000, 4000, 1000, note_begin, note_end, &high}));
  os.run_to(20000);
  // low starts at 0, and is interrupted at 1 ms and at 5 ms for 1 ms each.
  ASSERT_EQ(low.jobs.size(), 2U);
  EXPECT_EQ(low.jobs[0], (std::pair<std::uint64_t, std::uint64_t>{0, 7000}));
  ASSERT_EQ(high.jobs.size(), 5U);
  for (std::size_t i = 0; i < 5; ++i) EXPECT_EQ(high.jobs[i].first, 1000 + (4000 * i));
  EXPECT_EQ(os.stats(0).worst_us, 7000U);
  EXPECT_EQ(os.stats(0).missed + os.stats(1).missed, 0U);
}

TEST(SimOs, CountsMissedDeadlinesAndSkippedJobs) {
  VERIFIES("FSW-001,FSW-003");
  asp::SimOs os;
  Trace a{&os, {}};
  EXPECT_TRUE(os.add({"a", 1, 10000, 0, 5000, 4000, note_begin, note_end, &a}));
  os.run_to(10000);
  EXPECT_EQ(os.stats(0).missed, 0U);
  os.slow_down(0, 2.0);  // 8 ms: late
  os.run_to(20000);
  EXPECT_EQ(os.stats(0).missed, 1U);
  os.slow_down(0, 0.0);  // never ends: late for every period
  os.run_to(50000);
  EXPECT_EQ(os.stats(0).finished, 2U);
  EXPECT_EQ(os.stats(0).missed, 4U);
  EXPECT_FALSE(os.add({"bad", 1, 0, 0, 0, 1, note_begin, note_end, &a}));
}

TEST(FlightComputer, KeepsItsSchedule) {
  VERIFIES("FSW-001");
  Lab lab;
  lab.run(10.0);
  // By hand: every task before CONTROL once, 100 + 1500 + 500 us, then its own 3000. GUIDANCE waits for that and needs 4000.
  const std::array<std::uint32_t, fsw::kJobs> worst{100, 1600, 500, 5100, 9100}, count{1000, 500, 200, 500, 100};
  for (std::size_t i = 0; i < fsw::kJobs; ++i) {
    EXPECT_EQ(lab.os.stats(i).worst_us, worst[i]) << fsw::kJobNames[i];
    EXPECT_NEAR(lab.os.stats(i).finished, count[i], 1) << fsw::kJobNames[i];
    EXPECT_EQ(lab.os.stats(i).missed, 0U) << fsw::kJobNames[i];
  }
  RecordProperty("processor_load_percent", std::to_string(100.0 * static_cast<double>(lab.os.busy_us()) / 10e6));
}

struct Arrived {
  int count = 0, damaged = 0, overtaken = 0;
  double least = 1e9, most = 0, total = 0;
};
Arrived send_many(const asp::LinkSpec& spec, int n) {
  asp::Link link(spec, 42);
  Arrived a;
  fsw::Buffer b{};
  fsw::Packet p;
  std::uint32_t last = 0;
  for (int i = 0; i < n + 2000; ++i) {
    const std::uint64_t now = static_cast<std::uint64_t>(i) * 1000;  // every millisecond, one packet every 20
    while (const std::size_t size = link.receive(b, now)) {
      ++a.count;
      if (!fsw::decode(std::span<const std::uint8_t>(b).first(size), p)) {
        ++a.damaged;
        continue;
      }
      const double took = static_cast<double>(now - p.time_us) / 1000.0;
      a.least = std::min(a.least, took);
      a.most = std::max(a.most, took);
      a.total += took;
      if (p.seq < last) ++a.overtaken;
      last = std::max(last, p.seq);
    }
    if (i < n && i % 20 == 0) {
      fsw::Packet out = packet(Port::Air1, static_cast<std::uint32_t>((i / 20) + 1), {1.0F});
      out.time_us = static_cast<std::uint32_t>(now);
      link.send(std::span<const std::uint8_t>(b).first(fsw::encode(out, b)), now);
    }
  }
  EXPECT_EQ(link.overflowed(), 0U);
  return a;
}

TEST(Link, DelaysLosesAndDamagesAsAsked) {
  VERIFIES("FSW-005");
  const Arrived perfect = send_many({}, 200000);
  EXPECT_EQ(perfect.count, 10000);
  EXPECT_LE(perfect.most, 1.0);
  const Arrived a = send_many({100.0, 50.0, 0.2, 0.05}, 200000);
  EXPECT_NEAR(a.count, 8000, 200);  // five standard deviations
  EXPECT_NEAR(a.damaged, 400, 100);
  EXPECT_GE(a.least, 100.0);
  EXPECT_LE(a.most, 151.0);
  EXPECT_NEAR(a.total / (a.count - a.damaged), 125.5, 1.0);
  EXPECT_GT(a.overtaken, 0);
}

}  // namespace
