#include <atomic>
#include <limits>
#include <stdexcept>

#include "asp/thread_pool.hpp"
#include "common.hpp"

namespace {
using namespace asp;

// Counts, and misbehaves on request.
class Counter final : public Model {
 public:
  Counter(std::uint32_t rate, std::uint64_t bad_at = 0, bool throws = false) : rate_(rate), bad_at_(bad_at), throws_(throws) {}
  void step() override {
    ++n_;
    if (throws_ && n_ == bad_at_) throw std::runtime_error("it broke");
  }
  [[nodiscard]] VehicleState state() const override {
    VehicleState s;
    s.t = static_cast<double>(n_) / rate_;
    s.alt = bad_at_ != 0 && !throws_ && n_ >= bad_at_ ? std::numeric_limits<double>::quiet_NaN() : static_cast<double>(n_);
    return s;
  }
  [[nodiscard]] std::uint32_t rate_hz() const override { return rate_; }

 private:
  std::uint32_t rate_;
  std::uint64_t bad_at_, n_ = 0;
  bool throws_;
};

std::vector<Sample> record(const Scenario& s, unsigned threads, std::uint64_t* hash = nullptr) {
  std::vector<Sample> all;
  const TempFile file;
  LogWriter log(file.path() + std::to_string(threads), make_header(s, kData));
  Engine e(s, kData, threads);
  e.run_to(s.moments(), [&](const Sample& x) {
    all.push_back(x);
    log.add(x);
  });
  log.finish();
  if (hash != nullptr) *hash = log.hash();
  std::filesystem::remove(file.path() + std::to_string(threads));
  return all;
}
}  // namespace

TEST(Engine, EachVehicleKeepsItsOwnRate) {
  VERIFIES("SIM-001");
  for (const std::uint32_t rate : {1U, 7U, 120U, 2000U}) {
    std::vector<std::unique_ptr<Model>> m;
    m.push_back(std::make_unique<Counter>(rate));
    Engine e(std::move(m), 1, 1);
    Sample last;
    e.run_to(3, [&](const Sample& x) { last = x; });
    EXPECT_EQ(last.state.alt, 3.0 * rate);
    EXPECT_EQ(last.state.t, 3.0);
  }
  std::vector<std::unique_ptr<Model>> m;
  m.push_back(std::make_unique<Counter>(50));
  EXPECT_THROW(Engine(std::move(m), 20, 1), Error);
}

TEST(Engine, TimeDoesNotDrift) {
  VERIFIES("SIM-002");
  // 1/120 s has no exact binary form. Added up ten million times it would be off; a count divided by 120 is not.
  std::vector<std::unique_ptr<Model>> m;
  m.push_back(std::make_unique<Counter>(120));
  Engine e(std::move(m), 1, 1);
  double t = 0;
  e.run_to(90000, [&](const Sample& x) { t = x.state.t; });
  EXPECT_EQ(t, 90000.0);
}

TEST(Engine, SameScenarioSameBits) {
  VERIFIES("SIM-003");
  std::uint64_t a = 0, b = 1;
  record(mixed(), 1, &a);
  record(mixed(), 1, &b);
  EXPECT_EQ(a, b);
}

TEST(Engine, ThreadsDoNotChangeTheResult) {
  VERIFIES("SIM-004");
  std::uint64_t one = 0;
  const auto reference = record(mixed(), 1, &one);
  EXPECT_EQ(reference.size(), 4U * 201U);
  for (const unsigned threads : {2U, 3U, 8U, 64U}) {
    std::uint64_t many = 0;
    record(mixed(), threads, &many);
    EXPECT_EQ(one, many) << threads << " threads";
  }
}

TEST(Engine, SamplesComeInOrder) {
  VERIFIES("LOG-001");
  std::size_t i = 0;
  for (const Sample& x : record(mixed(5), 4)) {
    EXPECT_EQ(x.vehicle, i % 4);
    EXPECT_EQ(x.moment, i / 4);
    EXPECT_EQ(x.state.t, static_cast<double>(x.moment) / 20.0);
    ++i;
  }
}

TEST(Engine, StoppingOnTheWayChangesNothing) {
  VERIFIES("SIM-003");
  const Scenario s = mixed();
  const auto whole = record(s, 2);
  std::vector<Sample> parts;
  Engine e(s, kData, 2);
  for (const std::uint64_t stop : {0U, 1U, 5U, 70U, 200U}) e.run_to(stop, [&](const Sample& x) { parts.push_back(x); });
  ASSERT_EQ(parts.size(), whole.size());
  for (std::size_t i = 0; i < whole.size(); ++i) EXPECT_EQ(parts[i].state.rx, whole[i].state.rx);
}

TEST(Engine, ABrokenVehicleIsFrozenAndTheOthersGoOn) {
  VERIFIES("SIM-005");
  std::vector<std::unique_ptr<Model>> m;
  m.push_back(std::make_unique<Counter>(10, 25, false));
  m.push_back(std::make_unique<Counter>(10));
  m.push_back(std::make_unique<Counter>(10, 35, true));
  Engine e(std::move(m), 10, 3);
  std::vector<Sample> last(3);
  e.run_to(100, [&](const Sample& x) {
    last[x.vehicle] = x;
    EXPECT_TRUE(finite(x.state));
  });
  EXPECT_EQ(last[0].status, Status::Fault);
  EXPECT_EQ(last[0].state.alt, 24.0);  // the last good state
  EXPECT_EQ(last[1].status, Status::Ok);
  EXPECT_EQ(last[1].state.alt, 100.0);
  EXPECT_EQ(last[2].status, Status::Fault);
  EXPECT_EQ(e.reason(2), "it broke");
}

TEST(ThreadPool, RunsEveryJobOnce) {
  VERIFIES("SIM-006");
  ThreadPool pool(8);
  for (int round = 0; round < 2000; ++round) {
    std::vector<int> hits(37, 0);
    pool.for_each(hits.size(), [&](std::size_t i) { ++hits[i]; });
    for (const int h : hits) ASSERT_EQ(h, 1);
  }
  pool.for_each(0, [](std::size_t) { FAIL(); });
}

TEST(ThreadPool, PassesOnExceptions) {
  VERIFIES("SIM-006");
  ThreadPool pool(4);
  std::atomic<int> done{0};
  EXPECT_THROW(pool.for_each(100, [&](std::size_t i) {
    ++done;
    if (i % 10 == 3) throw std::runtime_error("job failed");
  }), std::runtime_error);
  EXPECT_EQ(done, 100);
  pool.for_each(10, [&](std::size_t) { ++done; });  // still usable
  EXPECT_EQ(done, 110);
}
