#include "fsw/inputs.hpp"

#include <cmath>

#include "fsw/math.hpp"

namespace fsw {

namespace {
struct Signal {
  float low, high;  // outside this it is not a measurement
  float agree;      // units further from the vote than this are in doubt
  bool angle;
};
constexpr std::array<Signal, 6> kAir{{{0.0F, 150.0F, 5.0F, false}, {-500.0F, 11000.0F, 30.0F, false}, {-60.0F, 60.0F, 4.0F, false}, {}, {}, {}}};
constexpr float kRate = 4.0F;
constexpr std::array<Signal, 6> kInertial{{{-3.15F, 3.15F, radians(4.0F), true},
                                           {-1.58F, 1.58F, radians(4.0F), true},
                                           {-0.01F, 6.30F, radians(10.0F), true},
                                           {-kRate, kRate, 0.15F, false},
                                           {-kRate, kRate, 0.15F, false},
                                           {-kRate, kRate, 0.15F, false}}};
constexpr float kGpsSpeed = 200.0F;
constexpr std::int32_t kMaxLat = 900000000, kMaxLon = 1800000000;  // 1e-7 degrees

constexpr std::size_t kAirUnits = 0, kInertialUnits = 3, kGpsUnit = 6;
// Data older than the first is not used, and after the second it is a fault. At 20 % loss, a gap of the second kind comes once in years.
constexpr std::uint64_t stale_us(std::size_t unit) { return unit == kGpsUnit ? 600000 : 150000; }
constexpr std::uint64_t silent_us(std::size_t unit) { return unit == kGpsUnit ? 1500000 : 500000; }
constexpr std::uint64_t kSteadyUs = 1000000;    // good for this long: the fault has gone
constexpr std::uint32_t kFrozenRepeats = 25;    // real sensors have noise and do not repeat a number this often
constexpr std::uint32_t kFrozenGps = 10;        // one second, as it comes ten times a second
constexpr std::uint32_t kRangeRepeats = 5;
constexpr std::uint32_t kDoubt = 100;           // doubt grows by 2 and shrinks by 1 each step: 1 s if always wrong
constexpr std::uint32_t kDamagePoints = 10, kDamageLimit = 40;

float difference(const Signal& s, float a, float b) { return s.angle ? wrap(a - b) : a - b; }

float median(float a, float b, float c) { return std::fmax(std::fmin(a, b), std::fmin(std::fmax(a, b), c)); }

// Counts up quickly while something is wrong and down slowly while it is not. True at the limit.
bool persists(std::uint32_t& count, bool wrong) {
  if (wrong) {
    count = count + 2 < kDoubt ? count + 2 : kDoubt;
  } else if (count > 0) {
    --count;
  }
  return count >= kDoubt;
}

std::size_t signals_of(std::size_t unit) { return unit < kInertialUnits ? 3 : unit < kGpsUnit ? 6 : 4; }

bool possible(std::size_t unit, const Packet& p) {
  if (unit == kGpsUnit) {
    return p.whole(0) >= -kMaxLat && p.whole(0) <= kMaxLat && p.whole(1) >= -kMaxLon && p.whole(1) <= kMaxLon &&
           std::fabs(p.real(2)) <= kGpsSpeed && std::fabs(p.real(3)) <= kGpsSpeed;  // false for NaN
  }
  const auto& table = unit < kInertialUnits ? kAir : kInertial;
  for (std::size_t i = 0; i < signals_of(unit); ++i) {
    if (!(p.real(i) >= table[i].low && p.real(i) <= table[i].high)) return false;
  }
  return true;
}
}  // namespace

void Inputs::take(std::size_t unit, const Packet& p, std::uint64_t now_us) {
  Unit& u = units_[unit];
  // Late or repeated. After a silence the unit may have started counting again, so anything is accepted.
  if (u.heard && now_us - u.arrived < silent_us(unit) && static_cast<std::int32_t>(p.seq - u.seq) <= 0) return;
  if (!possible(unit, p)) {
    if (u.out_of_range < kRangeRepeats) ++u.out_of_range;
    if (u.out_of_range >= kRangeRepeats) u.fault[static_cast<std::size_t>(UnitFault::Range)] = true;
    u.steady_since = now_us;
    u.seq = p.seq;
    return;
  }
  u.out_of_range = 0;
  for (std::size_t i = 0; i < signals_of(unit); ++i) {
    u.repeats[i] = u.heard && p.words[i] == u.raw[i] ? u.repeats[i] + 1 : 0;
    if (u.repeats[i] >= (unit == kGpsUnit ? kFrozenGps : kFrozenRepeats)) u.fault[static_cast<std::size_t>(UnitFault::Frozen)] = true;
    u.raw[i] = p.words[i];
    u.value[i] = p.real(i);
  }
  if (!u.heard || now_us - u.arrived > silent_us(unit)) u.steady_since = now_us;
  u.heard = true;
  u.seq = p.seq;
  u.time_us = p.time_us;
  u.arrived = now_us;
}

void Inputs::receive(Io& io, std::size_t unit, std::uint64_t now_us) {
  Unit& u = units_[unit];
  Buffer b{};
  for (std::size_t k = 0; k < 16; ++k) {  // a limit, so that a flood cannot stop the task from finishing
    const std::size_t n = io.read(static_cast<Port>(unit), b);
    if (n == 0 || n > b.size()) break;
    Packet p;
    if (decode(std::span<const std::uint8_t>(b).first(n), p) && static_cast<std::size_t>(p.port) == unit && p.count == signals_of(unit)) {
      if (u.damage > 0) --u.damage;
      take(unit, p, now_us);
    } else {
      u.damage = u.damage + kDamagePoints < 2 * kDamageLimit ? u.damage + kDamagePoints : 2 * kDamageLimit;
    }
  }
  const auto fault = [&u](UnitFault f) -> bool& { return u.fault[static_cast<std::size_t>(f)]; };
  if (u.damage >= kDamageLimit) fault(UnitFault::Damaged) = true;
  if (u.damage == 0) fault(UnitFault::Damaged) = false;
  const std::uint64_t last = u.heard ? u.arrived : began_;
  if (now_us - last > silent_us(unit) && !fault(UnitFault::Range)) fault(UnitFault::Silent) = true;
  if (u.heard && now_us - u.arrived < stale_us(unit) && now_us - u.steady_since > kSteadyUs) {
    fault(UnitFault::Silent) = false;
    fault(UnitFault::Range) = false;
  }
  // Frozen and Disagrees stay for the rest of the flight: a unit that lied once is not believed again.
  u.usable = u.heard && now_us - u.arrived < stale_us(unit) && !fault(UnitFault::Silent) && !fault(UnitFault::Range) && !fault(UnitFault::Frozen) &&
             !fault(UnitFault::Disagrees);
}

bool Inputs::vote(std::size_t first, std::size_t signals, std::array<float, kSignals>& result, std::uint32_t& argument) {
  const auto& table = first < kInertialUnits ? kAir : kInertial;
  std::array<std::size_t, 3> use{};
  std::size_t n = 0;
  for (std::size_t i = first; i < first + 3; ++i) {
    if (units_[i].usable) use[n++] = i;
  }
  if (n == 0) return false;
  bool argue = false;
  std::array<bool, 3> wrong{};
  for (std::size_t s = 0; s < signals; ++s) {
    // Angles are voted on as differences from the first unit, so that 359 and 1 degree are close.
    const float base = units_[use[0]].value[s];
    std::array<float, 3> d{};
    for (std::size_t i = 1; i < n; ++i) d[i] = difference(table[s], units_[use[i]].value[s], base);
    float middle = 0.0F;
    if (n == 3) {
      middle = median(d[0], d[1], d[2]);
      for (std::size_t i = 0; i < n; ++i) wrong[i] = wrong[i] || std::fabs(d[i] - middle) > table[s].agree;
    } else if (n == 2) {
      if (std::fabs(d[1]) <= table[s].agree) {
        middle = 0.5F * d[1];
      } else {  // no way to know which is right: take the one nearer to the last result, for as long as this is tolerated
        argue = true;
        const float before = difference(table[s], result[s], base);
        middle = std::fabs(before - d[1]) < std::fabs(before) ? d[1] : 0.0F;
      }
    }
    result[s] = table[s].angle ? wrap(base + middle) : base + middle;
  }
  if (n == 3) {
    for (std::size_t i = 0; i < n; ++i) {
      Unit& u = units_[use[i]];
      if (persists(u.doubt, wrong[i])) u.fault[static_cast<std::size_t>(UnitFault::Disagrees)] = true;
    }
  }
  return !persists(argument, argue);
}

void Inputs::step(Io& io, std::uint64_t now_us) {
  if (!begun_) {
    begun_ = true;
    began_ = now_us;
  }
  for (std::size_t i = 0; i < kUnits; ++i) receive(io, i, now_us);

  Estimate& e = estimate_;
  e.air = vote(kAirUnits, 3, air_, air_argument_);
  if (e.air) {
    e.eas = air_[0];
    e.alt = air_[1];
    e.vs = air_[2];
  }
  e.attitude = vote(kInertialUnits, 6, attitude_, attitude_argument_);
  if (e.attitude) {
    e.roll = attitude_[0];
    e.pitch = attitude_[1];
    e.heading = attitude_[2];
    e.p = attitude_[3];
    e.q = attitude_[4];
    e.r = attitude_[5];
    bool first = true;
    for (std::size_t i = kInertialUnits; i < kGpsUnit; ++i) {
      const Unit& u = units_[i];
      if (u.usable && (first || static_cast<std::int32_t>(u.time_us - e.time_us) > 0)) {
        e.time_us = u.time_us;
        first = false;
      }
    }
  }
  e.started = e.started || (e.air && e.attitude);

  const Unit& g = units_[kGpsUnit];
  gps_ = {g.usable, g.seq, g.time_us, static_cast<std::int32_t>(g.raw[0]), static_cast<std::int32_t>(g.raw[1]), g.value[2], g.value[3]};
}

void Inputs::report(FaultLog& log, std::uint64_t now_us) const {
  for (std::size_t i = 0; i < kUnits; ++i) {
    for (std::size_t k = 0; k < kUnitFaults; ++k) {
      if (i == kGpsUnit && k == static_cast<std::size_t>(UnitFault::Disagrees)) continue;  // Guidance decides that one
      log.set(code(static_cast<Port>(i), static_cast<UnitFault>(k)), units_[i].fault[k], now_us);
    }
  }
  if (estimate_.started || now_us - began_ > kSteadyUs) {
    log.set(kAirDataLost, !estimate_.air, now_us);
    log.set(kAttitudeLost, !estimate_.attitude, now_us);
  }
}

}  // namespace fsw
