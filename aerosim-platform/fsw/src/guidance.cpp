#include "fsw/guidance.hpp"

#include <cmath>

#include "fsw/math.hpp"

namespace fsw {

namespace {
constexpr float kDt = static_cast<float>(Guidance::kPeriodUs) * 1e-6F;
constexpr float kWindTime = 20.0F;           // s, smoothing of the wind
constexpr float kPull = 0.2F;                // share of the gap to the GPS position closed each step
constexpr float kLie = 25.0F;                // m between the GPS position and the sum of the GPS velocity
constexpr std::uint32_t kAnchorSteps = 200;  // each of the sums starts again every 20 s
constexpr std::uint32_t kLieSteps = 10;
constexpr std::uint32_t kLongGone = 20;      // steps without GPS after which its next position is accepted as it is
constexpr float kConverge = 600.0F;          // m off track at which the aircraft heads 45 degrees towards the line
constexpr float kTurnBank = radians(20.0F);

float length(float n, float e) { return std::sqrt((n * n) + (e * e)); }
}  // namespace

Guidance::Flat Guidance::flat(std::int32_t lat, std::int32_t lon) const {
  // Whole numbers are subtracted first, so nothing is lost by using 32-bit floats after it. Longitude wraps at 180 degrees.
  std::int64_t dlon = std::int64_t{lon} - lon0_;
  if (dlon > 1800000000) dlon -= 3600000000;
  if (dlon < -1800000000) dlon += 3600000000;
  return {static_cast<float>(std::int64_t{lat} - lat0_) * north_, static_cast<float>(dlon) * east_};
}

// The GPS position must move as the GPS velocity says. Two sums of the velocity take turns to start again, so that one always covers at least
// half the time: with one, a drift that begins just before the start would be forgotten.
void Guidance::check(const GpsFix& gps, const Flat& fix) {
  // From the times of measurement, because packets can be lost on the way.
  const float passed = static_cast<float>(gps.time_us - measured_) * 1e-6F;
  measured_ = gps.time_us;
  if (!checking_ || without_ > kLongGone) {
    checking_ = true;
    doubt_ = 0;
    sums_ = {Sum{fix, 0}, Sum{fix, kAnchorSteps / 2}};
    return;
  }
  bool agrees = true;
  for (Sum& s : sums_) {
    s.to.n += gps.vn * passed;
    s.to.e += gps.ve * passed;
    agrees = agrees && length(fix.n - s.to.n, fix.e - s.to.e) <= kLie;
  }
  if (!agrees) {
    if (++doubt_ >= kLieSteps) lying_ = true;
    return;
  }
  doubt_ = 0;
  for (Sum& s : sums_) {
    if (++s.age >= kAnchorSteps) s = {fix, 0};
  }
}

void Guidance::navigate(const Estimate& e, const GpsFix& gps) {
  if (!located_) {
    if (!gps.good) return;
    located_ = true;
    lat0_ = gps.lat;
    lon0_ = gps.lon;
    // Radii of the WGS 84 ellipsoid at this latitude. The Earth is taken as flat from here on. At 40 degrees
    // north this bends a line by 13 m over 10 km north and 10 km east, and by 1.3 km over 100 km each way. Waypoints are still met.
    const float lat = radians(static_cast<float>(lat0_) * 1e-7F);
    const float s = std::sin(lat);
    const float w = std::sqrt(1.0F - (0.00669438F * s * s));
    const float unit = radians(1e-7F);
    north_ = 6378137.0F * (1.0F - 0.00669438F) / (w * w * w) * unit;
    east_ = 6378137.0F / w * std::cos(lat) * unit;
  }
  const float tas = e.eas * tas_ratio(e.alt);
  const Flat air{tas * std::cos(e.heading), tas * std::sin(e.heading)};
  const bool usable = gps.good && !lying_;
  Flat fix;
  if (usable) {
    fix = flat(gps.lat, gps.lon);
    if (gps.seq != seen_ || !checking_) check(gps, fix);
  }
  const bool trusted = usable && !lying_ && doubt_ == 0;
  if (trusted) {
    const float share = wind_known_ ? kDt / kWindTime : 1.0F;
    wind_.n += share * (gps.vn - air.n - wind_.n);
    wind_.e += share * (gps.ve - air.e - wind_.e);
    wind_known_ = true;
    ground_ = {gps.vn, gps.ve};
  } else {
    ground_ = {air.n + wind_.n, air.e + wind_.e};
  }
  at_.n += ground_.n * kDt;
  at_.e += ground_.e * kDt;
  if (trusted && gps.seq != seen_) {
    const float share = without_ > kLongGone ? 1.0F : kPull;
    at_.n += share * (fix.n - at_.n);
    at_.e += share * (fix.e - at_.e);
  }
  seen_ = gps.seq;
  without_ = trusted ? 0 : without_ + 1;
  dead_reckoning_ = without_ >= kLieSteps;
  // From the smoothed wind and not from this moment's speeds: they are measured at slightly different times, which matters in turns.
  steering_.drift = wrap(std::atan2(air.e + wind_.e, air.n + wind_.n) - e.heading);
}

void Guidance::follow(float speed) {
  const float radius = speed * speed / (kG * std::tan(kTurnBank));
  for (std::size_t tries = 0; tries < route_.count; ++tries) {
    const Waypoint& w = route_.points[next_];
    const Flat to = flat(w.lat, w.lon);
    const Flat leg{to.n - from_.n, to.e - from_.e};
    const float size = length(leg.n, leg.e);
    const Waypoint& after = route_.points[(next_ + 1) % route_.count];
    const Flat then = flat(after.lat, after.lon);
    float left = 0.0F, lead = 0.0F;
    if (size > 1.0F) {
      const float course = std::atan2(leg.e, leg.n);
      const Flat unit{leg.n / size, leg.e / size};
      left = ((to.n - at_.n) * unit.n) + ((to.e - at_.e) * unit.e);
      steering_.off_track = ((at_.e - from_.e) * unit.n) - ((at_.n - from_.n) * unit.e);
      steering_.course = wrap(course - std::atan(steering_.off_track / kConverge));
      // Start the turn early, so that it ends on the next leg.
      const float turn = std::fabs(wrap(std::atan2(then.e - to.e, then.n - to.n) - course));
      lead = route_.count > 1 ? radius * std::tan(0.5F * limit(turn, 0.0F, 2.0F)) : 0.0F;
      lead = limit(lead, 0.0F, 0.5F * size);
    }
    steering_.alt = w.alt;
    steering_.eas = w.eas;
    steering_.waypoint = static_cast<std::uint8_t>(next_);
    steering_.ready = true;
    if (left > lead) return;
    // With one waypoint the aircraft flies past it, and then turns back to it.
    from_ = route_.count > 1 ? to : at_;
    next_ = (next_ + 1) % route_.count;
  }
}

void Guidance::step(const Estimate& e, const GpsFix& gps) {
  const bool before = located_;
  if (e.started) navigate(e, gps);
  if (!located_) {
    dead_reckoning_ = ++without_ >= kLieSteps;
    return;
  }
  if (!e.started || route_.count == 0) return;
  if (!before) from_ = at_ = Flat{};
  follow(length(ground_.n, ground_.e));
}

void Guidance::report(FaultLog& log, std::uint64_t now_us) const {
  log.set(code(Port::Gps, UnitFault::Disagrees), lying_, now_us);
  log.set(kPositionLost, dead_reckoning_, now_us);
}

}  // namespace fsw
