#include "spacelab/time.hpp"

#include <array>
#include <cstdio>
#include <stdexcept>
#include <utility>

namespace spacelab {
namespace {

constexpr std::int64_t kDay = 86'400'000'000;
constexpr std::int64_t kJ2000 = 946'728'000'000'000;  // 2000-01-01T12:00:00, the date J2000 read as UTC

// Days since 1970-01-01 of a Gregorian date, and back (H. Hinnant's algorithms).
constexpr std::int64_t days_from_civil(std::int64_t y, int m, int d) {
  y -= m <= 2;
  const std::int64_t era = (y >= 0 ? y : y - 399) / 400;
  const std::int64_t yoe = y - era * 400;
  const std::int64_t doy = (153 * (m > 2 ? m - 3 : m + 9) + 2) / 5 + d - 1;
  return era * 146097 + yoe * 365 + yoe / 4 - yoe / 100 + doy - 719468;
}

constexpr std::pair<std::int64_t, std::pair<int, int>> civil_from_days(std::int64_t z) {
  z += 719468;
  const std::int64_t era = (z >= 0 ? z : z - 146096) / 146097;
  const std::int64_t doe = z - era * 146097;
  const std::int64_t yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
  const std::int64_t doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
  const std::int64_t mp = (5 * doy + 2) / 153;
  const int d = static_cast<int>(doy - (153 * mp + 2) / 5 + 1);
  const int m = static_cast<int>(mp < 10 ? mp + 3 : mp - 9);
  return {yoe + era * 400 + (m <= 2), {m, d}};
}

struct Leap {
  std::int64_t day;
  int tai_minus_utc;
};
constexpr std::array kLeaps = {Leap{days_from_civil(2017, 1, 1), 37}, Leap{days_from_civil(2015, 7, 1), 36},
                               Leap{days_from_civil(2012, 7, 1), 35}, Leap{days_from_civil(2009, 1, 1), 34},
                               Leap{days_from_civil(2006, 1, 1), 33}};

int number(std::string_view s, std::size_t at, std::size_t n) {
  int v = 0;
  for (std::size_t i = at; i < at + n; ++i) {
    if (i >= s.size() || s[i] < '0' || s[i] > '9') throw std::invalid_argument("not a time: " + std::string(s));
    v = v * 10 + (s[i] - '0');
  }
  return v;
}

}  // namespace

Time make_time(int year, int month, int day, int hour, int minute, double second) {
  const std::int64_t days = days_from_civil(year, month, day);
  if (month < 1 || month > 12 || day < 1 || civil_from_days(days) != std::pair{std::int64_t{year}, std::pair{month, day}} || hour < 0 ||
      hour > 23 || minute < 0 || minute > 59 || !(second >= 0.0 && second < 60.0)) {
    throw std::invalid_argument("impossible date or time");
  }
  return Time{days * kDay + (hour * 3600 + minute * 60) * std::int64_t{1'000'000}} + second;
}

Time parse_time(std::string_view s) {
  std::string_view body = s;
  if (!body.empty() && body.back() == 'Z') body.remove_suffix(1);
  if (body.size() < 19 || body[4] != '-' || body[7] != '-' || body[10] != 'T' || body[13] != ':' || body[16] != ':' ||
      (body.size() > 19 && (body[19] != '.' || body.size() == 20))) {
    throw std::invalid_argument("not a time: " + std::string(s));
  }
  double fraction = 0.0, unit = 0.1;
  for (std::size_t i = 20; i < body.size(); ++i, unit *= 0.1) fraction += number(body, i, 1) * unit;
  return make_time(number(body, 0, 4), number(body, 5, 2), number(body, 8, 2), number(body, 11, 2), number(body, 14, 2),
                   number(body, 17, 2)) + fraction;
}

std::string to_string(Time t) {
  std::int64_t days = t.us / kDay, rest = t.us % kDay;
  if (rest < 0) {
    rest += kDay;
    --days;
  }
  const auto [year, md] = civil_from_days(days);
  const std::int64_t s = rest / 1'000'000;
  std::array<char, 96> b{};
  std::snprintf(b.data(), b.size(), "%04lld-%02d-%02dT%02lld:%02lld:%02lld.%06lldZ", static_cast<long long>(year), md.first, md.second,
                static_cast<long long>(s / 3600), static_cast<long long>(s / 60 % 60), static_cast<long long>(s % 60),
                static_cast<long long>(rest % 1'000'000));
  return b.data();
}

int leap_seconds(Time t) {
  for (const Leap& l : kLeaps) {
    if (t.us >= l.day * kDay) return l.tai_minus_utc;
  }
  return 32;
}

double centuries_ut1(Time t, double dut1) { return (static_cast<double>(t.us - kJ2000) * 1e-6 + dut1) / (86400.0 * 36525.0); }

double centuries_tt(Time t) { return (static_cast<double>(t.us - kJ2000) * 1e-6 + leap_seconds(t) + 32.184) / (86400.0 * 36525.0); }

}  // namespace spacelab
