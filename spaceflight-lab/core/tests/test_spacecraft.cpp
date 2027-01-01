#include <algorithm>
#include <map>

#include "common.hpp"
#include "spacelab/packet.hpp"
#include "spacelab/sky.hpp"
#include "spacelab/spacecraft.hpp"

using namespace spacelab;
using namespace spacelab::test;

namespace {

const Time kStart = parse_time("2026-12-29T00:00:00");

struct Received {
  std::map<int, int> packets;
  std::vector<std::pair<int, float>> events;  // code and value
  std::vector<int> when;
};

// Runs the satellite and reads its undamaged packets.
Received fly(Spacecraft& sc, int seconds) {
  Received r;
  for (int i = 0; i < seconds; ++i) {
    const auto b = sc.step();
    for (std::size_t at = 0; at < b.size();) {
      const std::size_t size = 4 + 6 + ((std::size_t{b[at + 8]} << 8 | b[at + 9]) + 1);
      const int apid = (b[at + 4] & 7) << 8 | b[at + 5];
      ++r.packets[apid];
      if (apid == tlm::Event::kApid) {
        const std::uint32_t v = std::uint32_t{b[at + 19]} << 24 | std::uint32_t{b[at + 20]} << 16 | std::uint32_t{b[at + 21]} << 8 | b[at + 22];
        r.events.emplace_back(b[at + 18], std::bit_cast<float>(v));
        r.when.push_back(i);
      }
      at += size;
    }
  }
  return r;
}
int first(const Received& r, tlm::EventCode code) {
  for (std::size_t i = 0; i < r.events.size(); ++i) {
    if (r.events[i].first == static_cast<int>(code)) return r.when[i];
  }
  return -1;
}

}  // namespace

TEST(Packet, KnownBytes) {
  verifies("TLM-001,TLM-002");
  const std::string s = "123456789";
  EXPECT_EQ(crc16(std::span(reinterpret_cast<const std::uint8_t*>(s.data()), s.size())), 0x29B1);  // the standard check value
  tlm::Event e;
  e.code = 20;
  e.value = 2.0F;
  const auto b = PacketWriter::frame(e, parse_time("1970-01-02T00:00:01.002003"), 0x4001);
  const std::vector<std::uint8_t> want = {0x1A, 0xCF, 0xFC, 0x1D, 0x08, 0x68, 0xC0, 0x01, 0x00, 0x0E,  // marker, header; the sequence wraps
                                          0x11, 0x20, 0x00, 0x00, 0x03, 0xEA, 0x00, 0x03, 20, 0x40, 0x00, 0x00, 0x00};
  ASSERT_EQ(b.size(), want.size() + 2);
  EXPECT_TRUE(std::equal(want.begin(), want.end(), b.begin()));
  EXPECT_EQ(crc16(std::span(b).subspan(4)), 0);  // running the checksum over itself gives zero
  EXPECT_THROW((void)PacketWriter::frame(e, Time{-1}, 0), std::out_of_range);
}

TEST(PowerThermal, NoEnergyAppearsOrDisappears) {
  verifies("SUB-001,SUB-002");
  PowerThermal pt;
  const double heat0 = pt.stored_heat(), charge0 = pt.stored_charge();
  for (int i = 0; i < 5 * 5700; ++i) {
    if (i == 6000) pt.set(tlm::Fault::kArrayHalf, true);
    if (i == 12000) pt.set(tlm::Fault::kHeaterStuck, true);
    pt.step(1.0, {i % 5700 < 3600 ? 1.0 : 0.0, 0.85, 0.3});
  }
  // The satellite as a whole: what came in as light, less what was radiated, is now heat or charge.
  const double stored = pt.stored_heat() - heat0 + pt.stored_charge() - charge0;
  EXPECT_NEAR(stored / (pt.heat_in - pt.heat_out), 1.0, 0.01);
  EXPECT_NEAR(pt.heat_in - pt.heat_out - stored, 0.0, 2e-4 * pt.heat_in);
  measured("energy not accounted for, part of the input", std::abs(pt.heat_in - pt.heat_out - stored) / pt.heat_in);
}

TEST(PowerThermal, ArrayTemperatureMatchesTheFormula) {
  verifies("SUB-002");
  PowerThermal pt;
  pt.soc = 1.0;
  for (int i = 0; i < 40000; ++i) pt.step(1.0, {1.0, 0.0, 0.0});
  // In steady sunlight: light taken in, less electricity, equals radiation from both sides.
  const double t = std::pow((1361.0 * 2.0 * 0.9 - pt.load_w) / (2.0 * 2.0 * 0.85 * 5.670374419e-8), 0.25);
  EXPECT_NEAR(pt.t_array, t, 0.1);
}

TEST(PowerThermal, BatteryLimits) {
  verifies("SUB-001");
  PowerThermal pt;
  double most_i = 0, most_v = 0;
  pt.soc = 0.3;
  for (int i = 0; i < 20000; ++i) {
    pt.step(1.0, {1.0, 0.85, 0.5});
    most_i = std::max(most_i, pt.battery_i);
    most_v = std::max(most_v, pt.bus_v);
  }
  EXPECT_LE(most_i, 14.0 + 1e-9);
  EXPECT_LE(most_v, 33.2 + 1e-9);
  EXPECT_GT(pt.soc, 0.99);
  for (int i = 0; i < 40000; ++i) pt.step(1.0, {0.0, 0.85, 0.0});  // darkness until it is flat
  EXPECT_EQ(pt.soc, 0.0);
  EXPECT_EQ(pt.load_w, 0.0);
  EXPECT_GE(pt.bus_v, 24.0 - 1e-9);
  EXPECT_TRUE(std::isfinite(pt.t_battery));
}

TEST(Spacecraft, HealthyFor48HoursWithoutAFalseAlarm) {
  verifies("SUB-003,HLT-002");
  Spacecraft sc(kStart, 1, rotation());
  double low = 1, cold = 1e9, hot = 0;
  Received all;
  for (int h = 0; h < 48; ++h) {
    const Received r = fly(sc, 3600);
    for (const auto& [id, n] : r.packets) all.packets[id] += n;
    all.events.insert(all.events.end(), r.events.begin(), r.events.end());
    low = std::min(low, sc.truth().soc);
    cold = std::min(cold, sc.truth().t_battery);
    hot = std::max(hot, sc.truth().t_battery);
  }
  EXPECT_EQ(sc.health().findings(), 0);
  int shadows = 0;
  for (const auto& [code, value] : all.events) {
    EXPECT_LE(code, 2) << "unexpected event " << code << " " << value;
    shadows += code == 2;
  }
  EXPECT_NEAR(shadows, 30, 1);  // 48 h of 95.6-minute orbits
  EXPECT_EQ(all.packets[100], 48 * 3600);
  EXPECT_EQ(all.packets[102], 48 * 720);
  EXPECT_GT(low, 0.70);
  EXPECT_GT(cold, 273.15 + 5);
  EXPECT_LT(hot, 273.15 + 35);
  measured("lowest charge seen each hour", low);
  measured("battery temperature, lowest, C", cold - 273.15);
  measured("battery temperature, highest, C", hot - 273.15);
}

TEST(Spacecraft, SameSeedSameBytes) {
  verifies("SIM-001");
  Spacecraft a(kStart, 7, rotation()), b(kStart, 7, rotation()), c(kStart, 8, rotation());
  bool differs = false;
  for (int i = 0; i < 1200; ++i) {
    const auto x = a.step(), y = b.step(), z = c.step();
    ASSERT_EQ(x, y);
    differs |= x != z;
  }
  EXPECT_TRUE(differs);
}

struct Case {
  tlm::Fault fault;
  tlm::EventCode expected;
  int within;  // seconds, from the moment that the fault can be seen
};
class Diagnosis : public ::testing::TestWithParam<Case> {};

TEST_P(Diagnosis, NamesTheRightFaultAndNoOther) {
  verifies("HLT-001");
  const Case& c = GetParam();
  Spacecraft sc(kStart, 3, rotation());
  (void)fly(sc, 7200);
  sc.set(c.fault, true);
  const Received r = fly(sc, 6 * 3600);
  const int found = first(r, c.expected);
  ASSERT_GE(found, 0);
  EXPECT_LE(found, c.within);
  for (const auto& [code, value] : r.events) {
    if (code >= 20) {
      EXPECT_EQ(code, static_cast<int>(c.expected));
    }
  }
  sc.set(c.fault, false);
  const Received after = fly(sc, 6 * 3600);
  EXPECT_GE(first(after, tlm::EventCode::kFoundClear), 0);
  EXPECT_EQ(sc.health().findings(), 0);
  measured("seconds to the report", found);
}
// The array can be judged only in sunlight (the shadow lasts up to 36 minutes) and the heater only when it is wanted.
INSTANTIATE_TEST_SUITE_P(Faults, Diagnosis,
                         ::testing::Values(Case{tlm::Fault::kArrayString, tlm::EventCode::kStringLost, 2200},
                                           Case{tlm::Fault::kArrayHalf, tlm::EventCode::kStringLost, 2200},
                                           Case{tlm::Fault::kHeaterStuck, tlm::EventCode::kHeaterStuck, 3600},
                                           Case{tlm::Fault::kHeaterDead, tlm::EventCode::kHeaterDead, 6 * 3600},
                                           Case{tlm::Fault::kSensorFrozen, tlm::EventCode::kSensorFrozen, 61}));

TEST(Spacecraft, SavesItsBatteryWhenHalfTheArrayIsLost) {
  verifies("HLT-003");
  Spacecraft sc(kStart, 3, rotation());
  sc.set(tlm::Fault::kArrayHalf, true);
  const Received r = fly(sc, 24 * 3600);
  EXPECT_GT(first(r, tlm::EventCode::kPayloadOff), 0);
  EXPECT_GT(sc.truth().soc, 0.3);
}

TEST(Spacecraft, NoiseOnTheLinkDamagesPacketsButNotTheSatellite) {
  verifies("TLM-003");
  Spacecraft a(kStart, 7, rotation()), b(kStart, 7, rotation());
  b.set(tlm::Fault::kLinkNoise, true);
  std::size_t na = 0, nb = 0;
  for (int i = 0; i < 2000; ++i) {
    na += a.step().size();
    nb += b.step().size();
  }
  EXPECT_NEAR(static_cast<double>(nb) / static_cast<double>(na), 0.9, 0.02);
  EXPECT_EQ(a.orbit().r, b.orbit().r);
}
