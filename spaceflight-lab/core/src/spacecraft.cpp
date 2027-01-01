#include "spacelab/spacecraft.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>

#include "spacelab/packet.hpp"
#include "spacelab/sky.hpp"

namespace spacelab {
namespace {

constexpr double kDeg = std::numbers::pi / 180.0;
constexpr double kKelvin = 273.15;

// Round numbers for a satellite of about 150 kg that was never built. The physics is standard; the values are chosen, not measured.
constexpr double kSun = 1361.0, kEarthHeat = 237.0, kAlbedo = 0.30;                 // W/m2, W/m2, part reflected
constexpr double kSigma = 5.670374419e-8;
constexpr double kArrayArea = 2.0, kArrayYield = 0.252, kArrayBlack = 0.90, kArrayEmit = 0.85;  // yield: 28 % cells on 90 % of the area
constexpr double kStringV = 34.0;
constexpr double kAvionicsW = 90.0, kRadioW = 40.0, kPayloadW = 150.0, kHeaterW = 40.0;
constexpr double kCells = 8.0, kCapacity = 40.0 * 3600.0, kResistance = 0.05;       // in series, coulombs, ohms
constexpr double kChargeA = 14.0, kFullV = 8.0 * 4.15;
constexpr double kBodyArea = 1.6, kBodySunArea = 0.5, kBodyDark = 0.20, kBodyEmit = 0.85, kBodyEarthPart = 0.30;
constexpr double kHeatBattery = 12e3, kHeatAvionics = 15e3, kHeatStructure = 40e3, kHeatArray = 6e3;  // J/K
constexpr double kBatteryLink = 1.0, kAvionicsLink = 8.0;                            // W/K, to the structure

constexpr unsigned bit(auto e) { return 1U << static_cast<unsigned>(e); }

// Energy to fill the battery from empty to soc, J: the integral of voltage over charge.
double cell_energy(double soc);

struct Knot {
  double soc, volts;
};
constexpr Knot kCurve[] = {{0.0, 3.00}, {0.1, 3.45}, {0.3, 3.60}, {0.5, 3.70}, {0.75, 3.90}, {1.0, 4.15}};

double cell_energy(double soc) {
  double sum = 0.0;
  for (std::size_t i = 1; i < std::size(kCurve); ++i) {
    const Knot &a = kCurve[i - 1], &b = kCurve[i];
    const double x = std::clamp(soc, a.soc, b.soc);
    const double v = a.volts + (b.volts - a.volts) * (x - a.soc) / (b.soc - a.soc);
    sum += 0.5 * (a.volts + v) * (x - a.soc);
  }
  return sum * kCells * kCapacity;
}

}  // namespace

double open_circuit_voltage(double soc) {
  soc = std::clamp(soc, 0.0, 1.0);
  for (std::size_t i = 1; i < std::size(kCurve); ++i) {
    const Knot &a = kCurve[i - 1], &b = kCurve[i];
    if (soc <= b.soc) return kCells * (a.volts + (b.volts - a.volts) * (soc - a.soc) / (b.soc - a.soc));
  }
  return kFullV;
}

double PowerThermal::stored_heat() const {
  return kHeatBattery * t_battery + kHeatAvionics * t_avionics + kHeatStructure * t_structure + kHeatArray * t_array;
}
double PowerThermal::stored_charge() const { return cell_energy(soc); }

void PowerThermal::set(tlm::Fault f, bool on) { faults_ = on ? faults_ | bit(f) : faults_ & ~bit(f); }

void PowerThermal::step(double dt, const Surroundings& s) {
  // Power. The loads come first; what the array can give beyond them charges the battery; the rest stays in the array as heat.
  const bool heating = has(tlm::Fault::kHeaterStuck) || (heater && !has(tlm::Fault::kHeaterDead));
  const double boxes = kAvionicsW + kRadioW + (payload ? kPayloadW : 0.0), heat = heating ? kHeaterW : 0.0;
  const double full = kSun * s.sunlight * kArrayArea * kArrayYield / 4.0;  // one string
  double available = 0.0;
  for (std::size_t i = 0; i < 4; ++i) {
    const bool lost = (i == 1 && has(tlm::Fault::kArrayString)) || (i >= 2 && has(tlm::Fault::kArrayHalf));
    string_a[i] = lost ? 0.0 : full / kStringV;  // what the string can give; measured before the regulator
    available += lost ? 0.0 : full;
  }
  const double ocv = open_circuit_voltage(soc);
  double wanted = boxes + heat;
  if (soc <= 0.0 && available < wanted) wanted = available;  // an empty battery: the bus browns out
  const double spare = available - wanted;
  if (spare >= 0.0) {
    const double limit = std::clamp((kFullV - ocv) / kResistance, 0.0, kChargeA);
    // Charging with power P: P = (ocv + R i) i.
    const double by_power = (-ocv + std::sqrt(ocv * ocv + 4.0 * kResistance * spare)) / (2.0 * kResistance);
    battery_i = std::min(limit, by_power);
  } else {
    battery_i = -(ocv - std::sqrt(std::max(0.0, ocv * ocv + 4.0 * kResistance * spare))) / (2.0 * kResistance);
  }
  bus_v = ocv + kResistance * battery_i;
  load_w = wanted;
  array_w = wanted + bus_v * battery_i;
  heater_a = heat * (wanted / (boxes + heat)) / bus_v;
  const double loss = kResistance * battery_i * battery_i;
  const double used = wanted / (boxes + heat);  // less than 1 only in a brown-out

  // Heat.
  const double emit = has(tlm::Fault::kRadiatorCovered) ? 0.25 * kBodyEmit : kBodyEmit;
  const double sun = kSun * s.sunlight, reflected = kSun * kAlbedo * s.earth_view * s.day_side, earth = kEarthHeat * s.earth_view;
  const double in_array = kArrayArea * kArrayBlack * (sun + reflected) + kArrayArea * kArrayEmit * earth;
  const double in_body = kBodyDark * (kBodySunArea * sun + kBodyEarthPart * kBodyArea * reflected) + emit * kBodyEarthPart * kBodyArea * earth;
  const double out_array = 2.0 * kArrayArea * kArrayEmit * kSigma * std::pow(t_array, 4);
  const double out_body = kBodyArea * emit * kSigma * std::pow(t_structure, 4);
  const double from_battery = kBatteryLink * (t_battery - t_structure), from_avionics = kAvionicsLink * (t_avionics - t_structure);
  t_array += dt * (in_array - array_w - out_array) / kHeatArray;
  t_battery += dt * (loss + heat * used - from_battery) / kHeatBattery;
  t_avionics += dt * (boxes * used - from_avionics) / kHeatAvionics;
  t_structure += dt * (in_body + from_battery + from_avionics - out_body) / kHeatStructure;
  heat_in += dt * (in_array + in_body);
  heat_out += dt * (out_array + out_body);
  electric_in += dt * array_w;
  soc = std::clamp(soc + battery_i * dt / kCapacity, 0.0, 1.0);
}

void HealthMonitor::judge(std::vector<Report>& out, tlm::Finding which, bool wrong, int seconds, tlm::EventCode code, float value) {
  const auto i = static_cast<std::size_t>(which);
  bad_[i] = wrong ? bad_[i] + 1 : 0;
  good_[i] = wrong ? 0 : good_[i] + 1;
  const bool known = (findings_ >> i & 1U) != 0;
  if (!known && bad_[i] >= seconds) {
    findings_ = static_cast<std::uint16_t>(findings_ | 1U << i);
    out.push_back({code, value});
  } else if (known && good_[i] >= 30) {
    findings_ = static_cast<std::uint16_t>(findings_ & ~(1U << i));
    out.push_back({tlm::EventCode::kFoundClear, static_cast<float>(code)});
  }
}

std::vector<Report> HealthMonitor::check(const tlm::Power& p, float t_battery, float sunlight) {
  std::vector<Report> out;
  // In the shadow a dead string looks like a healthy one: no judgement either way.
  if (sunlight > 0.9F) {
    const std::array<float, 4> a = {p.string1_a, p.string2_a, p.string3_a, p.string4_a};
    const float best = *std::ranges::max_element(a);
    std::size_t weak = 0;
    for (std::size_t i = 3; i < 4; --i) {
      if (a[i] < 0.5F * best || best < 1.0F) weak = i + 1;
    }
    judge(out, tlm::Finding::kStringLost, weak != 0, 10, tlm::EventCode::kStringLost, static_cast<float>(weak));
  }
  const bool drawing = p.heater_a > 0.3F;
  judge(out, tlm::Finding::kHeaterStuck, drawing && p.heater_cmd == 0, 5, tlm::EventCode::kHeaterStuck, p.heater_a);
  // The judgement needs the heater to be switched on; while it is off, keep the last one.
  if (p.heater_cmd == 1) judge(out, tlm::Finding::kHeaterDead, !drawing, 5, tlm::EventCode::kHeaterDead, p.heater_a);
  // A living sensor has noise: the same value to the last bit a minute long means that nobody is measuring.
  same_ = t_battery == last_t_ ? same_ + 1 : 0;
  last_t_ = t_battery;
  judge(out, tlm::Finding::kSensorFrozen, same_ >= 60, 1, tlm::EventCode::kSensorFrozen, t_battery);
  return out;
}

Spacecraft::Spacecraft(Time start, std::uint64_t seed, EarthRotationTable rotation)
    : t_(start),
      s_(to_state({earth::kA + 550e3, 0.001, 53.0 * kDeg, 40.0 * kDeg, 0.0, 0.0})),
      orbit_({.degree = 8, .drag = 2.2 * 3.0 / 150.0}, std::move(rotation)),
      rng_(seed) {}

double Spacecraft::uniform() { return static_cast<double>(rng_() >> 11) * 0x1.0p-53; }  // the same on every system
double Spacecraft::noise(double sigma) {
  return sigma * std::sqrt(-2.0 * std::log(1.0 - uniform())) * std::cos(2.0 * std::numbers::pi * uniform());
}

void Spacecraft::set(tlm::Fault f, bool on) {
  pt_.set(f, on);
  if (f == tlm::Fault::kSensorFrozen) frozen_ = on ? std::optional(measured_t_) : std::nullopt;
}

template <class Packet>
void Spacecraft::send(const Packet& p, std::vector<std::uint8_t>& out) {
  std::uint16_t& n = sequence_[Packet::kApid - tlm::Orbit::kApid];
  std::vector<std::uint8_t> bytes = PacketWriter::frame(p, t_, n);
  n = static_cast<std::uint16_t>((n + 1) & 0x3FFF);
  if (pt_.has(tlm::Fault::kLinkNoise)) {
    const double luck = uniform();
    if (luck < 0.1) return;
    if (luck < 0.2) {
      const auto at = static_cast<std::size_t>(uniform() * static_cast<double>(bytes.size()));
      bytes[at] = static_cast<std::uint8_t>(bytes[at] ^ 1U << static_cast<unsigned>(uniform() * 8.0));
    }
  }
  out.insert(out.end(), bytes.begin(), bytes.end());
}

std::vector<std::uint8_t> Spacecraft::step() {
  s_ = orbit_.step(t_, s_, 1.0);
  t_ = t_ + 1.0;
  ++uptime_;
  const Vec3 sun = sun_position(t_);
  const Geodetic g = to_geodetic(j2000_to_ecef(t_, orbit_.rotation().at(t_)) * s_.r);
  const double light = sunlight(s_.r, sun);
  pt_.step(1.0, {light, std::pow(earth::kA / s_.r.norm(), 2), std::max(0.0, s_.r.normalized().dot(sun.normalized()))});

  std::vector<std::uint8_t> out;
  const auto f = [](double v) { return static_cast<float>(v); };
  tlm::Orbit o;
  o.pos_x = s_.r.x();
  o.pos_y = s_.r.y();
  o.pos_z = s_.r.z();
  o.vel_x = s_.v.x();
  o.vel_y = s_.v.y();
  o.vel_z = s_.v.z();
  o.lat = g.lat / kDeg;
  o.lon = g.lon / kDeg;
  o.alt = g.alt;
  o.sunlight = f(light);
  send(o, out);

  tlm::Power p;
  p.bus_v = f(pt_.bus_v + noise(0.01));
  p.battery_i = f(pt_.battery_i + noise(0.03));
  p.battery_soc = f(100.0 * pt_.soc);
  p.array_w = f(std::max(0.0, pt_.array_w + noise(1.0)));
  p.load_w = f(pt_.load_w + noise(1.0));
  p.string1_a = f(pt_.string_a[0] + noise(0.02));
  p.string2_a = f(pt_.string_a[1] + noise(0.02));
  p.string3_a = f(pt_.string_a[2] + noise(0.02));
  p.string4_a = f(pt_.string_a[3] + noise(0.02));
  p.heater_a = f(pt_.heater_a + noise(0.01));
  p.heater_cmd = pt_.heater ? 1 : 0;
  p.payload_on = pt_.payload ? 1 : 0;
  send(p, out);

  const double kelvin_noise = noise(0.05);  // drawn even when frozen, so that a fault does not change the other noise
  measured_t_ = frozen_ ? *frozen_ : f(pt_.t_battery - kKelvin + kelvin_noise);
  std::vector<Report> news = health_.check(p, measured_t_, o.sunlight);
  if (last_sun_ >= 0.0 && (light > 0.5) != (last_sun_ > 0.5)) {
    news.push_back({light > 0.5 ? tlm::EventCode::kSunrise : tlm::EventCode::kSunset, f(light)});
  }
  last_sun_ = light;

  // Automatic control, from measured values. It acts from the next second on.
  if (measured_t_ < 8.0F) pt_.heater = true;
  if (measured_t_ > 12.0F) pt_.heater = false;
  if (pt_.payload && p.battery_soc < 50.0F) {
    pt_.payload = false;
    news.push_back({tlm::EventCode::kPayloadOff, p.battery_soc});
  } else if (!pt_.payload && p.battery_soc > 85.0F) {
    pt_.payload = true;
    news.push_back({tlm::EventCode::kPayloadOn, p.battery_soc});
  }

  if (uptime_ % tlm::Thermal::kPeriod == 0) {
    tlm::Thermal h;
    h.t_battery = measured_t_;
    h.t_avionics = f(pt_.t_avionics - kKelvin + noise(0.05));
    h.t_structure = f(pt_.t_structure - kKelvin + noise(0.05));
    h.t_array = f(pt_.t_array - kKelvin + noise(0.05));
    send(h, out);
  }
  if (uptime_ % tlm::Status::kPeriod == 0) {
    tlm::Status st;
    st.mode = pt_.payload ? 0 : 1;
    st.uptime = uptime_;
    st.findings = health_.findings();
    send(st, out);
  }
  for (const Report& r : news) {
    tlm::Event e;
    e.code = static_cast<std::uint8_t>(r.code);
    e.value = r.value;
    send(e, out);
  }
  return out;
}

}  // namespace spacelab
