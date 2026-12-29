#include "asp/log.hpp"

#include <array>
#include <bit>
#include <nlohmann/json.hpp>
#include <set>

#include "asp/aircraft.hpp"

namespace asp {

namespace {

constexpr std::array<std::uint8_t, 8> kMagic{'A', 'S', 'P', 'L', 'O', 'G', '0', '1'};
constexpr std::uint32_t kState = 0x314D5246U;  // "FRM1"
constexpr std::uint32_t kEnd = 0x31444E45U;    // "END1"
constexpr std::size_t kStateSize = 4 + 4 + 8 + 4 + 8 * kFields.size() + 4;
constexpr std::size_t kEndSize = 4 + 8 + 8 + 4;
constexpr std::uint32_t kMaxHeader = 64U << 20U;

// Little-endian on any processor.
template <typename T>
void put(std::vector<std::uint8_t>& out, T value) {
  for (std::size_t i = 0; i < sizeof(T); ++i) out.push_back(static_cast<std::uint8_t>((value >> (8U * i)) & 0xFFU));
}
template <typename T>
T get(std::span<const std::uint8_t> in, std::size_t& at) {
  T value = 0;
  for (std::size_t i = 0; i < sizeof(T); ++i) value |= static_cast<T>(static_cast<T>(in[at + i]) << (8U * i));
  at += sizeof(T);
  return value;
}

constexpr std::array<std::uint32_t, 256> make_table() {
  std::array<std::uint32_t, 256> table{};
  for (std::uint32_t i = 0; i < 256; ++i) {
    std::uint32_t c = i;
    for (int k = 0; k < 8; ++k) c = (c & 1U) != 0U ? 0xEDB88320U ^ (c >> 1U) : c >> 1U;
    table[i] = c;
  }
  return table;
}
constexpr auto kTable = make_table();

std::span<const std::uint8_t> bytes_of(const std::string& s) { return {reinterpret_cast<const std::uint8_t*>(s.data()), s.size()}; }

const char* compiler() {
#if defined(__clang__)
  return "clang " __clang_version__;
#elif defined(__GNUC__)
  return "gcc " __VERSION__;
#elif defined(_MSC_VER)
  return "msvc";
#else
  return "unknown";
#endif
}

}  // namespace

std::uint32_t crc32(std::span<const std::uint8_t> bytes) {
  std::uint32_t c = 0xFFFFFFFFU;
  for (const std::uint8_t b : bytes) c = kTable[(c ^ b) & 0xFFU] ^ (c >> 8U);
  return c ^ 0xFFFFFFFFU;
}

std::string build_info() {
  return nlohmann::json{{"version", ASP_VERSION}, {"compiler", compiler()}, {"kind", ASP_BUILD_KIND}, {"system", ASP_SYSTEM},
                        {"processor", ASP_PROCESSOR}, {"jsbsim", ASP_JSBSIM_VERSION}}.dump();
}

std::string make_header(const Scenario& scenario, const std::string& data) {
  nlohmann::json fields = nlohmann::json::array();
  for (const Field& f : kFields) fields.push_back(f.name);
  std::set<std::string> models;
  for (const VehicleSpec& v : scenario.vehicles) {
    if (const auto* a = std::get_if<AircraftSpec>(&v.spec)) models.insert(a->model);
  }
  Fnv hash;
  for (const std::string& m : models) {
    std::vector<std::uint8_t> one;
    put(one, aircraft_hash(data, m));
    hash.add(one);
  }
  return nlohmann::json{{"format", 1}, {"fields", fields}, {"scenario", nlohmann::json::parse(scenario.json)},
                        {"build", nlohmann::json::parse(build_info())}, {"model_hash", std::to_string(hash.value())}}.dump();
}

LogWriter::LogWriter(const std::string& path, const std::string& header) : path_(path), out_(path, std::ios::binary | std::ios::trunc) {
  if (!out_) throw Error("cannot write " + path);
  buffer_.assign(kMagic.begin(), kMagic.end());
  put(buffer_, static_cast<std::uint32_t>(header.size()));
  const auto h = bytes_of(header);
  buffer_.insert(buffer_.end(), h.begin(), h.end());
  put(buffer_, crc32(h));
  out_.write(reinterpret_cast<const char*>(buffer_.data()), static_cast<std::streamsize>(buffer_.size()));
}

void LogWriter::add(const Sample& s) {
  buffer_.clear();
  put(buffer_, kState);
  put(buffer_, s.vehicle);
  put(buffer_, s.moment);
  put(buffer_, static_cast<std::uint32_t>(s.status));
  for (const Field& f : kFields) put(buffer_, std::bit_cast<std::uint64_t>(s.state.*f.value));
  put(buffer_, crc32(buffer_));
  hash_.add(buffer_);
  ++records_;
  out_.write(reinterpret_cast<const char*>(buffer_.data()), static_cast<std::streamsize>(buffer_.size()));
}

void LogWriter::finish() {
  buffer_.clear();
  put(buffer_, kEnd);
  put(buffer_, records_);
  put(buffer_, hash_.value());
  put(buffer_, crc32(buffer_));
  out_.write(reinterpret_cast<const char*>(buffer_.data()), static_cast<std::streamsize>(buffer_.size()));
  out_.close();
  if (!out_) throw Error("could not write all of " + path_ + ": is the disk full?");
}

bool LogReader::read(std::span<std::uint8_t> into) {
  in_.read(reinterpret_cast<char*>(into.data()), static_cast<std::streamsize>(into.size()));
  return static_cast<std::size_t>(in_.gcount()) == into.size();
}

LogReader::LogReader(const std::string& path) : path_(path), in_(path, std::ios::binary) {
  if (!in_) throw Error("cannot open " + path);
  std::array<std::uint8_t, 12> start{};
  if (!read(start) || !std::equal(kMagic.begin(), kMagic.end(), start.begin())) throw Error(path + ": not an AEROSIM recording");
  std::size_t at = kMagic.size();
  const auto size = get<std::uint32_t>(start, at);
  if (size > kMaxHeader) throw Error(path + ": the header is damaged");
  std::vector<std::uint8_t> h(size + 4U);
  if (!read(h)) throw Error(path + ": cut short in the header");
  at = size;
  if (get<std::uint32_t>(h, at) != crc32(std::span(h).first(size))) throw Error(path + ": the header is damaged");
  header_.assign(h.begin(), h.begin() + static_cast<std::ptrdiff_t>(size));
  nlohmann::json fields = nlohmann::json::array();
  for (const Field& f : kFields) fields.push_back(f.name);
  const auto j = nlohmann::json::parse(header_, nullptr, false);
  if (!j.is_object() || j.value("format", 0) != 1 || !j.contains("fields") || j["fields"] != fields) {
    throw Error(path + ": made by a version with another format");
  }
}

std::optional<Sample> LogReader::next() {
  if (finished_) return std::nullopt;
  const std::string where = path_ + ": after " + std::to_string(records_) + " records: ";
  std::array<std::uint8_t, kStateSize> b{};
  if (!read(std::span(b).first(4))) throw Error(where + "cut short");
  std::size_t at = 0;
  const auto kind = get<std::uint32_t>(b, at);
  if (kind != kState && kind != kEnd) throw Error(where + "damaged");
  const std::size_t size = kind == kState ? kStateSize : kEndSize;
  if (!read(std::span(b).subspan(4, size - 4))) throw Error(where + "cut short");
  std::size_t end = size - 4;
  if (get<std::uint32_t>(b, end) != crc32(std::span(b).first(size - 4))) throw Error(where + "damaged");
  if (kind == kEnd) {
    const auto count = get<std::uint64_t>(b, at);
    const auto hash = get<std::uint64_t>(b, at);
    if (count != records_ || hash != hash_.value()) throw Error(where + "records are missing");
    finished_ = true;
    return std::nullopt;
  }
  Sample s;
  s.vehicle = get<std::uint32_t>(b, at);
  s.moment = get<std::uint64_t>(b, at);
  const auto status = get<std::uint32_t>(b, at);
  if (status > 2U) throw Error(where + "damaged");
  s.status = static_cast<Status>(status);
  for (const Field& f : kFields) s.state.*f.value = std::bit_cast<double>(get<std::uint64_t>(b, at));
  hash_.add(b);
  ++records_;
  return s;
}

}  // namespace asp
