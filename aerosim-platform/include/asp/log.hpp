#pragma once
// Recordings: docs/icd.md, section 3.
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "asp/engine.hpp"

namespace asp {

[[nodiscard]] std::uint32_t crc32(std::span<const std::uint8_t> bytes);

class Fnv {
 public:
  void add(std::span<const std::uint8_t> bytes) {
    for (const std::uint8_t b : bytes) hash_ = (hash_ ^ b) * 0x100000001B3ULL;
  }
  [[nodiscard]] std::uint64_t value() const { return hash_; }

 private:
  std::uint64_t hash_ = 0xCBF29CE484222325ULL;
};

// The program that made a recording: version, compiler, system, processor. JSON.
[[nodiscard]] std::string build_info();
// The header of a recording of this scenario. JSON.
[[nodiscard]] std::string make_header(const Scenario& scenario, const std::string& data);

class LogWriter {
 public:
  LogWriter(const std::string& path, const std::string& header);
  void add(const Sample& s);
  // Write the end record. Without it, readers treat the recording as cut short. Throws if anything could not be written.
  void finish();
  [[nodiscard]] std::uint64_t hash() const { return hash_.value(); }
  [[nodiscard]] std::uint64_t records() const { return records_; }

 private:
  std::string path_;
  std::ofstream out_;
  std::vector<std::uint8_t> buffer_;
  Fnv hash_;
  std::uint64_t records_ = 0;
};

class LogReader {
 public:
  explicit LogReader(const std::string& path);
  [[nodiscard]] const std::string& header() const { return header_; }
  // The next record, or nothing at the end. Throws Error at a damaged or missing record.
  [[nodiscard]] std::optional<Sample> next();
  // After next() returned nothing.
  [[nodiscard]] std::uint64_t hash() const { return hash_.value(); }
  [[nodiscard]] std::uint64_t records() const { return records_; }

 private:
  bool read(std::span<std::uint8_t> into);
  std::string path_;
  std::ifstream in_;
  std::string header_;
  Fnv hash_;
  std::uint64_t records_ = 0;
  bool finished_ = false;
};

}  // namespace asp
