#pragma once
// The packets between the vehicle and the flight computer: docs/icd.md, section 5.
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>

namespace fsw {

// Sources of sensor packets, then the two that the flight computer sends on. The value is the packet's kind on the wire.
enum class Port : std::uint8_t { Air1, Air2, Air3, Iru1, Iru2, Iru3, Gps, Command, Telemetry };
inline constexpr std::size_t kUnits = 7;
inline constexpr std::size_t kPorts = 9;
inline constexpr std::array<const char*, kPorts> kPortNames{"air1", "air2", "air3", "iru1", "iru2", "iru3", "gps", "command", "telemetry"};

inline constexpr std::size_t kMaxWords = 16;
inline constexpr std::size_t kOverhead = 16;
inline constexpr std::size_t kMaxPacket = kOverhead + (4 * kMaxWords);
using Buffer = std::array<std::uint8_t, kMaxPacket>;

struct Packet {
  Port port = Port::Air1;
  std::uint32_t seq = 0;
  std::uint32_t time_us = 0;  // when the data was measured; wraps after 71 minutes
  std::array<std::uint32_t, kMaxWords> words{};
  std::size_t count = 0;

  void add(std::uint32_t w) {
    if (count < kMaxWords) words[count++] = w;
  }
  void add(std::int32_t w) { add(static_cast<std::uint32_t>(w)); }
  void add(float x) { add(std::bit_cast<std::uint32_t>(x)); }
  [[nodiscard]] float real(std::size_t i) const { return std::bit_cast<float>(words[i]); }
  [[nodiscard]] std::int32_t whole(std::size_t i) const { return static_cast<std::int32_t>(words[i]); }
};

[[nodiscard]] std::uint32_t crc32(std::span<const std::uint8_t> bytes);
// Bytes used in out.
std::size_t encode(const Packet& p, Buffer& out);
// False for anything that is not a whole, undamaged packet; out is then not to be used.
[[nodiscard]] bool decode(std::span<const std::uint8_t> in, Packet& out);

}  // namespace fsw
