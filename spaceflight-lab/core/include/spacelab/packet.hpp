#pragma once
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "spacelab/time.hpp"

namespace spacelab {

// CCSDS Space Packets (133.0-B): a sync marker so that a reader can find its place again after damage, a 6-byte header, the time in
// CCSDS day-segmented form with microseconds (301.0-B), the values big-endian, and a CRC-16. Byte by byte in docs/icd.md.
inline constexpr std::array<std::uint8_t, 4> kSyncMarker = {0x1A, 0xCF, 0xFC, 0x1D};

[[nodiscard]] std::uint16_t crc16(std::span<const std::uint8_t> bytes);  // CCITT: polynomial 0x1021, start 0xFFFF

class PacketWriter {
 public:
  void u8(std::uint8_t v) { bytes_.push_back(v); }
  void u16(std::uint16_t v) { put(v, 2); }
  void u32(std::uint32_t v) { put(v, 4); }
  void f32(float v) { put(std::bit_cast<std::uint32_t>(v), 4); }
  void f64(double v) { put(std::bit_cast<std::uint64_t>(v), 8); }

  // Marker, header, time, the values of the packet, checksum.
  template <class Packet>
  [[nodiscard]] static std::vector<std::uint8_t> frame(const Packet& p, Time t, std::uint16_t sequence) {
    PacketWriter w;
    w.begin(Packet::kApid, t, sequence);
    p.write(w);
    return w.end();
  }

 private:
  void begin(std::uint16_t apid, Time t, std::uint16_t sequence);
  std::vector<std::uint8_t> end();
  void put(std::uint64_t v, int n) {
    for (int i = n - 1; i >= 0; --i) bytes_.push_back(static_cast<std::uint8_t>(v >> (8 * i)));
  }
  std::vector<std::uint8_t> bytes_;
};

}  // namespace spacelab
