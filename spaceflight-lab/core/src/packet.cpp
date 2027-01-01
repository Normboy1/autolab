#include "spacelab/packet.hpp"

#include <stdexcept>

namespace spacelab {

std::uint16_t crc16(std::span<const std::uint8_t> bytes) {
  unsigned crc = 0xFFFF;
  for (const std::uint8_t b : bytes) {
    crc ^= static_cast<unsigned>(b) << 8;
    for (int i = 0; i < 8; ++i) crc = (crc & 0x8000U) != 0 ? ((crc << 1) ^ 0x1021U) & 0xFFFFU : (crc << 1) & 0xFFFFU;
  }
  return static_cast<std::uint16_t>(crc);
}

void PacketWriter::begin(std::uint16_t apid, Time t, std::uint16_t sequence) {
  constexpr std::int64_t kDay = 86'400'000'000, k1958 = -4383;  // days from 1970 to the CCSDS epoch
  const std::int64_t day = t.us / kDay - k1958, us = t.us % kDay;
  if (t.us < 0 || day > 0xFFFF) throw std::out_of_range("the time does not fit in a packet");
  bytes_.assign(kSyncMarker.begin(), kSyncMarker.end());
  u16(static_cast<std::uint16_t>(0x0800U | (apid & 0x7FFU)));      // version 0, telemetry, with secondary header
  u16(static_cast<std::uint16_t>(0xC000U | (sequence & 0x3FFFU)));  // not split over packets
  u16(0);                                                           // the length, known at the end
  u16(static_cast<std::uint16_t>(day));
  u32(static_cast<std::uint32_t>(us / 1000));
  u16(static_cast<std::uint16_t>(us % 1000));
}

std::vector<std::uint8_t> PacketWriter::end() {
  constexpr std::size_t kHeader = 4 + 6;
  const auto length = static_cast<std::uint16_t>(bytes_.size() + 2 - kHeader - 1);  // CCSDS: bytes after the header, less one
  bytes_[8] = static_cast<std::uint8_t>(length >> 8);
  bytes_[9] = static_cast<std::uint8_t>(length & 0xFF);
  u16(crc16(std::span(bytes_).subspan(4)));
  return std::move(bytes_);
}

}  // namespace spacelab
