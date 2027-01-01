#include "fsw/packet.hpp"

namespace fsw {

namespace {
constexpr std::uint8_t kStart = 0xA5;
constexpr std::uint8_t kVersion = 1;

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

// Little-endian on any processor.
void put(Buffer& out, std::size_t at, std::uint32_t w) {
  for (std::size_t i = 0; i < 4; ++i) out[at + i] = static_cast<std::uint8_t>((w >> (8U * i)) & 0xFFU);
}
std::uint32_t get(std::span<const std::uint8_t> in, std::size_t at) {
  std::uint32_t w = 0;
  for (std::size_t i = 0; i < 4; ++i) w |= static_cast<std::uint32_t>(in[at + i]) << (8U * i);
  return w;
}
}  // namespace

std::uint32_t crc32(std::span<const std::uint8_t> bytes) {
  std::uint32_t c = 0xFFFFFFFFU;
  for (const std::uint8_t b : bytes) c = kTable[(c ^ b) & 0xFFU] ^ (c >> 8U);
  return c ^ 0xFFFFFFFFU;
}

std::size_t encode(const Packet& p, Buffer& out) {
  const std::size_t n = p.count < kMaxWords ? p.count : kMaxWords;
  out[0] = kStart;
  out[1] = kVersion;
  out[2] = static_cast<std::uint8_t>(p.port);
  out[3] = static_cast<std::uint8_t>(n);
  put(out, 4, p.seq);
  put(out, 8, p.time_us);
  for (std::size_t i = 0; i < n; ++i) put(out, 12 + (4 * i), p.words[i]);
  const std::size_t end = 12 + (4 * n);
  put(out, end, crc32(std::span<const std::uint8_t>(out).first(end)));
  return end + 4;
}

bool decode(std::span<const std::uint8_t> in, Packet& out) {
  if (in.size() < kOverhead || in.size() > kMaxPacket || in[0] != kStart || in[1] != kVersion || in[2] >= kPorts) return false;
  const std::size_t n = in[3];
  if (in.size() != kOverhead + (4 * n)) return false;
  if (get(in, in.size() - 4) != crc32(in.first(in.size() - 4))) return false;
  out.port = static_cast<Port>(in[2]);
  out.seq = get(in, 4);
  out.time_us = get(in, 8);
  out.count = n;
  for (std::size_t i = 0; i < n; ++i) out.words[i] = get(in, 12 + (4 * i));
  return true;
}

}  // namespace fsw
