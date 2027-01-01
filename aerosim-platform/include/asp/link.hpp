#pragma once
#include <array>
#include <cstdint>
#include <span>

#include "asp/random.hpp"
#include "asp/scenario.hpp"
#include "fsw/packet.hpp"

namespace asp {

// One direction of a connection that can be slow, uneven, and lose or damage packets. The same seed gives the same troubles.
class Link {
 public:
  Link(const LinkSpec& spec, std::uint64_t seed) : spec_(spec), random_(seed) {}
  void send(std::span<const std::uint8_t> bytes, std::uint64_t now_us);
  // The packet that arrived first, if it has arrived by now; else 0 bytes. With jitter, packets can overtake each other.
  std::size_t receive(fsw::Buffer& into, std::uint64_t now_us);
  [[nodiscard]] std::uint32_t overflowed() const { return overflowed_; }

  static constexpr std::size_t kInFlight = 128;

 private:
  struct Flying {
    fsw::Buffer bytes{};
    std::size_t size = 0;  // 0: free
    std::uint64_t arrives = 0, order = 0;
  };
  LinkSpec spec_;
  Random random_;
  std::array<Flying, kInFlight> flying_{};
  std::uint64_t order_ = 0, earliest_ = ~std::uint64_t{0};
  std::uint32_t overflowed_ = 0;
};

}  // namespace asp
