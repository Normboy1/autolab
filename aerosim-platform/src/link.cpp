#include "asp/link.hpp"

#include <algorithm>
#include <cmath>

namespace asp {

void Link::send(std::span<const std::uint8_t> bytes, std::uint64_t now_us) {
  // Always the same number of draws, so that changing one setting does not change the others' luck.
  const double lost = random_.uniform(), late = random_.uniform(), damaged = random_.uniform();
  const std::uint64_t where = random_.bits();
  if (lost < spec_.loss) return;
  const auto free = std::find_if(flying_.begin(), flying_.end(), [](const Flying& f) { return f.size == 0; });
  if (free == flying_.end() || bytes.empty() || bytes.size() > free->bytes.size()) {
    ++overflowed_;
    return;
  }
  std::copy(bytes.begin(), bytes.end(), free->bytes.begin());
  free->size = bytes.size();
  if (damaged < spec_.damage) free->bytes[(where >> 3U) % bytes.size()] ^= static_cast<std::uint8_t>(1U << (where & 7U));
  free->arrives = now_us + static_cast<std::uint64_t>(std::llround((spec_.delay_ms + (spec_.jitter_ms * late)) * 1000.0));
  free->order = order_++;
  earliest_ = std::min(earliest_, free->arrives);
}

std::size_t Link::receive(fsw::Buffer& into, std::uint64_t now_us) {
  if (now_us < earliest_) return 0;
  Flying* first = nullptr;
  std::uint64_t after = ~std::uint64_t{0};
  for (Flying& f : flying_) {
    if (f.size == 0) continue;
    if (first == nullptr || f.arrives < first->arrives || (f.arrives == first->arrives && f.order < first->order)) {
      if (first != nullptr) after = std::min(after, first->arrives);
      first = &f;
    } else {
      after = std::min(after, f.arrives);
    }
  }
  if (first == nullptr) {
    earliest_ = after;
    return 0;
  }
  if (first->arrives > now_us) {
    earliest_ = first->arrives;
    return 0;
  }
  const std::size_t n = first->size;
  into = first->bytes;
  first->size = 0;
  earliest_ = after;
  return n;
}

}  // namespace asp
