#pragma once
#include <cmath>
#include <cstdint>
#include <numbers>

namespace asp {

// Random numbers that are the same with every standard library, unlike std::normal_distribution. The generator is SplitMix64.
class Random {
 public:
  explicit Random(std::uint64_t seed) : state_(seed) {}
  std::uint64_t bits() {
    state_ += 0x9E3779B97F4A7C15ULL;
    std::uint64_t z = state_;
    z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31U);
  }
  // From 0 up to, but not including, 1.
  double uniform() { return static_cast<double>(bits() >> 11U) * 0x1.0p-53; }
  // Mean 0, standard deviation 1.
  double normal() {
    const double u = 1.0 - uniform();
    return std::sqrt(-2.0 * std::log(u)) * std::cos(2.0 * std::numbers::pi * uniform());
  }

 private:
  std::uint64_t state_;
};

}  // namespace asp
