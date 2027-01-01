#pragma once
#include <cmath>
#include <numbers>

namespace fsw {

inline constexpr float kPi = std::numbers::pi_v<float>;
inline constexpr float kG = 9.80665F;
constexpr float radians(float degrees) { return degrees * (kPi / 180.0F); }

// Unlike std::clamp, gives lo for NaN.
constexpr float limit(float x, float lo, float hi) { return !(x > lo) ? lo : (x > hi ? hi : x); }
// To -pi..pi.
inline float wrap(float a) { return std::remainder(a, 2.0F * kPi); }
// True airspeed over equivalent airspeed, in the 1976 standard atmosphere below 11 km.
inline float tas_ratio(float alt_m) { return std::pow(1.0F - (2.25577e-5F * limit(alt_m, -500.0F, 11000.0F)), -2.12794F); }

}  // namespace fsw
