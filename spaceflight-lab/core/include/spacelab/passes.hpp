#pragma once
#include <functional>
#include <vector>

#include "spacelab/frames.hpp"

namespace spacelab {

struct Look {
  double elevation = 0, azimuth = 0, range = 0;  // rad (azimuth from north by east), m
};
// Where a satellite stands in the sky of a place on the ground, without refraction.
[[nodiscard]] Look look_at(const Geodetic& station, const Vec3& satellite_ecef);

struct Pass {
  Time rise, top, set;
  double max_elevation = 0;
};
// Times above min_elevation, each to within a tenth of a second. A pass already under way at the start, or not over at the end, is cut there.
// position gives Earth-fixed coordinates. Passes shorter than half a minute can be missed.
[[nodiscard]] std::vector<Pass> find_passes(const Geodetic& station, const std::function<Vec3(Time)>& position, Time from, Time to,
                                            double min_elevation);

}  // namespace spacelab
