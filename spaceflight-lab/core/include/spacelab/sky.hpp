#pragma once
#include "spacelab/frames.hpp"

namespace spacelab {

// Short series from Montenbruck and Gill, "Satellite Orbits" (2000), 3.3.2. J2000, from the centre of the Earth, metres.
[[nodiscard]] Vec3 sun_position(Time t);   // good to about 0.01 degrees, 1950 to 2050
[[nodiscard]] Vec3 moon_position(Time t);  // good to a few arc minutes

// The part of the Sun's disc that can be seen from r: 1 in sunlight, 0 in the full shadow of the Earth, between in the half shadow.
// The Earth is taken as a ball without air.
[[nodiscard]] double sunlight(const Vec3& r, const Vec3& sun);

// Air density, kg/m3, for a height above the ellipsoid in metres: an average Sun, no day and night, no storms (exponential fits to
// CIRA-72, from Vallado's textbook). The real density is often 2 times lower or higher and can be 10 times higher in a solar storm.
// Good from 150 km. Zero above 1500 km.
[[nodiscard]] double air_density(double height);

}  // namespace spacelab
