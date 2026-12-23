#pragma once

#include "scenery.hpp"

namespace aerosim {

// Read-only per-view lighting. The reference camera remains responsible for
// primary intersections, depth, labels and lens geometry.
class Cinematic {
 public:
  Cinematic(const Scene& scene, const Weather& weather, double focal_length, const CameraSpec& spec,
            const Vec3& origin, const Quat& camera);
  Vec3 color(size_t index, const RayHit& hit, const Vec3& dir, double forward, const Vec3& base) const;
  void finish(CameraImage& image) const;

 private:
  Vec3 sky(const Vec3& dir) const;
  Vec3 shade(const RayHit& hit, const Vec3& dir, const Vec3& base) const;
  Vec3 interior(const RayHit& hit, const Vec3& dir, double footprint) const;
  Vec3 exterior(const RayHit& hit, const Vec3& dir, Vec3 base, double footprint) const;
  Vec3 reflection(const RayHit& hit, const Vec3& dir, double roughness) const;
  Scenery scenery_;
  const Scene& scene_;
  const Weather& weather_;
  Vec3 origin_, sun_, horizon_, zenith_, sunlight_;
  double focal_, max_depth_, twilight_, daylight_, clarity_;
};

}  // namespace aerosim
