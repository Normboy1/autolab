#pragma once

#include <optional>

#include "aerosim/scene.hpp"

namespace aerosim {

// Colour-only geometry. Keep the original boxes for detection, physics and
// sensor data. Rasterise the detailed surfaces once before the camera workers
// start, then depth-test them against the remaining scene along each ray.
class Scenery {
 public:
  Scenery(const Scene& scene, const Vec3& origin, const Quat& camera, const CameraSpec& spec,
          double focal, const Weather& weather);
  bool active() const { return background_.has_value(); }
  bool replaces(int object) const { return object >= 0 && replace_[static_cast<size_t>(object)] != 0; }
  const Scene& background() const { return *background_; }

  struct Fragment {
    float depth;
    Eigen::Vector3f color;
  };
  const Fragment& pixel(size_t i) const { return pixels_[i]; }
  double shade(const Vec3& relative) const;
  Vec3 pavement(const Vec3& p, const Vec3& base, double wet) const;

 private:
  // The models use metres above their own bases. Conversion to NED happens
  // only in the model transform.
  Vec3 camera_point(const Vec3& p) const { return offset_ + transform_ * p; }
  bool visible(const Vec3& p, double radius) const;
  template<bool shadow = false>
  void raster(Vec3 a, Vec3 b, Vec3 c, const Vec3& color);
  void triangle(const Vec3& a, const Vec3& b, const Vec3& c, const Vec3& color);
  void quad(const Vec3& a, const Vec3& b, const Vec3& c, const Vec3& d, const Vec3& color);
  void box(const Vec3& center, const Vec3& size, const Vec3& color);
  void rod(const Vec3& a, const Vec3& b, double r, const Vec3& color, int sides = 6);
  void trunk(const SceneObject& o);
  void crown(const SceneObject& o);
  void crops(const SceneObject& o);
  void roof(const SceneObject& o);
  void silo(const SceneObject& o);
  void wheel(const Vec3& center, double radius, double width, bool tractor);
  void vehicle(const SceneObject& o);
  void machinery(const SceneObject& o);
  void person(const SceneObject& o);
  void streets(const Scene& scene, const Vec3& origin, const Mat3& view);
  void storefront(const SceneObject& o);

  std::optional<Scene> background_;
  std::vector<uint8_t> replace_;
  std::vector<Fragment> pixels_;
  static constexpr int map_size = 1024;
  std::vector<float> shadows_;
  Mat3 shadow_projection_, shadow_world_;
  Vec3 shadow_origin_;
  std::vector<const SceneObject*> cars_;
  std::vector<Vec3> lamps_;
  Vec3 offset_, sun_, local_sun_, sky_, direct_;
  Mat3 transform_;
  double focal_, cx_, cy_, far_, daylight_;
  int width_, height_;
};

}  // namespace aerosim
