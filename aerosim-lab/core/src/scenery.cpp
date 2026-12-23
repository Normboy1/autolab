#include "scenery.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace aerosim {
namespace {
constexpr double near_plane = 0.025;
const Vec3 rubber(0.006, 0.008, 0.011), steel(0.16, 0.20, 0.24), glass(0.019, 0.046, 0.077);
const Vec3 taillight(3.5, 0.016, 0.004), headlight(1.45, 2.0, 2.8);

bool is_car(const SceneObject& o) {
  return (o.kind == "vehicle" && o.group == "traffic") || (o.kind == "ego" && o.group == "ego");
}
bool is_tree(const SceneObject& o) {
  return o.name == "tree_crown" || o.group == "farm/orchard/canopy";
}
bool is_trunk(const SceneObject& o) {
  return o.name == "tree_trunk" || o.group == "farm/orchard/trunks";
}
bool is_crop(const SceneObject& o) {
  return (o.kind == "crop" || o.kind == "crop_canopy" || o.kind == "weed") && o.group.starts_with("farm/");
}
bool is_silo(const SceneObject& o) {
  return o.group == "farm/farmstead" && o.name.starts_with("grain_bin");
}
bool is_machine(const SceneObject& o) {
  return o.group == "farm/machinery" && (o.name.starts_with("tractor_") || o.name == "sprayer");
}
bool replaces_box(const SceneObject& o) {
  return is_car(o) || is_crop(o) || is_tree(o) || is_trunk(o) || is_machine(o) || is_silo(o) || o.kind == "pedestrian";
}
}  // namespace

Scenery::Scenery(const Scene& scene, const Vec3& origin, const Quat& camera, const CameraSpec& spec,
                 double focal, const Weather& weather)
    : sun_(weather.sun_direction()), focal_(focal), cx_(0.5 * spec.width), cy_(0.5 * spec.height),
      far_(spec.max_depth), width_(spec.width), height_(spec.height) {
  if (weather.indoor || std::none_of(scene.objects.begin(), scene.objects.end(), replaces_box)) return;
  daylight_ = clamp((0.27 - sun_.z()) * 1.9, 0.0, 1.0);
  sky_ = Vec3(0.36, 0.48, 0.72) * (0.14 + 0.51 * daylight_);
  const double sunset = clamp(1.0 + 2.1 * sun_.z(), 0.0, 1.0);
  direct_ = Vec3(1.0, 0.87 - sunset * 0.45, 0.67 - sunset * 0.52)
          * weather.sun_intensity() * (1.0 + sunset * 1.8);
  pixels_.resize(static_cast<size_t>(width_) * static_cast<size_t>(height_),
                 {std::numeric_limits<float>::infinity(), Eigen::Vector3f::Zero()});
  // Preserve the original object IDs. A secondary cast through an opening
  // still indexes the full scene's materials and the existing ground paint.
  replace_.reserve(scene.objects.size());
  for (const auto& o : scene.objects) replace_.push_back(replaces_box(o));
  background_ = scene;
  std::erase_if(background_->objects, [this](const SceneObject& o) { return replaces(o.id); });

  const Mat3 view = camera.toRotationMatrix().transpose();
  if (weather.sun_intensity() > 0.02) {
    // Focus sunlight on the foreground. Snap the light to a world texel
    // so moving the camera does not slide the pattern across the ground.
    shadows_.assign(map_size*map_size, -std::numeric_limits<float>::infinity());
    const Vec3 across = sun_.cross(Vec3::UnitZ()).normalized();
    Mat3 light;
    light.row(0) = sun_.transpose();
    light.row(1) = across.transpose() * (map_size/34.0);
    light.row(2) = sun_.cross(across).transpose() * (map_size/34.0);
    shadow_projection_ = light * view.transpose();
    shadow_world_ = light;
    shadow_origin_ = light * origin;
    const Vec3 focus = light * (origin + camera*Vec3(6,0,0));
    for (int k : {1, 2}) shadow_origin_[k] += map_size/2 - std::round(focus[k]);
  }
  if (!scene.paints.empty()) streets(scene,origin,view);
  for (const auto& o : scene.objects) {
    const bool building = o.group.starts_with("buildings/");
    const bool farm = o.group == "farm/farmstead";
    if (!replaces(o.id) && !building && !farm) continue;
    const Vec3 base = o.center + Vec3(0, 0, o.half_extents.z());
    if (is_car(o) && o.half_extents.z() > 0.32 && (origin - base).norm() < 65) cars_.push_back(&o);
    offset_ = view * (base - origin);
    Mat3 model = o.rot_t.transpose();
    model.col(2) *= -1;
    transform_ = view * model;
    local_sun_ = model.transpose() * sun_;
    if (!visible({0, 0, o.half_extents.z()}, o.bound_radius + 5.0)) continue;
    if (is_car(o)) {
      // The rear sensor is mounted inside the cabin proxy.
      const Vec3 eye = o.rot_t * (origin - base);
      if (o.half_extents.z() > 0.32 && !(o.kind == "ego" && std::abs(eye.x()) < 1.55 &&
          std::abs(eye.y()) < 0.9 && eye.z() > -1.5 && eye.z() < 0.25)) vehicle(o);
    } else if (is_crop(o)) {
      if (o.kind != "crop_canopy") crops(o);
    } else if (is_tree(o)) crown(o);
    else if (is_trunk(o)) trunk(o);
    else if (is_silo(o)) silo(o);
    else if (is_machine(o)) machinery(o);
    else if (o.kind == "pedestrian") person(o);
    else if (building) storefront(o);
    else if (farm && o.half_extents.z() > 1.0) roof(o);
  }
}

bool Scenery::visible(const Vec3& p, double r) const {
  const Vec3 v = camera_point(p);
  if (!shadows_.empty() && v.squaredNorm() < (23+r)*(23+r)) return true;
  return v.x() + r > near_plane && v.x() - r < far_ &&
         (std::abs(v.y()) - r) * focal_ < (v.x() + r) * cx_ &&
         (std::abs(v.z()) - r) * focal_ < (v.x() + r) * cy_;
}

// Camera coordinates are forward, right, down. Interpolate reciprocal
// forward depth at pixel centres, matching render_camera's pinhole model.
template<bool shadow>
void Scenery::raster(Vec3 a, Vec3 b, Vec3 c, const Vec3& color) {
  const auto project = [this](Vec3& v) {
    if constexpr (shadow) {
      const Vec3 p = shadow_projection_*v + shadow_origin_;
      v = Vec3(p.y(), p.z(), p.x());
      return;
    }
    const double q = 1.0 / v.x();
    v = Vec3(cx_ - 0.5 + v.y() * focal_ * q, cy_ - 0.5 + v.z() * focal_ * q, q);
  };
  project(a); project(b); project(c);
  const int width = shadow ? map_size : width_, height = shadow ? map_size : height_;
  const Vec3 lo = a.cwiseMin(b).cwiseMin(c), hi = a.cwiseMax(b).cwiseMax(c);
  if (lo.x() >= width || lo.y() >= height || hi.x() < 0.0 || hi.y() < 0.0) return;
  const int x0 = static_cast<int>(std::ceil(std::max(0.0, lo.x())));
  const int y0 = static_cast<int>(std::ceil(std::max(0.0, lo.y())));
  const int x1 = static_cast<int>(std::min(width - 1.0, hi.x()));
  const int y1 = static_cast<int>(std::min(height - 1.0, hi.y()));
  b -= a; c -= a;
  const double det = b.x() * c.y() - b.y() * c.x();
  if (std::abs(det) < 1e-10) return;
  const double du = c.y() / det, dv = -b.y() / det;
  for (int y = y0; y <= y1; ++y) {
    double u = (x0 - a.x()) * du - (y - a.y()) * c.x() / det;
    double v = (x0 - a.x()) * dv + (y - a.y()) * b.x() / det;
    size_t i = static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x0);
    for (int x = x0; x <= x1; ++x, ++i, u += du, v += dv) {
      if (u < -1e-7 || v < -1e-7 || u + v > 1.0000001) continue;
      const double depth = a.z() + b.z()*u + c.z()*v;
      if constexpr (shadow) {
        shadows_[i] = std::max(shadows_[i], static_cast<float>(depth));
      } else {
        const float z = static_cast<float>(1.0/depth);
        if (z < pixels_[i].depth) pixels_[i] = {z, color.cast<float>()};
      }
    }
  }
}

void Scenery::triangle(const Vec3& a, const Vec3& b, const Vec3& c, const Vec3& color) {
  const std::array<Vec3, 3> p{camera_point(a), camera_point(b), camera_point(c)};
  if (!shadows_.empty() && p[0].squaredNorm() < 45.0*45.0)
    raster<true>(p[0], p[1], p[2], color);
  int inside = 0;
  for (const auto& v : p) inside += v.x() >= near_plane;
  if (inside == 3) return raster(p[0], p[1], p[2], color);
  if (!inside) return;
  // Clip against the near plane so leaves passing the lens stay intact.
  std::array<Vec3, 4> clipped;
  size_t n = 0;
  Vec3 prev = p.back();
  for (const auto& v : p) {
    if ((v.x() < near_plane) != (prev.x() < near_plane))
      clipped[n++] = prev + (v - prev) * ((near_plane - prev.x()) / (v.x() - prev.x()));
    if (v.x() >= near_plane) clipped[n++] = v;
    prev = v;
  }
  for (size_t i = 2; i < n; ++i) raster(clipped[0], clipped[i - 1], clipped[i], color);
}

double Scenery::shade(const Vec3& relative) const {
  if (shadows_.empty()) return 0;
  const Vec3 p = shadow_world_ * relative + shadow_origin_;
  const double margin = std::min({p.y(),p.z(),map_size-p.y(),map_size-p.z()});
  if (margin < 2) return 0;
  const int u = static_cast<int>(p.y()), v = static_cast<int>(p.z());
  const double fx = p.y()-u, fy = p.z()-v;
  const auto blocked = [this,&p](int x, int y) {
    return shadows_[static_cast<size_t>(y*map_size+x)] > p.x() + 0.055 ? 1.0 : 0.0;
  };
  const double a = blocked(u,v)*(1-fx) + blocked(u+1,v)*fx;
  const double b = blocked(u,v+1)*(1-fx) + blocked(u+1,v+1)*fx;
  return (a*(1-fy)+b*fy) * clamp((margin-2)/64, 0., 1.);
}

void Scenery::quad(const Vec3& a, const Vec3& b, const Vec3& c, const Vec3& d, const Vec3& color) {
  triangle(a, b, c, color);
  triangle(a, c, d, color);
}

void Scenery::box(const Vec3& center, const Vec3& size, const Vec3& color) {
  const Vec3 r = size * 0.5;
  const Vec3 x(r.x(), 0, 0), y(0, r.y(), 0), z(0, 0, r.z());
  for (double s : {-1., 1.}) {
    const Vec3 a = center + s * x, b = center + s * y, c = center + s * z;
    quad(a-y-z, a+y-z, a+y+z, a-y+z, color * 0.74);
    quad(b-x-z, b+x-z, b+x+z, b-x+z, color * 0.59);
    quad(c-x-y, c+x-y, c+x+y, c-x+y, color * (s > 0 ? 1.15 : 0.31));
  }
}

void Scenery::rod(const Vec3& a, const Vec3& b, double r, const Vec3& color, int sides) {
  const Vec3 axis = (b-a).normalized(), x = axis.unitOrthogonal(), y = axis.cross(x);
  Vec3 last = x * r;
  for (int i = 1; i <= sides; ++i) {
    const double t = 2.0 * kPi * i / sides;
    const Vec3 edge = (std::cos(t) * x + std::sin(t) * y) * r;
    const double diffuse = (edge + last).dot(local_sun_) / (2.0 * r);
    quad(a+last, a+edge, b+edge, b+last, color * (0.7 + 0.45 * diffuse));
    triangle(a, a+last, a+edge, color * 0.8);
    triangle(b, b+edge, b+last, color);
    last = edge;
  }
}

void Scenery::wheel(const Vec3& center, double radius, double width, bool tractor) {
  const Vec3 axis(0, std::copysign(0.5 * width, center.y()), 0);
  const Vec3 rim = center + axis * 1.02;
  const bool close = offset_.norm() < 27.0;
  const int sides = close ? 24 : 10;
  rod(center-axis, center+axis, radius, rubber, sides);
  const Vec3 metal = tractor ? Vec3(0.76, 0.43, 0.042) : steel;
  rod(rim, rim+axis*0.03, radius * 0.66, metal, sides);
  if (!close) return;
  rod(rim+axis*0.04, rim+axis*0.05, radius * 0.57, tractor ? metal * 0.45 : rubber, sides);
  rod(rim+axis*0.06, rim+axis*0.12, radius * 0.22, metal, 10);
  for (int i = 0; i < 8; ++i) {
    const double t = kPi * i / 4;
    const Vec3 spoke(std::cos(t), 0, std::sin(t));
    rod(rim+axis*0.07, rim+axis*0.07+spoke*(radius*0.6), radius * 0.052, metal);
    if (tractor) {
      for (double d : {0., kPi/8}) {
        const Vec3 tread = center + Vec3(std::cos(t+d), 0, std::sin(t+d)) * radius;
        rod(tread-axis, tread+axis, 0.041, rubber * 1.45, 4);
      }
    }
  }
}

void Scenery::vehicle(const SceneObject& o) {
  const double length = o.half_extents.x(), width = o.half_extents.y();
  const bool ego = o.kind == "ego", close = offset_.norm() < 40.0;
  const Vec3 paint = (ego ? Vec3(0.037, 0.071, 0.122) : o.color).cwiseProduct(sky_ + direct_*0.25);
  const Vec3 highlight = paint * 1.35 + sky_ * 0.12;
  const Vec3 windshield = glass * (0.18 + 0.46*daylight_) + sky_ * 0.032;
  // Rounded-off corners at each body height give a sloping hood, flared
  // shoulder line, a tapered glasshouse and a low rear diffuser.
  using Ring = std::array<Vec3, 8>;
  const auto ring = [=](double back, double front, double w, double z, double nose) -> Ring {
    const double x = length * back, y = w * width, f = length * front;
    return {Vec3(x,-0.82*y,z), Vec3(x,0.82*y,z), Vec3(x+0.16,y,z),
            Vec3(f-0.15,y,nose), Vec3(f,0.79*y,nose), Vec3(f,-0.79*y,nose),
            Vec3(f-0.15,-y,nose), Vec3(x+0.16,-y,z)};
  };
  const auto join = [this](const Ring& a, const Ring& b, const Vec3& face, const Vec3& side) {
    for (size_t i = 0; i < a.size(); ++i) {
      const size_t j = (i + 1) % a.size();
      Vec3 c = i % 4 == 0 ? face : side;
      if (i % 2) c = (face + side) * (i == 1 || i == 5 ? 0.38 : 0.67);
      quad(a[i], a[j], b[j], b[i], c);
    }
  };
  const auto cap = [this](const Ring& a, const Vec3& c) {
    for (size_t i = 2; i < a.size(); ++i) triangle(a[0], a[i-1], a[i], c);
  };
  const Ring keel = ring(-0.94, 0.95, 0.91, -0.076, -0.06);
  const Ring bumper = ring(-1, 1, 0.972, 0.096, 0.08);
  const Ring belt = ring(-0.993, 0.997, 1.0, 0.49, 0.44);
  const Ring deck = ring(-0.98, 0.967, 0.949, 0.673, 0.547);
  const Ring sill = ring(-0.86, 0.58, 0.899, 0.72, 0.69);
  const Ring top = ring(-0.432, 0.148, 0.734, ego ? 1.15 : 1.29, ego ? 1.15 : 1.29);
  const Ring roofline = ring(-0.38, 0.106, 0.686, top[0].z()+0.06, top[0].z()+0.06);
  cap(keel, rubber);
  join(keel, bumper, rubber, rubber*1.6);
  join(bumper, belt, paint * 0.69, paint);
  join(belt, deck, paint * 0.39, paint * 1.12);
  join(deck, sill, highlight, highlight * 0.77);
  join(sill, top, windshield, windshield * 0.38);
  join(top, roofline, highlight, paint);
  cap(roofline, highlight * 1.18);
  if (close) {
    // Heated rear glass and the centre lamp follow the window slope.
    for (int i = 1; i <= 7; ++i) {
      const double f = i/8.0;
      const Vec3 a = sill[0]*(1-f)+top[0]*f, b = sill[1]*(1-f)+top[1]*f;
      rod(a,b,0.005,windshield*1.85,3);
    }
    const Vec3 stop = (top[0]+top[1])*0.491+(sill[0]+sill[1])*0.009;
    box(stop,{0.026,0.48,0.021},taillight*0.49);
  }
  for (double s : {-1., 1.}) {
    for (double x : {-0.63, 0.605}) wheel({x*length, s*width*0.91, 0.106}, 0.356, 0.237, false);
    const double end = s * length;
    const Vec3 lamp = s < 0 ? taillight : headlight;
    const double z = s < 0 ? 0.562 : 0.467;
    box({end, 0, z}, {0.033, 1.61*width, 0.146}, rubber);
    if (s < 0) box({end-0.029, 0, z}, {0.024, 1.52*width, 0.024}, lamp * 0.58);
    for (double sign : {-1., 1.}) {
      const double y = sign * width;
      box({end+s*0.022, 0.617*y, z+0.021}, {0.046, 0.402*width, 0.042}, lamp);
      box({end+s*0.022, 0.737*y, z-0.032}, {0.044, 0.159*width, 0.031}, lamp * 0.89);
      if (!close) continue;
      rod({end, 0.797*y, z+0.027}, {end*0.918, 0.983*y, z+0.04}, 0.023, lamp);
      box({end+s*0.006, 0.66*y, 0.168}, {0.035, 0.267, 0.106}, rubber);
      if (s < 0) box({end-0.016, 0.665*y, 0.178}, {0.028, 0.23, 0.018}, taillight*0.18);
    }
    if (!close) continue;
    for (size_t k = 0; k < sill.size(); ++k) {
      if ((s > 0) == (sill[k].y() > 0)) rod(sill[k], top[k], 0.031, paint, 4);
    }
    rod({-0.31,0.9*s*width,0.707}, {-0.35,0.73*s*width,top[0].z()}, 0.042, rubber, 4);
    box({0.89,1.017*s*width,0.79}, {0.207,0.265,0.102}, highlight);
    box({0.783,1.032*s*width,0.79}, {0.014,0.181,0.072}, glass);
    for (double x : {-1.17, 0.14}) box({x,s*width,0.51}, {0.17,0.035,0.033}, steel);
  }
  if (close) {
    box({-length-0.007,0,0.305}, {0.034,0.602,0.2}, rubber);
    box({-length-0.028,0,0.306}, {0.01,0.47,0.119}, Vec3(0.62,0.63,0.56));
    for (int i = -3; i <= 3; ++i)
      box({-length-0.035,0.048*i,0.307}, {0.006,0.022,0.06}, rubber);
    box({length+0.005,0,0.213}, {0.025,0.78,0.221}, rubber);
    for (int i = 0; i < 4; ++i) box({length+0.021,0,0.138+0.048*i}, {0.02,0.735,0.009}, steel);
    if (ego) {
      for (double s : {-1., 1.}) box({-length*0.94,s*0.53,0.756}, {0.105,0.039,0.177}, rubber);
      box({-length*0.94,0,0.845}, {0.224,1.797,0.036}, rubber*2.7);
      box({-length*0.94-0.112,0,0.847}, {0.015,1.78,0.012}, steel);
    }
  }
}

Vec3 Scenery::pavement(const Vec3& p, const Vec3& base, double wet) const {
  Vec3 c = base;
  for (const Vec3& light : lamps_) {
    const double d = (p-light).squaredNorm();
    if (d < 69.0) c += Vec3(1.0,0.554,0.245) * (0.074-0.062*daylight_+0.037*wet) * std::exp(-d/11.);
  }
  for (const auto* car : cars_) {
    const Vec3 offset = p - car->center;
    if (offset.squaredNorm() > 256.0) continue;
    const Vec3 q = car->rot_t * offset;
    const double x = std::abs(q.x()) - car->half_extents.x(), y = std::abs(q.y());
    const double shadow = clamp(1.0 - (x+0.12) * 1.8, 0., 1.) * clamp(1.0 - (y-0.73) * 2.4, 0., 1.);
    c *= 1.0 - 0.92 * shadow;
    if (x < -0.14) continue;
    const double d = y - 0.66;
    if (q.x() < 0) {
      const double falloff = clamp((x+0.14)*1.9,0.,1.);
      c += taillight * (0.003 + wet * 0.079) * falloff * std::exp(-x*0.72 - d*d*7.2);
    } else {
      const double cone = d / (0.65 + x * 0.14);
      c += headlight * (0.034 + 0.081 * (1.0 - daylight_)) * std::exp(-x*0.16 - cone*cone);
    }
  }
  return c;
}

void Scenery::person(const SceneObject& o) {
  const double h = o.half_extents.z()*2;
  const Vec3 shirt = o.color.cwiseProduct(sky_ + direct_*0.4);
  const Vec3 skin = Vec3(0.45,0.235,0.125) * (0.35 + (o.id % 5) * 0.16);
  const double step = 0.13 * std::sin(3.2 * (o.center.x() + o.center.y()));
  for (double s : {-1., 1.}) {
    const Vec3 foot(s*step,s*0.089,0.072);
    rod(foot, {0,s*0.091,h*0.5}, 0.074, glass);
    box(foot, {0.212,0.119,0.105}, rubber);
    rod({-s*step,s*0.217,h*0.47}, {0,s*0.157,h*0.766}, 0.06, shirt);
  }
  rod({0,0,h*0.46}, {0,0,h*0.81}, 0.193, shirt);
  rod({0,0,h*0.8}, {0,0,h*0.96}, 0.117, skin);
  rod({0,0,h*0.944}, {0,0,h}, 0.124, rubber);
}

void Scenery::streets(const Scene& scene, const Vec3& origin, const Mat3& view) {
  // Generated blocks have one rectangular sidewalk each. Leave the
  // rounded intersection corners and the zebra crossings unobstructed.
  const Vec3 post(0.032,0.042,0.055);
  for (const auto& block : scene.paints) {
    if (block.kind != 1 || block.poly.size() != 4) continue;
    const auto extent = (block.hi-block.lo).eval();
    if (extent.maxCoeff() > 170.0 || extent.minCoeff() < 14.0) continue;
    for (int side = 0; side < 4; ++side) {
      const bool along_x = side < 2;
      const double length = along_x ? extent.x() : extent.y();
      const double sign = (side%2 == 0) ? 1.0 : -1.0;
      const Vec3 center(block.lo.x()+0.5*extent.x()*(along_x ? 1 : 1-sign),
                        block.lo.y()+0.5*extent.y()*(along_x ? 1-sign : 1),0);
      Mat3 model;
      model.col(0) = along_x ? Vec3::UnitX() : Vec3::UnitY();
      model.col(1) = along_x ? Vec3(0,sign,0) : Vec3(sign,0,0);
      model.col(2) = -Vec3::UnitZ();
      transform_ = view*model;
      offset_ = view*(center-origin);
      local_sun_ = model.transpose()*sun_;
      if (!visible(Vec3::Zero(),length*0.5+7.0)) continue;
      box({0,0.087,0.058},{length-11.,0.179,0.116},steel*0.75);
      for (double x = 11.-0.5*length; x < 0.5*length-7.; x += 23.) {
        if (!visible({x,0,3},9)) continue;
        const Vec3 foot = center+model*Vec3(x,0.54,0);
        const int paint = scene.paint_at(foot.x(),foot.y());
        if (paint < 0 || scene.paints[static_cast<size_t>(paint)].kind != 1) continue;
        rod({x,0.54,0},{x,0.54,5.71},0.065,post);
        rod({x,0.54,0},{x,0.54,0.61},0.115,post*1.5);
        rod({x,0.54,5.38},{x,-0.42,5.93},0.058,post);
        box({x,-0.78,5.92},{0.39,0.98,0.153},post);
        box({x,-0.78,5.83},{0.33,0.94,0.062},Vec3(1.96,0.84,0.31)*(1.0-0.86*daylight_));
        if ((foot-origin).squaredNorm() < 42*42) lamps_.push_back(center+model*Vec3(x,-0.78,0));
      }
    }
  }
}

void Scenery::storefront(const SceneObject& o) {
  if (offset_.norm() > 105.0) return;
  const Vec3 r = o.half_extents;
  const Vec3 neon = o.id % 3 == 0 ? Vec3(1.15,0.158,0.029) :
                    (o.id % 3 == 1 ? Vec3(0.18,0.51,0.82) : Vec3(1.02,0.68,0.31));
  for (double s : {-1., 1.}) {
    box({s*(r.x()+0.46),0,3.36}, {0.99,2*r.y(),0.211}, glass);
    box({0,s*(r.y()+0.46),3.36}, {2*r.x(),0.99,0.211}, glass);
    box({s*(r.x()+0.969),0,3.37}, {0.021,1.89*r.y(),0.041}, neon);
    box({0,s*(r.y()+0.969),3.37}, {1.89*r.x(),0.021,0.041}, neon);
    for (double x = -r.x()+0.18; x < r.x(); x += 4.8)
      box({x,s*r.y(),1.61}, {0.28,0.5,3.24}, steel*0.43);
    for (double y = -r.y()+0.18; y < r.y(); y += 4.8)
      box({s*r.x(),y,1.61}, {0.5,0.28,3.24}, steel*0.43);
  }
}

void Scenery::crops(const SceneObject& o) {
  const bool corn = o.group == "farm/corn/rows", weed = o.kind == "weed";
  const double length = o.half_extents.x()*2, height = o.half_extents.z()*2;
  const int count = std::max(1, static_cast<int>(length / (corn ? 0.234 : 0.162)));
  const double pitch = length / count;
  const Vec3 leaf = (corn ? Vec3(0.117,0.264,0.026) : Vec3(0.073,0.206,0.037))
                      .cwiseProduct(sky_+direct_*0.48);
  const Vec3 straw = Vec3(0.63,0.42,0.082).cwiseProduct(sky_+direct_);
  const uint64_t seed = static_cast<uint64_t>(o.id) * 100003;
  for (int i = 0; i < count; ++i) {
    Rng rng(seed + static_cast<uint64_t>(i));
    const double x = (i+0.5)*pitch - length*0.5;
    const double y = rng.uniform(-0.035,0.035);
    const double h = height * rng.uniform(0.89,1.064);
    const Vec3 root(x, y, 0);
    if (!visible({x,y,h*0.5}, h*0.7+0.12)) continue;
    const double distance = camera_point(root).norm();
    const Vec3 green = leaf * (rng.uniform(0.68,1.14) + 0.22*value_noise(seed, 0.4*x, 0));
    const double spread = weed ? 0.08 : corn ? 0.36 : 0.219;
    // Distant rows need a broken, sunlit top and shaded sides. Keep the
    // same plant centres at every scale and preserve gaps in each row.
    if (distance > (corn ? 16. : 10.)) {
      const double r = pitch*0.64;
      const Vec3 middle(x,y,h*0.83);
      const Vec3 start(x-r,y,h*0.76), end(x+r,y,h*0.76);
      quad({x-0.014,y,0}, {x+0.014,y,0}, {x+0.011,y,h*0.81}, {x-0.011,y,h*0.81}, green*0.53);
      triangle({x,y,h*0.18},start,end,green*0.44);
      for (double s : {-1.,1.}) {
        const Vec3 edge(0,spread*s*rng.uniform(0.65,1.1),-0.21*h);
        quad(start,end,end+edge,start+edge,green*0.82);
        triangle(start+edge, end+edge, middle+Vec3(0,0,h*0.17), green*1.32);
      }
      if (corn && distance < 70)
        triangle({x-0.02,y,h*0.81},{x+0.02,y,h*0.81},{x,y,h*1.04},straw);
      continue;
    }
    const double tilt = rng.uniform(-0.055,0.055);
    const Vec3 stem(tilt, y, h);
    const Vec3 shaft = green*0.71 + straw*0.072;
    rod(root, root+stem, corn ? 0.015 : 0.009, shaft, 5);
    if (corn) {
      rod(root+stem*0.92, root+stem*1.044, 0.006, straw, 3);
      for (double s : {-1.,1.}) {
        triangle(root+stem*0.93, root+stem*0.99, root+stem + Vec3(0.055*s,0,0.044), straw);
        rod(root+Vec3(0.057*s,0.038*s,0.),root+stem*0.078,0.009,shaft*0.74,4);
      }
    }
    if (corn && distance < 5.0) {
      for (int k = 1; k <= 4; ++k) {
        const Vec3 joint = root+stem*(0.071*k);
        rod(joint,joint+Vec3(0,0,0.012),0.018,shaft*0.54,5);
      }
    }
    const int leaves = corn ? 12 : 8;
    const double phase = rng.uniform(0,2*kPi);
    for (int j = 0; j < leaves; ++j) {
      const double u = (0.55+j) / leaves, azimuth = phase + j * 2.67;
      const Vec3 direction(std::cos(azimuth),std::sin(azimuth),0);
      const Vec3 cross(-direction.y(),direction.x(),0);
      const Vec3 start = root + stem*(0.052 + u*0.814);
      const double reach = spread*rng.uniform(0.81,1.39)*(corn && u < 0.25 ? 0.55 : 1.0);
      const double rise = reach * (corn ? 1.03 : 0.73), droop = rise * rng.uniform(0.56,1.21);
      const double w = weed ? 0.025 : corn ? 0.05 : 0.084;
      Vec3 last = start, edge = cross*0.004;
      const Vec3 color = (green + straw * (j == 0 && corn ? 0.48 : 0.0))
                       * ((0.47+0.73*u) * rng.uniform(0.75,1.26));
      const int segments = distance < 5.0 ? 5 : 2;
      for (int k = 1; k <= segments; ++k) {
        const double t = static_cast<double>(k)/segments;
        const Vec3 p = start + direction*(reach*t) + Vec3(0,0,rise*(1.45*t-0.55*t*t)-droop*t*t*t);
        const Vec3 span = (cross + Vec3(0,0,0.53*t)) * (w*std::sin(t*kPi));
        quad(last-edge, last+edge, p+span, p-span, color*(1.21-0.52*t));
        if (corn && distance < 3.6) {
          const Vec3 ridge = Vec3(0,0,0.001);
          quad(last+ridge-cross*0.002, last+ridge+cross*0.002, p+ridge+cross*0.002,
               p+ridge-cross*0.002, color*1.5);
        }
        last = p;
        edge = span;
      }
    }
  }
}

void Scenery::trunk(const SceneObject& o) {
  const double r = o.half_extents.x(), h = 2*o.half_extents.z();
  const Vec3 bark = Vec3(0.211,0.116,0.045).cwiseProduct(sky_+direct_*0.53);
  rod({0,0,-0.05}, {0,0,h+0.16}, r, bark, 9);
  if (offset_.norm() > 25) return;
  Rng rng(10223+static_cast<uint64_t>(o.id));
  for (int j = 0; j < 5; ++j) {
    const double t = 2*kPi*j/5;
    rod({0,0,0.28},{2*r*std::cos(t),2*r*std::sin(t),-0.02},r*0.48,bark*0.69);
  }
  if (o.name == "tree_trunk") return;
  for (int i = 0; i < 460; ++i) {
    const Vec3 p(rng.uniform(-1.8,1.8),rng.uniform(-0.97,0.97),0);
    const Vec3 tip = p+Vec3(rng.uniform(-0.064,0.064),rng.uniform(-0.052,0.052),rng.uniform(0.052,0.23));
    const Vec3 blade(rng.uniform(-0.018,0.018),0.012,0);
    triangle(p-blade,p+blade,tip,Vec3(0.092,0.131,0.015)*rng.uniform(0.24,1.35));
  }
}

void Scenery::crown(const SceneObject& o) {
  const bool orchard = o.kind == "canopy";
  const Vec3 r = o.half_extents;
  const double distance = offset_.norm();
  const bool close = distance < (orchard ? 18.0 : 28.0);
  const Vec3 bark = Vec3(0.132,0.071,0.032).cwiseProduct(sky_+direct_*0.45);
  const Vec3 leaf = (orchard ? Vec3(0.145,0.305,0.033) : Vec3(0.087,0.237,0.049));
  Rng rng(static_cast<uint64_t>(o.id) + 5324);
  rod({0,0,-0.11},{0,0,r.z()*1.16},orchard ? 0.082 : 0.134,bark);
  // Lobes around a central leader, then sprays of leaves on nearby trees.
  const int lobes = close ? 26 : 20;
  for (int i = 0; i < lobes; ++i) {
    const double a = 2.4*i + o.id*0.318, z = ((i*7)%13) / 6.0 - 1.0;
    const double d = std::sqrt(1.0-z*z) * rng.uniform(0.46,0.78);
    const Vec3 center = r.cwiseProduct(Vec3(std::cos(a)*d,std::sin(a)*d,1+z*0.57));
    const Vec3 size = r * rng.uniform(0.36,0.57);
    const double tone = rng.uniform(0.72,1.32) * (0.8+0.32*z);
    if (close && i < 10)
      rod({0,0,r.z()*0.075},center,orchard ? 0.033 : 0.058,bark,4);
    const Vec3 dz(0,0,size.z());
    for (int k = 0; k < 7; ++k) {
      const double t = k*(2*kPi/7);
      const Vec3 u(std::cos(t),std::sin(t),0);
      const Vec3 v(std::cos(t+2*kPi/7),std::sin(t+2*kPi/7),0);
      const Vec3 left = center+size.cwiseProduct(u), right = center+size.cwiseProduct(v);
      const double light = clamp(0.47+0.48*u.dot(local_sun_)+0.19*z,0.03,1.0);
      const Vec3 shade = leaf.cwiseProduct(sky_ + direct_*light) * tone;
      triangle(left,right,center+dz,shade*1.13);
      triangle(left,right,center-dz,shade*0.42);
      if (distance > 78.0) continue;
      Rng detail(8713*static_cast<uint64_t>(i+1) + static_cast<uint64_t>(k));
      for (int j = 0; j < (close ? 14 : 4); ++j) {
        const Vec3 p = left + (right-left)*detail.uniform() + dz*detail.uniform(-0.66,0.63);
        const Vec3 tip = p + u*detail.uniform(0.064,0.198) + dz*detail.uniform(-0.28,0.35);
        const Vec3 width = (v-u)*0.085 + dz*0.096;
        const Vec3 green = shade*detail.uniform(0.45,1.54);
        triangle(p-width,p+width,tip,green);
        if (orchard && j == 1 && i % 3 == 0) {
          const Vec3 fruit = Vec3(0.69,0.035,0.006) * (0.29+0.64*light);
          rod(p-Vec3(0,0,0.071),p,0.043,fruit,6);
        }
      }
    }
  }
}

void Scenery::roof(const SceneObject& o) {
  const Vec3 r = o.half_extents;
  const bool barn = o.name == "barn", shed = o.name == "machine_shed";
  const double h = r.z()*2, peak = h + (barn ? 3.45 : 2.7);
  const Vec3 metal = Vec3(0.068,0.096,0.124).cwiseProduct(sky_+direct_*0.72);
  const Vec3 trim = Vec3(0.84,0.79,0.65).cwiseProduct(sky_ + direct_*0.42);
  const Vec3 siding = o.color.cwiseProduct(sky_ + direct_*0.63);
  for (double s : {-1.,1.}) {
    const double x = s*r.x(), y = s*(r.y()+0.5);
    triangle({x,-r.y(),h},{x,r.y(),h},{x,0,peak},siding*0.8);
    const double w = r.x()+0.56;
    const Vec3 sheet = metal*(0.91 + s*local_sun_.y()*0.42);
    quad({-w,0,peak},{w,0,peak},{w,y,h-0.15},{-w,y,h-0.15},sheet);
    for (double t = -w; t <= w; t += 0.66)
      rod({t,0,peak},{t,y,h-0.15},0.032,sheet*1.68,4);
    box({0,y,h-0.2},{2*w,0.12,0.22},trim);
    for (double side : {-1.,1.}) {
      rod({side*w,0,peak},{side*w,y,h-0.15},0.13,trim,4);
      box({x,side*r.y(),h*0.5},{0.29,0.29,h},trim);
    }
    if (barn) {
      const Vec3 red(0.26,0.039,0.02);
      box({x,0,3.1},{0.19,6.8,6.2},red);
      box({x,0,6.36},{0.32,7.4,0.28},trim);
      for (double side : {-1.,1.}) {
        box({x,side*3.31,3.1},{0.31,0.22,6.2},trim);
        for (double z : {0.16,6.08})
          rod({x+s*0.152,0,z},{x+s*0.152,side*3.3,6.24-z},0.102,trim,4);
      }
      box({x,0,3.1},{0.31,0.13,6.2},trim);
      box({x,0,h+0.51},{0.15,1.6,1.0},glass);
    }
    if (shed) {
      for (int i = -2; i <= 2; ++i) box({x,6.2*i,2.37},{0.34,0.31,4.74},trim);
    }
  }
  box({0,0,peak},{r.x()*2+1.3,0.35,0.14},metal*1.28);
  if (!barn && !shed) box({2.1,1.3,peak-0.51},{1,1,2.86},{0.271,0.089,0.051});
}

void Scenery::silo(const SceneObject& o) {
  const double r = o.half_extents.x(), h = o.half_extents.z()*2;
  const Vec3 metal = o.color.cwiseProduct(sky_+direct_*0.49);
  constexpr int sides = 40;
  for (int i = 0; i < sides; ++i) {
    const double t = i*2*kPi/sides, dt = 2*kPi/sides;
    const Vec3 a(std::cos(t)*r,std::sin(t)*r,0), b(std::cos(t+dt)*r,std::sin(t+dt)*r,0);
    const Vec3 z(0,0,h);
    const double shine = std::pow(std::abs(std::sin(2.0*t+0.7)),12.0);
    const Vec3 sheet = metal*(0.64+0.38*local_sun_.dot(a/r)+0.22*shine);
    quad(a,b,b+z,a+z,sheet);
    for (double level = 0.16; level < h; level += 0.26) {
      const Vec3 dz(0,0,level), lip(0,0,0.042);
      const Vec3 f = a*1.003+dz, g = b*1.003+dz;
      quad(f,g,g+lip,f+lip,sheet*0.62);
    }
    triangle(a*1.05+z,b*1.05+z,{0,0,h+1.86},sheet*0.63);
    if (i%2 == 0) rod(a*1.05+z,{0,0,h+1.86},0.034,metal,4);
    if (i%4 == 0) rod(a,a+z,0.065,metal*0.67,4);
  }
  rod({0,0,h+1.72},{0,0,h+2.03},0.53,steel,12);
  for (double s : {-1.,1.}) rod({-r-0.19,0.34*s,0},{-r-0.19,0.34*s,h+0.42},0.048,steel);
  for (double z = 0.23; z < h; z += 0.36)
    rod({-r-0.19,-0.34,z},{-r-0.19,0.34,z},0.041,steel,4);
}

void Scenery::machinery(const SceneObject& o) {
  if (o.name == "tractor_cab") return;
  const bool tractor = o.name == "tractor_body";
  const Vec3 paint = o.color.cwiseProduct(sky_ + direct_*0.75);
  const double base = tractor ? 0.6 : 0.4;
  box({0,0,0.45}, {tractor ? 4.1 : 5.9,1.1,0.66}, rubber*2.0);
  for (double s : {-1.,1.}) {
    wheel({-1.19,1.026*s,1.06-base},1.06,0.62,true);
    wheel({1.39,0.94*s,0.719-base},0.719,0.45,true);
  }
  if (!tractor) {
    rod({-2.85,0,1.61},{2.85,0,1.61},1.23,paint,16);
    for (double x : {-1.8,1.8}) rod({x,0,1.61},{x+0.16,0,1.61},1.264,steel,16);
    return;
  }
  box({0.91,0,1.11}, {2.45,1.25,1.19},paint);
  box({2.148,0,1.11}, {0.068,1.06,0.84},rubber);
  for (int i = 0; i < 7; ++i) box({2.185,0,0.79+0.097*i},{0.032,1.01,0.026},steel);
  box({-0.88,0,1.45}, {1.83,1.73,1.02},paint);
  box({-0.88,0,2.499}, {1.72,1.594,1.31},glass);
  box({-0.88,0,3.215}, {2.07,1.978,0.193},paint);
  for (double s : {-1.,1.}) {
    box({-1.17,s*1.1,1.622}, {1.92,0.78,0.113},paint);
    box({2.188,s*0.42,1.489}, {0.108,0.237,0.191},headlight);
    for (double x : {-1.73,-0.033})
      box({x,s*0.794,2.486}, {0.091,0.08,1.39},rubber);
  }
  rod({0.47,0.426,1.64},{0.47,0.426,3.13},0.084,rubber);
  rod({-1.39,0.582,3.27},{-1.39,0.582,3.51},0.104,{1.65,0.35,0.015});
}

}  // namespace aerosim
