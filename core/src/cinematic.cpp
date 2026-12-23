#include "cinematic.hpp"

#include <algorithm>
#include <cmath>

namespace aerosim {
namespace {

double sat(double x) { return std::clamp(x, 0.0, 1.0); }
double smooth(double a, double b, double v) {
  const double t = sat((v - a) / (b - a));
  return t * t * (3.0 - 2.0 * t);
}
Vec3 mix(const Vec3& a, const Vec3& b, double t) { return a + (b - a) * t; }
double repeat(double x, double period) { return std::abs(x - period * std::round(x / period)); }
// A band with a pixel-wide edge, fading out as it becomes subpixel.
double band(double d, double width, double px) {
  return sat(0.5 + (width - std::abs(d)) / px) * sat(2.0 * width / px);
}
double grain(const Vec3& p, double px) {
  const double x = p.x() + 0.64 * p.z(), y = p.y() - 0.75 * p.z();
  return 0.24 * value_noise(42, x * 1.3, y * 1.3)
       + 0.25 * value_noise(34, x * 13, y * 13) * sat(0.06 / px)
       + 0.38 * value_noise(37, x * 95, y * 95) * sat(0.017 / px);
}
const Vec3 ember(1.0, 0.048, 0.008), ice(0.42, 0.71, 1.0);

Vec3 gate(const SceneObject& o, const Vec3& p, double px) {
  // Extruded rails in gate-local coordinates. Preserve the actual aperture,
  // frame colour and axes, including on tilted and inverted gates.
  const Vec3& half = o.half_extents;
  const bool upright = half.z() > half.y();
  const double along = upright ? p.z() : p.y();
  const double r = upright ? half.y() : half.z();
  const double across = upright ? p.y() : p.z();
  const double edge = r - std::abs(across);
  const double joint = band(repeat(along, 0.48), 0.012, px);
  const double led = band(edge - r * 0.27, std::min(0.024, r * 0.19), px);
  const double frame = smooth(0.0, 0.12 * r + px, edge);
  const double diagonal = band(repeat(along + across * 0.72, 0.18), 0.045, px);
  Vec3 paint = (0.16 + 0.23 * frame + 0.11 * diagonal) * o.color;
  if (std::abs(p.x()) < half.x() - 1e-5) paint *= 0.36;
  Vec3 c = mix(Vec3(0.013, 0.017, 0.024), paint, frame * (1.0 - 0.72 * joint));
  c += led * (o.color * 2.9 + Vec3(0.65, 0.27, 0.11));
  if (!upright && p.z() < r - 0.005 && o.name.ends_with("/top")) {
    // Hazard stripes on the upper rail.
    const double banding = band(repeat(along - across * 0.8, 0.14), 0.031, px);
    c *= 1.0 - 0.82 * banding * band(across, r * 0.35, px);
  }
  return c;
}

Vec3 wall(const SceneObject& o, const Vec3& p, double px) {
  const double u = o.half_extents.x() > o.half_extents.y() ? p.x() : p.y();
  const double v = o.half_extents.z() - p.z();
  const double bay = repeat(u, 6.0);
  const double rib = band(bay, 0.13, px);
  const double groove = band(repeat(u, 0.28), 0.03, px);
  const double seam = band(repeat(v, 2.5), 0.035, px);
  const double led = band(v - 0.28, 0.046, px) + band(v - 6.8, 0.035, px);
  const double window = smooth(2.24, 2.3, v) * (1.0 - smooth(3.15, 3.21, v));
  const double lamp = band(bay, 0.048, px) * smooth(1.9, 2.0, v) * (1.0 - smooth(6.7, 6.8, v));
  Vec3 steel(0.044, 0.069, 0.106);
  steel *= (1.0 - groove * 0.42 - seam * 0.34) * (1.0 - rib * 0.75);
  steel *= 0.52 + 0.76 * sat(v / 9.0);
  steel = mix(steel, Vec3(0.012, 0.018, 0.032), window);
  return steel + ice * lamp * 1.6 + ember * (led * 1.7 + 0.19 * std::exp(-std::abs(v - 0.28) * 3.4));
}

Vec3 facade(const SceneObject& o, const Vec3& p, const Vec3& base, double px, double daylight) {
  const double u = std::abs(p.x()) > o.half_extents.x() - 1e-4 ? p.y() : p.x();
  const double v = o.half_extents.z() - p.z();
  const int style = o.id % 4;
  const double pitch = 1.38 + (o.id % 5) * 0.22;
  const double col = repeat(u, pitch), row = repeat(v, 3.38);
  const double mullion = band(col, style == 0 ? 0.24 : 0.057, px);
  const double sill = band(row, style == 1 ? 0.085 : 0.43, px);
  const double lit = value_noise(27 + static_cast<uint64_t>(o.id), std::floor(u/pitch), std::floor(v/3.38));
  const double glow = smooth(0.61, 0.72, lit);
  const Vec3 tint = style == 2 ? Vec3(0.019,0.055,0.073) : Vec3(0.019,0.033,0.062);
  const Vec3 lamp = o.id % 3 == 0 ? Vec3(1.0,0.48,0.18) : Vec3(0.91,0.72,0.51);
  const Vec3 glass = tint * (0.21 + daylight * 1.38 + 0.035*v + 0.29*lit)
                   + lamp * glow * (0.91 - 0.84*daylight) * (0.65 + 0.22*row);
  const Vec3 masonry = style == 0 ? Vec3(0.102,0.058,0.049)*(0.41+daylight) : Vec3(base*0.49);
  Vec3 c = mix(glass, masonry, std::max(sill,mullion));
  c *= 1.0 - band(row - 0.47, 0.067, px) * 0.66;
  c *= 1.0 - band(repeat(u, pitch*4), 0.072, px)*0.52;
  if (style == 0 && std::max(sill, mullion) > 0.5) {
    const double brick = std::min(repeat(v,0.126),repeat(u + std::floor(v/0.126)*0.139,0.278));
    c *= 1.0 - band(brick,0.008,px)*0.52;
  }
  if (v < 3.26) {
    const double bay = repeat(u,4.8);
    const double door = band(bay,0.81,px);
    const double frame = std::max(band(repeat(u,0.8),0.032,px),band(v-2.42,0.047,px));
    const double luminous = 0.078+0.58*std::max(0.0,lit) + 0.19*std::max(0.0,1.0-daylight);
    const double blinds = band(repeat(v,0.139),0.012,px);
    const double lower = smooth(0.41,1.68,v);
    c = tint*0.49 + lamp*(luminous*lower*(1.0-0.63*door)*(0.82-0.55*blinds));
    c = mix(c,Vec3(0.013,0.019,0.031),frame);
    if (v < 0.22 || v > 3.1) c = masonry * 0.27;
    if (v < 1.31 && v > 0.76) c += Vec3(0.17,0.135,0.083)*band(bay-0.097,0.017,px);
  }
  if (o.id % 3 == 0) c += ember * band(v - 2.0 * o.half_extents.z() + 0.42, 0.08, px);
  return mix(c, base, smooth(0.52, 2.8, px));
}

Vec3 vehicle(const SceneObject& o, const Vec3& p, const Vec3& base, double px) {
  const Vec3& r = o.half_extents;
  const double side = std::abs(p.y());
  if (r.z() < 0.32) {  // glazing and pillars
    if (std::abs(p.z()) < r.z() - 0.032 && side < r.y() - 0.05)
      return Vec3(0.009, 0.018, 0.035) + ice * (0.033 - p.z() * 0.18);
    return base * 0.57;
  }
  if (std::abs(p.x()) > r.x() - 0.001) {
    const double lens = band(side - 0.72 * r.y(), 0.21, px) * band(p.z() + 0.15, 0.063, px);
    if (p.z() > 0.21) return base * 0.25;
    if (p.x() < 0 && side < r.y() * 0.54 && std::abs(p.z() + 0.15) < 0.019) return ember * 0.96;
    if (lens > 0) return base + lens * (p.x() < 0 ? ember * 2.5 : ice * 2.0);
    if (side < 0.26 && std::abs(p.z()) < 0.07) return Vec3(0.6, 0.61, 0.55);
  }
  return base * (1.0 - band(p.z() - 0.18, 0.025, px) * 0.75);
}

}  // namespace

Cinematic::Cinematic(const Scene& scene, const Weather& weather, double focal_length, const CameraSpec& spec,
                     const Vec3& origin, const Quat& camera)
    : scenery_(scene, origin, camera, spec, focal_length, weather), scene_(scene), weather_(weather), origin_(origin), sun_(weather.sun_direction()), focal_(focal_length), max_depth_(spec.max_depth) {
  daylight_ = smooth(-0.35, 0.34, -sun_.z());
  twilight_ = (1.0 - smooth(0.04, 0.48, std::abs(sun_.z()))) * (1.0 - 0.76 * weather.cloud_cover);
  clarity_ = 1.0 - 0.82 * sat(weather.cloud_cover);
  horizon_ = mix(Vec3(0.043, 0.085, 0.15), Vec3(0.32, 0.49, 0.69), daylight_);
  zenith_ = mix(Vec3(0.004, 0.012, 0.032), Vec3(0.03, 0.13, 0.34), daylight_);
  sunlight_ = mix(Vec3(1.0, 0.86, 0.66), Vec3(1.0, 0.29, 0.064), twilight_);
}

Vec3 Cinematic::sky(const Vec3& dir) const {
  if (weather_.indoor) return Vec3(0.013, 0.022, 0.036);
  const double el = sat(-dir.z()), align = sat(dir.dot(sun_));
  const double glow = std::pow(align, 8.0);
  const double sunset = twilight_ * (0.21 + 0.79 * glow);
  Vec3 clear = mix(horizon_, zenith_, 1.0 - std::exp(-4.5 * el));
  clear *= 1.0 - 0.69 * twilight_;
  clear += Vec3(1.0, 0.125, 0.008) * (sunset * 1.45 * std::exp(-6.5 * el));
  const double layer = 2.9 / (0.078 + el);
  const double n = fbm(864, dir.x() * layer, dir.y() * layer, 7);
  const double cover = smooth(-0.29, 0.19, n + weather_.cloud_cover * 0.44 + twilight_ * 0.17);
  const Vec3 shade = mix(Vec3(0.017, 0.033, 0.064), Vec3(0.59, 0.67, 0.81), daylight_ * std::pow(1.0 - twilight_, 2.0));
  const Vec3 cloud = shade * (0.82 - 0.77 * n)
                   + Vec3(0.82, 0.17, 0.045) * sunset * sat(0.25 - n) * std::exp(-el * 2.5);
  Vec3 c = mix(clear, cloud, cover * smooth(0.0, 0.17, el));
  const double sun = clarity_ * (1.0 - 0.91 * cover);
  // No shafts of light below the horizon where the terrain stops.
  c += sunlight_ * sun * smooth(0, 0.04, el) *
       (0.41 * glow + 2.6 * std::pow(align, 360.0) + 22.0 * std::pow(align, 14000.0));
  return c;
}

Vec3 Cinematic::reflection(const RayHit& h, const Vec3& dir, double roughness) const {
  Vec3 ray(dir.x(), dir.y(), -dir.z());
  ray.z() -= roughness * value_noise(38, h.point.x() * 12, h.point.y() * 12);
  ray.z() = std::min(-0.001, ray.z());
  ray.normalize();
  RayHit r;
  if (!scene_.raycast(h.point - Vec3(0, 0, 0.002), ray, 115.0, r))
    return weather_.indoor ? Vec3(0.02, 0.03, 0.05) : horizon_;
  if (r.object < 0) return Vec3(0.02, 0.025, 0.04);
  const SceneObject& o = scene_.objects[static_cast<size_t>(r.object)];
  if (o.kind == "gate_bar") return 0.77 * o.color;
  if (o.name == "tree_crown") {
    const Vec3 a = (r.point - o.center).cwiseQuotient(o.half_extents);
    const Vec3 b = ray.cwiseQuotient(o.half_extents).normalized();
    const double r2 = a.squaredNorm() - std::pow(a.dot(b), 2.0);
    return mix(o.color * 0.11, horizon_ * 0.42, smooth(0.75, 1.04, r2));
  }
  if (o.kind == "vehicle" || o.kind == "ego") {
    const Vec3 local = o.rot_t * (r.point - o.center);
    return vehicle(o, local, o.color * 0.08, 0.025);
  }
  if (o.emissive > 0.0) return o.color * std::min(o.emissive, 2.0);
  if (o.group.starts_with("buildings/"))
    return facade(o, o.rot_t * (r.point - o.center), 0.25 * o.color, 0.1, daylight_);
  return o.color * 0.11;
}

Vec3 Cinematic::interior(const RayHit& h, const Vec3& dir, double px) const {
  const double x = h.point.x(), y = h.point.y();
  if (h.object < 0) {
    const double seam = band(std::min(repeat(x, 3.0), repeat(y, 3.0)), 0.016, px);
    const double fleck = grain(h.point, px);
    const double light = 0.5 + 0.5 * std::cos(x * 0.78) * std::cos(y * 0.52);
    Vec3 color = Vec3(0.028, 0.047, 0.076) * ((0.65 + light + fleck) * (1.0 - 0.8 * seam));
    const double marks = band(repeat(y, 9.0), 0.043, px) * band(repeat(x, 2.0), 0.54, px);
    color += Vec3(0.14, 0.18, 0.21) * marks;
    const double gloss = (0.075 + 0.22 * std::pow(1.0 - dir.z(), 3.0)) * (1.0 + fleck);
    return color + gloss * reflection(h, dir, 0.017);
  }
  const SceneObject& o = scene_.objects[static_cast<size_t>(h.object)];
  const Vec3 p = o.rot_t * (h.point - o.center);
  if (o.kind == "gate_bar") return gate(o, p, px);
  if (o.kind == "light") {
    if (o.group == "arena/lights") {
      const double grille = band(repeat(p.x(), 0.22), 0.014, px);
      return ice * (2.6 - 1.9 * grille);
    }
    return o.color * (1.0 + o.emissive);
  }
  if (o.name.starts_with("wall_")) return wall(o, p, px);
  if (o.name == "ceiling") {
    const double rib = band(repeat(y, 1.7), 0.09, px), tube = band(repeat(y, 8.5), 0.019, px);
    return Vec3(0.018, 0.027, 0.046) * (1.0 - 0.78 * rib + grain(h.point, px)) + ice * (tube * 0.61);
  }
  if (o.name.starts_with("truss_")) {
    const double beam = band(std::abs(p.z()) - 0.228, 0.018, px);
    const double brace = band(repeat(p.y() + p.z(), 0.5), 0.046, px);
    return Vec3(0.007, 0.011, 0.018) + ice * (0.08 * brace + 0.19 * beam);
  }
  if (o.name == "start_pad" || o.name == "landing_pad") {
    const double r = std::hypot(p.x(), p.y());
    const double trim = band(r - 1.32, 0.018, px) + band(r - 1.05, 0.046, px);
    return Vec3(0.036, 0.044, 0.061) + trim * ember + ice * 0.5 * band(r - 1.22, 0.013, px);
  }
  if (o.group == "arena/distractors") return o.color * (0.48 + 0.14 * grain(h.point, px));
  if (o.group == "arena/obstacles" || o.kind == "post") {
    const double stripe = band(repeat(p.z() + p.y() + p.x(), 0.48), 0.105, px);
    return Vec3(0.025, 0.033, 0.043) + ember * stripe * (0.11 + 0.46 * band(repeat(p.z(), 3.0), 0.43, px));
  }
  return o.color * (0.38 + 0.22 * std::abs(h.normal.z()));
}

Vec3 Cinematic::exterior(const RayHit& h, const Vec3& dir, Vec3 base, double px) const {
  const Vec3& p = h.point;
  const double x = p.x(), y = p.y();
  const double fleck = grain(p, px);
  if (h.object == -4) {
    const double wave = fbm(21, x * 0.19, y * 0.062, 4) * (0.45 + 0.55 / (1.0 + px));
    const Vec3 reflected = Vec3(dir.x(), dir.y(), -std::abs(dir.z() + wave * 0.16)).normalized();
    const double fresnel = 0.11 + 0.67 * std::pow(1.0 - sat(dir.z()), 4.0);
    const Vec3 lake = Vec3(0.008, 0.066, 0.094) * (0.47 + daylight_ + wave);
    return mix(lake, sky(reflected), fresnel);
  }
  // Project real scene occluders onto pavement, crops and building faces.
  const double lambert = std::max(0.0, h.normal.dot(sun_));
  double direct = lambert * weather_.sun_intensity() * (1.0 + 2.4 * twilight_);
  if (direct > 0.001 && h.t < 400.0) {
    RayHit shadow;
    const bool detailed = scenery_.active() && h.t < 15.0;
    const auto& casters = detailed ? scenery_.background() : scene_;
    if (casters.raycast(p + 0.025 * h.normal, sun_, 125.0, shadow)) {
      direct = 0.0;
    } else if (detailed) {
      direct *= 1.0 - scenery_.shade(p - origin_);
    }
  }
  const Vec3 ambient = Vec3(0.37, 0.52, 0.79) * ((0.18 + 0.42 * daylight_) * (0.76 - 0.24 * h.normal.z()));
  const Vec3 light = ambient + sunlight_ * direct;
  if (h.object >= 0) {
    const SceneObject& o = scene_.objects[static_cast<size_t>(h.object)];
    const Vec3 local = o.rot_t * (p - o.center);
    if (o.kind == "gate_bar") return gate(o, local, px);
    if (o.kind == "signal_lamp") {
      const double lens = band(std::hypot(local.y(),local.z()),0.146,px);
      return base*(o.emissive*4.2*lens + 0.025);
    }
    if (o.emissive > 0.0) return base * (o.emissive + 0.38);
    Vec3 c = base.cwiseProduct(light);
    if (o.kind == "vehicle" || o.kind == "ego") return vehicle(o, local, c, px);
    if (o.name == "tree_crown" || o.kind == "canopy" || o.group == "airfield/trees") {
      const double leaves = fbm(123, 3.6 * x - p.z(), 3.1 * y + p.z(), 4);
      const double height = local.z() / o.half_extents.z();
      return c * (0.8 + 0.72 * leaves + fleck - 0.36 * height)
           + Vec3(0.21, 0.17, 0.035) * smooth(0.25, 0.7, leaves) * daylight_;
    }
    if (o.group == "farm/farmstead" && o.half_extents.z() > 1.0) {
      const double u = local.x() + local.y(), v = o.half_extents.z() - local.z();
      if (h.normal.z() < -0.7) {
        const double rib = band(repeat(local.x(), 0.55), 0.062, px);
        return Vec3(0.084, 0.116, 0.15) * (0.76 + rib * 0.51 + fleck * 0.18);
      }
      if (o.name == "machine_shed") {
        const double door = band(repeat(u, 6.2), 2.6, px);
        if (v < 4.6) return Vec3(0.026, 0.04, 0.056) + c * (0.6 - 0.38 * door);
      }
      if (v > o.half_extents.z()*2.0 - 0.35) return Vec3(0.69, 0.68, 0.54);
      if (std::abs(v - 3.8) < 0.72 && repeat(u, 3.0) < 1.1) return Vec3(0.034, 0.068, 0.12);
    }
    if (std::abs(h.normal.z()) < 0.1) {
      if (o.group.starts_with("buildings/") || o.group == "town/buildings" || o.group == "airfield/buildings")
        return facade(o, local, c, px, daylight_);
      if (o.group == "farm/farmstead") {
        const double u = local.x() + local.y();
        const double siding = band(repeat(u, 0.32), 0.03, px);
        return c * (0.85 - 0.33 * siding + fleck * 0.22);
      }
    }
    return c * (1.0 + 0.38 * fleck);
  }
  if (h.paint >= 0) {
    const int kind = scene_.paints[static_cast<size_t>(h.paint)].kind;
    Vec3 c = base.cwiseProduct(light) * (0.89 + fleck * 0.65);
    if (kind == 1) { // sidewalk expansion joints
      const double joint = std::min(repeat(x, 1.5), repeat(y, 1.5));
      c *= 0.81 - band(joint, 0.015, px) * 0.52;
      c *= 0.92 + 0.16*value_noise(77, std::floor(x/1.5), std::floor(y/1.5));
    }
    if (kind == 0) {
      const double rain = sat(weather_.precipitation);
      const double wet = 0.025 + rain * sat(0.54 + 0.28 * value_noise(19, x, y));
      const double grazing = std::pow(1.0 - dir.z(), 2.0);
      const double patch = value_noise(943,x*0.77,y*0.77);
      c *= 0.85 + 0.32*patch + 0.21*fleck;
      if (wet > 0.03) c = c*(1.0-wet*0.54) + reflection(h,dir,0.037)*(wet*grazing*0.52);
    }
    if (kind != 6 && scenery_.active()) c = scenery_.pavement(p, c, sat(weather_.precipitation));
    return c;
  }
  double albedo = 0.83 + fleck * 0.54;
  if (h.surface == Surface::Sand && scene_.terrain) {
    // Soften the band where the terrain grid meets the lake.
    const double delta = -p.z() - scene_.terrain->params().water_level;
    base = mix(Vec3(0.06, 0.13, 0.14), Vec3(0.46, 0.41, 0.24), smooth(0, 3.0, delta));
  }
  if (h.surface == Surface::Soil) {
    const double clod = fbm(91, x*27.0, y*32.0, 4);
    const double ridge = repeat(y + 0.014*value_noise(5, x*3.2, y*3.7), 0.76);
    const double gravel = smooth(0.43, 0.71, clod);
    albedo *= (0.75 + 0.58*clod + 0.52*gravel + 0.27*std::cos(ridge*8.27)) *
              (0.83 + 0.27*value_noise(33,x*2.8,y*5.2));
    base = Vec3(0.19,0.102,0.045);
  }
  if (h.surface == Surface::Field) {
    const double furrow = band(repeat(y + x * 0.06, 0.76), 0.12, px);
    albedo *= 0.93 - 0.32 * furrow + 0.08 * value_noise(77, x * 0.06, y * 0.6);
  }
  if (h.surface == Surface::Grass || h.surface == Surface::Forest) {
    albedo *= 0.68 + 0.36 * fbm(87, x / 32, y / 32, 4);
    if (h.surface == Surface::Grass && scenery_.active()) {
      const double blades = value_noise(61, x*44., y*46.);
      albedo *= (0.74 + 0.41*blades + 0.26*fbm(92, x*0.93, y*2.2, 3));
    }
    if (h.surface == Surface::Forest) albedo *= 0.8 + 0.46 * value_noise(71, x * 0.24, y * 0.24);
  }
  if (h.surface == Surface::Rock) albedo *= 0.84 + 0.51 * fbm(48, x * 0.14, y * 0.14, 5);
  return base.cwiseProduct(light) * albedo;
}

Vec3 Cinematic::color(size_t index, const RayHit& hit, const Vec3& dir, double forward, const Vec3& base) const {
  if (!scenery_.active()) return hit.object == -2 ? sky(dir) : shade(hit, dir, base);
  const auto& fragment = scenery_.pixel(index);
  const double distance = fragment.depth / forward;
  RayHit h = hit;
  Vec3 albedo = base;
  if (scenery_.replaces(hit.object)) {
    // Only trace through box geometry when the detailed model leaves an
    // opening. The primary hit remains untouched for depth and segmentation.
    if (distance > hit.t && scenery_.background().raycast(origin_, dir,
                                                         std::min(distance, max_depth_), h)) {
      if (h.object >= 0) albedo = scene_.objects[static_cast<size_t>(h.object)].color;
      else if (h.paint >= 0) albedo = scene_.paints[static_cast<size_t>(h.paint)].color;
      else albedo = scene_.terrain ? Terrain::surface_color(h.surface) : scene_.ground_color;
    } else {
      h.object = -2;
      h.t = max_depth_;
    }
  }
  if (distance < h.t) {
    const double fog = 1.0 - std::exp(-distance * (1.8 / std::max(10.0, weather_.visibility_m) + 0.000045));
    const double texture = grain(origin_ + dir*distance, std::max(0.0001, distance/focal_));
    const double shadow = scenery_.shade(dir * distance);
    const Vec3 color = fragment.color.cast<double>().cwiseProduct(Vec3::Ones() - shadow*Vec3(0.67,0.61,0.39));
    return mix(color * (1.0 + texture*0.23), horizon_*(0.55+0.45*fog), fog);
  }
  return h.object == -2 ? sky(dir) : shade(h, dir, albedo);
}

Vec3 Cinematic::shade(const RayHit& h, const Vec3& dir, const Vec3& base) const {
  const double px = std::max(0.0001, h.t / focal_);
  if (weather_.indoor) {
    const double fog = 1.0 - std::exp(-0.005 * h.t);
    return mix(interior(h, dir, px), Vec3(0.035, 0.058, 0.091), fog);
  }
  const double fog = 1.0 - std::exp(-h.t * (1.8 / std::max(10.0, weather_.visibility_m) + 0.000045));
  const double glow = std::pow(sat(dir.dot(sun_)), 9.0) * twilight_;
  const Vec3 haze = horizon_ * (0.55 + 0.45 * fog) + Vec3(0.28, 0.064, 0.011) * glow;
  if (h.object >= 0) {
    const SceneObject& o = scene_.objects[static_cast<size_t>(h.object)];
    if (o.name == "tree_crown" || o.kind == "canopy" || o.group == "airfield/trees") {
      // Mask gaps in the box proxy with a rounded, irregular crown. Only the
      // colour ray continues through a gap. Depth and labels retain the proxy.
      const Vec3 a = (h.point - o.center).cwiseQuotient(o.half_extents);
      const Vec3 b = dir.cwiseQuotient(o.half_extents);
      const Vec3 closest = a - b * (a.dot(b) / b.squaredNorm());
      const double r = closest.norm();
      const Vec3 uv = closest.cwiseProduct(o.half_extents);
      const double detail = fbm(static_cast<uint64_t>(o.id), uv.x() + 0.62 * uv.z(), uv.y() - 0.77 * uv.z(), 5);
      const double edge = 0.9 + 0.28 * detail + 0.1 * grain(uv, px);
      if (r > edge) {
        RayHit behind;
        if (!scene_.raycast(h.point + dir * 0.001, dir, max_depth_ - h.t, behind)) return sky(dir);
        behind.t += h.t;
        Vec3 color;
        if (behind.object >= 0) color = scene_.objects[static_cast<size_t>(behind.object)].color;
        else if (behind.paint >= 0) color = scene_.paints[static_cast<size_t>(behind.paint)].color;
        else color = Terrain::surface_color(behind.surface);
        const double m = 1.0 - std::exp(-behind.t * 2.0 / std::max(10.0, weather_.visibility_m));
        return mix(exterior(behind, dir, color, px), haze, m);
      }
      const double leaf = fbm(70, uv.x()*9 + uv.z()*4, uv.y()*9 - uv.z()*5, 3);
      const Vec3 n = closest - b.normalized() * std::sqrt(sat(1.0 - r*r));
      const double top = sat(0.42 - n.z() * 0.55 + n.dot(sun_) * 0.36 + leaf * 0.4);
      const Vec3 foliage = mix(Vec3(0.006,0.017,0.012),Vec3(0.19,0.32,0.051),top*top)
                          * (0.41 + 0.7*daylight_ + detail*0.32 + leaf*0.23);
      return mix(foliage, haze, fog);
    }
  }
  return mix(exterior(h, dir, base, px), haze, fog);
}

void Cinematic::finish(CameraImage& image) const {
  // Bloom from visible lamps, glazing and gate LEDs. Two small separable
  // convolutions on a quarter-resolution buffer avoid a full-size HDR target.
  constexpr int scale = 4;
  const int w = (image.width + scale - 1) / scale, h = (image.height + scale - 1) / scale;
  if (w == 0 || h == 0) return;
  using Color = Eigen::Vector3f;
  const auto index = [w](int x, int y) { return static_cast<size_t>(y * w + x); };
  std::vector<Color> glow(index(0, h), Color::Zero()), tmp(glow.size());
  for (int y = 0; y < image.height; ++y) {
    for (int x = 0; x < image.width; ++x) {
      const size_t i = static_cast<size_t>(y * image.width + x) * 3;
      const Color c(image.rgb[i], image.rgb[i + 1], image.rgb[i + 2]);
      const float bright = std::max(0.f, c.maxCoeff() - 209.f) / (46.f * scale * scale);
      glow[index(x / scale, y / scale)] += c * bright;
    }
  }
  // Soften stair steps at high-contrast edges without blurring flat areas.
  if (scenery_.active()) {
    const auto source = image.rgb;
    const size_t stride = static_cast<size_t>(image.width)*3;
    for (int y = 1; y+1 < image.height; ++y) for (int x = 1; x+1 < image.width; ++x) {
      const size_t i = static_cast<size_t>(y)*stride + static_cast<size_t>(x)*3;
      const auto luminance = [&source](size_t j) { return source[j]+2*source[j+1]+source[j+2]; };
      const int l = luminance(i-3), r = luminance(i+3), u = luminance(i-stride), d = luminance(i+stride);
      const int contrast = std::max({l,r,u,d,luminance(i)})-std::min({l,r,u,d,luminance(i)});
      if (contrast < 86) continue;
      const size_t axis = std::abs(l-r) < std::abs(u-d) ? 3 : stride;
      for (size_t j = i; j < i+3; ++j) {
        const int adjacent = source[j-3]+source[j+3]+source[j-stride]+source[j+stride];
        image.rgb[j] = static_cast<uint8_t>((10*source[j]+adjacent+source[j-axis]+source[j+axis]+8)/16);
      }
    }
  }
  const int radius = std::clamp(image.width / 180, 2, 12);
  for (int pass = 0; pass < 2; ++pass) {
    for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x) {
      Color c = Color::Zero();
      for (int d = -radius; d <= radius; ++d) {
        const int xx = pass == 0 ? std::clamp(x + d, 0, w - 1) : x;
        const int yy = pass == 1 ? std::clamp(y + d, 0, h - 1) : y;
        c += glow[index(xx, yy)] * static_cast<float>(1 + radius - std::abs(d));
      }
      tmp[index(x, y)] = c / static_cast<float>((1 + radius) * (1 + radius));
    }
    tmp.swap(glow);
  }
  for (int y = 0; y < image.height; ++y) for (int x = 0; x < image.width; ++x) {
    const double dx = (x + 0.5) / image.width - 0.5, dy = (y + 0.5) / image.height - 0.5;
    const double vignette = 1.0 - 0.56 * (dx * dx + dy * dy);
    const double gx = std::max(0.0, (x + 0.5) / scale - 0.5), gy = std::max(0.0, (y + 0.5) / scale - 0.5);
    const int i0 = static_cast<int>(gx), j0 = static_cast<int>(gy);
    const int i1 = std::min(i0 + 1, w - 1), j1 = std::min(j0 + 1, h - 1);
    const float a = static_cast<float>(gx - i0), b = static_cast<float>(gy - j0);
    const Color halo = (1 - b) * ((1 - a) * glow[index(i0, j0)] + a * glow[index(i1, j0)])
                     + b * ((1 - a) * glow[index(i0, j1)] + a * glow[index(i1, j1)]);
    const size_t i = static_cast<size_t>(y * image.width + x) * 3;
    for (size_t c = 0; c < 3; ++c) {
      const double rgb = image.rgb[i + c] + halo[static_cast<int>(c)] * (weather_.indoor ? 0.36 : 0.16);
      image.rgb[i + c] = static_cast<uint8_t>(std::min(255.0, rgb * vignette + 0.5));
    }
  }
}

}  // namespace aerosim
