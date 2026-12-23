#include "aerosim/scene.hpp"

#include "cinematic.hpp"

#include <algorithm>
#include <optional>
#include <cstdlib>
#include <limits>
#include <thread>
#include <set>

namespace aerosim {

int Scene::add_object(SceneObject o) {
  o.id = static_cast<int>(objects.size());
  o.update_cache();
  objects.push_back(std::move(o));
  return objects.back().id;
}

int Scene::add_box(const std::string& name, const std::string& group, const Vec3& center, const Vec3& size,
                   const Vec3& color, const BoxOptions& opt) {
  SceneObject o;
  o.name = name;
  o.group = group;
  o.kind = opt.kind;
  o.center = center;
  o.half_extents = 0.5 * size;
  o.q = quat_from_euler(0, 0, opt.yaw);
  o.color = color;
  o.emissive = opt.emissive;
  o.collidable = opt.collidable;
  return add_object(std::move(o));
}

int Scene::sphere_collision(const Vec3& c, double r) const {
  for (const auto& o : objects) {
    if (!o.collidable) continue;
    const Vec3 d = c - o.center;
    if (d.squaredNorm() > (o.bound_radius + r) * (o.bound_radius + r)) continue;
    const Vec3 l = o.rot_t * d;
    const Vec3 closest = l.cwiseMax(-o.half_extents).cwiseMin(o.half_extents);
    if ((l - closest).squaredNorm() <= r * r) return o.id;
  }
  return -1;
}

bool Scene::raycast(const Vec3& origin, const Vec3& dir, double max_t, RayHit& hit) const {
  double best = max_t;
  int best_id = -2;
  Vec3 best_n = Vec3::Zero();
  for (const auto& o : objects) {
    const Vec3 oc = o.center - origin;
    const double tc = oc.dot(dir);
    if (tc + o.bound_radius < 0.0) continue;
    if ((oc - tc * dir).squaredNorm() > o.bound_radius * o.bound_radius) continue;
    const Vec3 lo = o.rot_t * (origin - o.center);
    const Vec3 ld = o.rot_t * dir;
    double t0 = -std::numeric_limits<double>::infinity(), t1 = best;
    int axis = -1;
    double sign = 0.0;
    bool miss = false;
    for (int i = 0; i < 3 && !miss; ++i) {
      if (std::abs(ld[i]) < 1e-12) {
        if (std::abs(lo[i]) > o.half_extents[i]) miss = true;
        continue;
      }
      double ta = (-o.half_extents[i] - lo[i]) / ld[i];
      double tb = (o.half_extents[i] - lo[i]) / ld[i];
      double s = -1.0;
      if (ta > tb) { std::swap(ta, tb); s = 1.0; }
      if (ta > t0) { t0 = ta; axis = i; sign = s; }
      t1 = std::min(t1, tb);
      if (t0 > t1) miss = true;
    }
    if (miss || axis < 0 || t0 < 0.0 || t0 >= best) continue;
    best = t0;
    best_id = o.id;
    Vec3 n = Vec3::Zero();
    n[axis] = sign;
    best_n = o.q * n;
  }
  Surface surf = Surface::Grass;
  if (terrain) {
    TerrainHit th;
    if (terrain->raycast(origin, dir, best, th) && th.t < best) {
      best = th.t;
      best_id = th.surface == Surface::Forest && terrain->canopy(th.point.x(), th.point.y()) > 1.0 ? -3
                : th.surface == Surface::Water ? -4 : -1;
      best_n = th.normal;
      surf = th.surface;
    }
  } else if (has_ground && dir.z() > 1e-9) {
    const double tg = -origin.z() / dir.z();
    if (tg >= 0.0 && tg < best) {
      best = tg;
      best_id = -1;
      best_n = Vec3(0, 0, -1);
    }
  }
  if (best_id == -2) return false;
  hit.paint = -1;
  if (best_id == -1 && !paints.empty()) {
    const Vec3 pt = origin + best * dir;
    const int p = paint_at(pt.x(), pt.y());
    if (p >= 0) {
      hit.paint = p;
      best_id = paint_object_id(paints[static_cast<size_t>(p)].kind);
    }
  }
  hit.surface = surf;
  hit.t = best;
  hit.object = best_id;
  hit.normal = best_n;
  hit.point = origin + best * dir;
  return true;
}

void Scene::set_paint(std::vector<GroundPaint> paint, double cell) {
  paints = std::move(paint);
  paint_grid_.clear();
  paint_nx_ = paint_ny_ = 0;
  if (paints.empty()) return;
  paint_cell_ = std::max(0.5, cell);
  Eigen::Vector2d lo(1e18, 1e18), hi(-1e18, -1e18);
  for (auto& p : paints) {
    p.lo = Eigen::Vector2d(1e18, 1e18);
    p.hi = Eigen::Vector2d(-1e18, -1e18);
    for (const auto& v : p.poly) { p.lo = p.lo.cwiseMin(v); p.hi = p.hi.cwiseMax(v); }
    lo = lo.cwiseMin(p.lo);
    hi = hi.cwiseMax(p.hi);
  }
  paint_lo_ = lo;
  paint_nx_ = std::max(1, static_cast<int>(std::ceil((hi.x() - lo.x()) / paint_cell_)) + 1);
  paint_ny_ = std::max(1, static_cast<int>(std::ceil((hi.y() - lo.y()) / paint_cell_)) + 1);
  paint_grid_.assign(static_cast<size_t>(paint_nx_) * static_cast<size_t>(paint_ny_), {});
  for (int k = 0; k < static_cast<int>(paints.size()); ++k) {
    const auto& p = paints[static_cast<size_t>(k)];
    if (p.poly.size() < 3) continue;
    const int i0 = static_cast<int>((p.lo.x() - lo.x()) / paint_cell_), i1 = static_cast<int>((p.hi.x() - lo.x()) / paint_cell_);
    const int j0 = static_cast<int>((p.lo.y() - lo.y()) / paint_cell_), j1 = static_cast<int>((p.hi.y() - lo.y()) / paint_cell_);
    for (int i = i0; i <= i1; ++i)
      for (int j = j0; j <= j1; ++j) paint_grid_[static_cast<size_t>(i) * static_cast<size_t>(paint_ny_) + static_cast<size_t>(j)].push_back(k);
  }
}

int Scene::paint_at(double north, double east) const {
  if (paint_grid_.empty()) return -1;
  const int i = static_cast<int>(std::floor((north - paint_lo_.x()) / paint_cell_));
  const int j = static_cast<int>(std::floor((east - paint_lo_.y()) / paint_cell_));
  if (i < 0 || j < 0 || i >= paint_nx_ || j >= paint_ny_) return -1;
  int best = -1, best_layer = -1000000;
  for (int k : paint_grid_[static_cast<size_t>(i) * static_cast<size_t>(paint_ny_) + static_cast<size_t>(j)]) {
    const auto& p = paints[static_cast<size_t>(k)];
    if (p.layer < best_layer || (p.layer == best_layer && k < best)) continue;
    if (north < p.lo.x() || north > p.hi.x() || east < p.lo.y() || east > p.hi.y()) continue;
    bool in = false;                                   // even-odd rule
    const size_t n = p.poly.size();
    for (size_t a = 0, b = n - 1; a < n; b = a++) {
      const auto& va = p.poly[a];
      const auto& vb = p.poly[b];
      if ((va.y() > east) != (vb.y() > east) &&
          north < (vb.x() - va.x()) * (east - va.y()) / (vb.y() - va.y()) + va.x())
        in = !in;
    }
    if (in) { best = k; best_layer = p.layer; }
  }
  return best;
}

std::vector<std::string> Scene::groups() const {
  std::set<std::string> g;
  for (const auto& o : objects) g.insert(o.group);
  return {g.begin(), g.end()};
}

void render_camera(const Scene& scene, const Weather& weather, const Vec3& body_pos, const Quat& body_q,
                   const CameraSpec& cam, CameraImage& out) {
  out.width = cam.width;
  out.height = cam.height;
  const size_t n = static_cast<size_t>(cam.width) * static_cast<size_t>(cam.height);
  out.rgb.assign(n * 3, 0);
  out.depth.assign(n, static_cast<float>(cam.max_depth));
  out.object_id.assign(n, -2);
  const Quat cq = body_q * quat_from_euler(0.0, deg2rad(cam.uptilt_deg), 0.0);
  const Vec3 origin = body_pos + body_q * cam.mount_position;
  const double f = 0.5 * cam.width / std::tan(0.5 * deg2rad(cam.hfov_deg));
  const double cx = 0.5 * cam.width, cy = 0.5 * cam.height;

  std::optional<Cinematic> lighting;
  if (cam.cinematic) lighting.emplace(scene, weather, f, cam, origin, cq);
  const bool indoor = weather.indoor;
  const Vec3 sun = indoor ? Vec3(0.2, 0.3, -1.0).normalized() : weather.sun_direction();
  const double sun_i = indoor ? 0.55 : weather.sun_intensity();
  const double ambient = indoor ? 0.35 : 0.25 + 0.25 * (1.0 - weather.cloud_cover);
  const Vec3 sky_top = indoor ? Vec3(0.05, 0.05, 0.07) : Vec3(0.30, 0.50, 0.85) * (0.3 + 0.7 * sun_i + 0.2);
  const Vec3 sky_hor = indoor ? Vec3(0.08, 0.08, 0.10) : Vec3(0.75, 0.82, 0.90) * (0.4 + 0.6 * sun_i + 0.1);
  const Vec3 fog = indoor ? Vec3(0.06, 0.06, 0.08) : sky_hor;
  const double vis = std::max(10.0, weather.visibility_m);

  // rows are independent: split them over threads (AEROSIM_RENDER_THREADS caps the count;
  // set it to 1 when many simulations run side by side, e.g. vectorised RL environments)
  auto rows = [&](int v0, int v1) {
  for (int v = v0; v < v1; ++v) {
    for (int u = 0; u < cam.width; ++u) {
      const Vec3 dc = Vec3(1.0, (u + 0.5 - cx) / f, (v + 0.5 - cy) / f);
      const Vec3 dn = dc.normalized();
      const Vec3 dir = cq * dn;
      RayHit h;
      Vec3 col;
      const size_t idx = static_cast<size_t>(v) * static_cast<size_t>(cam.width) + static_cast<size_t>(u);
      if (scene.raycast(origin, dir, cam.max_depth, h)) {
        Vec3 base;
        double emit = 0.0;
        if (h.paint >= 0) {
          // painted ground: flat colour with a faint grain so asphalt is not a perfect slab
          base = scene.paints[static_cast<size_t>(h.paint)].color;
          base *= 0.93 + 0.14 * (0.5 + 0.5 * value_noise(23, h.point.x() * 1.7, h.point.y() * 1.7));
        } else if (h.object <= -1 && scene.terrain) {
          // terrain: surface colour, a little per-metre variation so fields and forest have texture
          const int gi = static_cast<int>(std::lround(clamp((h.point.x() + scene.terrain->half_size()) / scene.terrain->resolution(), 0.0, scene.terrain->samples() - 1.0)));
          const int gj = static_cast<int>(std::lround(clamp((h.point.y() + scene.terrain->half_size()) / scene.terrain->resolution(), 0.0, scene.terrain->samples() - 1.0)));
          base = Terrain::surface_color(h.surface, scene.terrain->grid_variant(gi, gj));
          base *= 0.9 + 0.2 * (0.5 + 0.5 * value_noise(17, h.point.x() / 3.0, h.point.y() / 3.0));
          if (h.object == -4 && !lighting) {  // water: mix in the sky
            const double el = clamp(-dir.z(), 0.0, 1.0);
            base = base * (0.55 + 0.45 * el) + sky_hor * 0.35 * (1.0 - el);
          }
        } else if (h.object == -1) {
          const long ix = static_cast<long>(std::floor(h.point.x() / scene.ground_tile));
          const long iy = static_cast<long>(std::floor(h.point.y() / scene.ground_tile));
          base = ((ix + iy) & 1) ? scene.ground_color : scene.ground_color2;
        } else {
          const auto& o = scene.objects[static_cast<size_t>(h.object)];
          base = o.color;
          emit = o.emissive;
        }
        if (lighting) {
          col = lighting->color(idx, h, dir, dn.x(), base);
        } else {
          const double lambert = std::max(0.0, h.normal.dot(sun));
          col = base * (ambient + sun_i * lambert) + base * emit;
          const double fogk = 1.0 - std::exp(-3.0 * h.t / vis);
          col = col * (1.0 - fogk) + fog * fogk;
        }
        out.depth[idx] = static_cast<float>(h.t * dn.x());
        out.object_id[idx] = h.object;
      } else {
        const double el = clamp(-dir.z(), 0.0, 1.0);
        h.object = -2;
        h.t = cam.max_depth;
        col = lighting ? lighting->color(idx, h, dir, dn.x(), Vec3::Zero()) : Vec3(sky_hor * (1.0 - el) + sky_top * el);
      }
      if (lighting) {
        // Filmic shoulder preserves hue and rolls off bright reflections.
        const Eigen::Array3d radiance = col.cwiseMax(0.0).array();
        col = ((radiance * (2.51 * radiance + 0.03)) / (radiance * (2.43 * radiance + 0.59) + 0.14)).matrix();
      }
      for (int c = 0; c < 3; ++c) {
        const double g = std::pow(clamp(col[c], 0.0, 1.0), 1.0 / 2.2);   // sRGB-ish
        out.rgb[idx * 3 + static_cast<size_t>(c)] = static_cast<uint8_t>(g * 255.0 + 0.5);
      }
    }
  }
  };
  const int nt = render_threads(cam.height);
  if (nt <= 1) {
    rows(0, cam.height);
    if (lighting) lighting->finish(out);
    return;
  }
  std::vector<std::thread> pool;
  pool.reserve(static_cast<size_t>(nt));
  const int chunk = (cam.height + nt - 1) / nt;
  for (int k = 0; k < nt; ++k) {
    const int v0 = k * chunk, v1 = std::min(cam.height, v0 + chunk);
    if (v0 < v1) pool.emplace_back(rows, v0, v1);
  }
  for (auto& t : pool) t.join();
  if (lighting) lighting->finish(out);
}

int render_threads(int rows) {
  static const int configured = [] {
    if (const char* e = std::getenv("AEROSIM_RENDER_THREADS")) {
      const int n = std::atoi(e);
      if (n > 0) return n;
    }
    const unsigned hw = std::thread::hardware_concurrency();
    return static_cast<int>(std::clamp(hw == 0 ? 1u : hw, 1u, 8u));
  }();
  return std::max(1, std::min(configured, rows / 16));
}

}  // namespace aerosim
