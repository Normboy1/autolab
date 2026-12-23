#include "aerosim/terrain.hpp"

#include <algorithm>
#include <cmath>

namespace aerosim {

const char* to_string(Surface s) {
  switch (s) {
    case Surface::Grass: return "grass";
    case Surface::Field: return "field";
    case Surface::Forest: return "forest";
    case Surface::Rock: return "rock";
    case Surface::Snow: return "snow";
    case Surface::Water: return "water";
    case Surface::Sand: return "sand";
    case Surface::Road: return "road";
    case Surface::Paved: return "paved";
    case Surface::Town: return "town";
    case Surface::Soil: return "soil";
    default: return "unknown";
  }
}

// ----------------------------------------------------------------------------- noise
namespace {
uint64_t mix(uint64_t z) {
  z += 0x9E3779B97F4A7C15ull;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}
double lattice(uint64_t seed, int64_t x, int64_t y) {
  const uint64_t h = mix(seed ^ mix(static_cast<uint64_t>(x) * 0x632BE59BD9B4E019ull ^ mix(static_cast<uint64_t>(y))));
  return static_cast<double>(h >> 11) * 0x1.0p-52 - 1.0;   // [-1, 1)
}
double fade(double t) { return t * t * t * (t * (t * 6.0 - 15.0) + 10.0); }
double smooth01(double t) {
  t = clamp(t, 0.0, 1.0);
  return t * t * (3.0 - 2.0 * t);
}
double lerp(double a, double b, double t) { return a + (b - a) * t; }
}  // namespace

double value_noise(uint64_t seed, double x, double y) {
  const double fx = std::floor(x), fy = std::floor(y);
  const auto ix = static_cast<int64_t>(fx), iy = static_cast<int64_t>(fy);
  const double tx = fade(x - fx), ty = fade(y - fy);
  const double a = lattice(seed, ix, iy), b = lattice(seed, ix + 1, iy);
  const double c = lattice(seed, ix, iy + 1), d = lattice(seed, ix + 1, iy + 1);
  return lerp(lerp(a, b, tx), lerp(c, d, tx), ty);
}

double fbm(uint64_t seed, double x, double y, int octaves) {
  double sum = 0.0, amp = 1.0, norm = 0.0, f = 1.0;
  for (int o = 0; o < octaves; ++o) {
    // rotate each octave a little so lattice artefacts don't line up
    const double c = std::cos(0.5 * o), s = std::sin(0.5 * o);
    sum += amp * value_noise(seed + 101 * static_cast<uint64_t>(o), f * (c * x - s * y) + 13.7 * o, f * (s * x + c * y) - 7.1 * o);
    norm += amp;
    amp *= 0.5;
    f *= 2.03;
  }
  return sum / norm;
}

// ----------------------------------------------------------------------------- terrain
Terrain::Terrain(const TerrainParams& p) : p_(p) {
  p_.resolution = std::max(1.0, p_.resolution);
  p_.size = std::max(4.0 * p_.resolution, p_.size);
  n_ = static_cast<int>(std::lround(p_.size / p_.resolution)) + 1;
  p_.size = (n_ - 1) * p_.resolution;
  generate();
}

Vec2 Terrain::grid_point(int i, int j) const {
  return Vec2(-half_size() + i * p_.resolution, -half_size() + j * p_.resolution);
}

bool Terrain::inside(double north, double east) const {
  return std::abs(north) <= half_size() && std::abs(east) <= half_size();
}

double Terrain::bilinear(const std::vector<float>& f, double north, double east) const {
  const double gx = clamp((north + half_size()) / p_.resolution, 0.0, n_ - 1.000001);
  const double gy = clamp((east + half_size()) / p_.resolution, 0.0, n_ - 1.000001);
  const int i = static_cast<int>(gx), j = static_cast<int>(gy);
  const double tx = gx - i, ty = gy - j;
  const double a = f[idx(i, j)], b = f[idx(i + 1, j)], c = f[idx(i, j + 1)], d = f[idx(i + 1, j + 1)];
  return lerp(lerp(a, b, tx), lerp(c, d, tx), ty);
}

double Terrain::ground_height(double north, double east) const { return bilinear(h_, north, east); }
double Terrain::canopy(double north, double east) const { return bilinear(c_, north, east); }
bool Terrain::is_water(double north, double east) const { return ground_height(north, east) < p_.water_level; }
double Terrain::contact_height(double north, double east) const {
  return std::max(ground_height(north, east), p_.water_level);
}
double Terrain::surface_height(double north, double east) const {
  return contact_height(north, east) + canopy(north, east);
}

Surface Terrain::grid_surface(int i, int j) const {
  const size_t q = idx(i, j);
  return rd_[q] <= 0.0f ? static_cast<Surface>(rs_[q]) : static_cast<Surface>(s_[q]);
}

Surface Terrain::surface(double north, double east) const {
  if (is_water(north, east)) return Surface::Water;
  if (bilinear(rd_, north, east) <= 0.0) {
    const int i = static_cast<int>(std::lround(clamp((north + half_size()) / p_.resolution, 0.0, n_ - 1.0)));
    const int j = static_cast<int>(std::lround(clamp((east + half_size()) / p_.resolution, 0.0, n_ - 1.0)));
    return static_cast<Surface>(rs_[idx(i, j)]);
  }
  const int i = static_cast<int>(std::lround(clamp((north + half_size()) / p_.resolution, 0.0, n_ - 1.0)));
  const int j = static_cast<int>(std::lround(clamp((east + half_size()) / p_.resolution, 0.0, n_ - 1.0)));
  const Surface s = static_cast<Surface>(s_[idx(i, j)]);
  return s == Surface::Water ? Surface::Sand : s;     // shoreline cell above the water line
}

Vec3 Terrain::normal(double north, double east) const {
  const double e = 0.5 * p_.resolution;
  const double hn = (surface_height(north + e, east) - surface_height(north - e, east)) / (2 * e);
  const double he = (surface_height(north, east + e) - surface_height(north, east - e)) / (2 * e);
  return Vec3(-hn, -he, -1.0).normalized();
}

double Terrain::flat_height(const std::string& name) const {
  for (size_t k = 0; k < p_.flats.size(); ++k)
    if (p_.flats[k].name == name) return flat_h_[k];
  return std::numeric_limits<double>::quiet_NaN();
}

bool Terrain::raycast(const Vec3& origin, const Vec3& dir, double max_t, TerrainHit& hit) const {
  auto above = [&](double t) {
    const Vec3 p = origin + t * dir;
    return -p.z() - surface_height(p.x(), p.y());
  };
  double t = 0.0, a = above(0.0);
  if (a <= 0.0) {
    hit.t = 0.0;
    hit.point = origin;
    hit.normal = normal(origin.x(), origin.y());
    hit.surface = canopy(origin.x(), origin.y()) > 1.0 ? Surface::Forest : surface(origin.x(), origin.y());
    return true;
  }
  const double max_step = 4.0 * p_.resolution;
  while (t < max_t) {
    const Vec3 p = origin + t * dir;
    if (dir.z() <= 0.0 && -p.z() > max_h_ + 1.0) return false;     // climbing above every hill
    const double step = clamp(0.45 * a, 0.25, max_step);
    double t1 = std::min(t + step, max_t);
    const double a1 = above(t1);
    if (a1 <= 0.0) {
      double lo = t, hi = t1;
      for (int k = 0; k < 14; ++k) {
        const double mid = 0.5 * (lo + hi);
        if (above(mid) > 0.0) lo = mid;
        else hi = mid;
      }
      hit.t = hi;
      hit.point = origin + hi * dir;
      hit.normal = normal(hit.point.x(), hit.point.y());
      const double c = canopy(hit.point.x(), hit.point.y());
      hit.surface = c > 1.0 && -hit.point.z() > contact_height(hit.point.x(), hit.point.y()) + 0.3 ? Surface::Forest
                                                                                                    : surface(hit.point.x(), hit.point.y());
      return true;
    }
    if (t1 >= max_t) return false;
    t = t1;
    a = a1;
  }
  return false;
}

Vec3 Terrain::surface_color(Surface s, uint8_t variant) {
  switch (s) {
    case Surface::Grass: return Vec3(0.30, 0.45, 0.19);
    case Surface::Field: {
      static const Vec3 crops[5] = {Vec3(0.74, 0.66, 0.33), Vec3(0.36, 0.56, 0.20), Vec3(0.44, 0.32, 0.21),
                                    Vec3(0.58, 0.58, 0.30), Vec3(0.27, 0.48, 0.17)};
      return crops[variant % 5];
    }
    case Surface::Forest: return Vec3(0.11, 0.26, 0.11);
    case Surface::Rock: return Vec3(0.46, 0.44, 0.41);
    case Surface::Snow: return Vec3(0.92, 0.93, 0.95);
    case Surface::Water: return Vec3(0.10, 0.24, 0.36);
    case Surface::Sand: return Vec3(0.74, 0.68, 0.50);
    case Surface::Road: return Vec3(0.20, 0.20, 0.21);
    case Surface::Paved: return Vec3(0.32, 0.32, 0.33);
    case Surface::Town: return Vec3(0.42, 0.42, 0.40);
    case Surface::Soil: return Vec3(0.17, 0.12, 0.075);    // tilled soil between crop rows
    default: return Vec3(0.5, 0.5, 0.5);
  }
}

void Terrain::generate() {
  const size_t N = static_cast<size_t>(n_) * static_cast<size_t>(n_);
  std::vector<double> h(N);
  const uint64_t seed = p_.seed;
  const double res = p_.resolution;

  // 1. rolling hills + mountains
  for (int i = 0; i < n_; ++i) {
    for (int j = 0; j < n_; ++j) {
      const Vec2 g = grid_point(i, j);
      double v = p_.hill_height * (0.5 + 0.5 * fbm(seed, g.x() / p_.hill_scale, g.y() / p_.hill_scale, p_.octaves));
      v += 2.0 * fbm(seed + 3, g.x() / 60.0, g.y() / 60.0, 2);      // small bumps
      for (const auto& m : p_.mountains) {
        const double r = (g - m.center).norm() / std::max(1.0, m.radius);
        if (r >= 1.0) continue;
        const double ridge = 1.0 - std::abs(fbm(seed + 11, g.x() / 650.0, g.y() / 650.0, 5));
        const double f = (1.0 - r * r) * (1.0 - r * r);
        v += m.height * f * (0.45 + 0.55 * ridge * ridge);
      }
      h[idx(i, j)] = v;
    }
  }
  // 2. lakes
  for (const auto& L : p_.lakes) {
    const double R = std::max(10.0, L.radius);
    const int i0 = std::max(0, static_cast<int>((L.center.x() - 1.6 * R + half_size()) / res));
    const int i1 = std::min(n_ - 1, static_cast<int>((L.center.x() + 1.6 * R + half_size()) / res) + 1);
    const int j0 = std::max(0, static_cast<int>((L.center.y() - 1.6 * R + half_size()) / res));
    const int j1 = std::min(n_ - 1, static_cast<int>((L.center.y() + 1.6 * R + half_size()) / res) + 1);
    for (int i = i0; i <= i1; ++i)
      for (int j = j0; j <= j1; ++j) {
        const Vec2 g = grid_point(i, j);
        // slightly irregular shoreline
        const double wob = 1.0 + 0.18 * fbm(seed + 21, g.x() / 220.0, g.y() / 220.0, 3);
        const double r = (g - L.center).norm() / (R * wob);
        double& v = h[idx(i, j)];
        if (r < 1.0) {
          v = std::min(v, p_.water_level - L.depth * (1.0 - r * r) - 0.3);
        } else if (r < 1.5) {
          const double s = smooth01((r - 1.0) / 0.5);
          const double shore = p_.water_level + 0.4 + s * (v - p_.water_level - 0.4);
          v = std::min(v, shore);
        }
      }
  }
  // 3. flattened sites
  std::vector<float> developed(N, 0.0f), farm(N, 0.0f);
  std::vector<uint8_t> over(N, 255);
  flat_h_.assign(p_.flats.size(), 0.0);
  auto sample = [&](const std::vector<double>& f, double north, double east) {
    const double gx = clamp((north + half_size()) / res, 0.0, n_ - 1.000001);
    const double gy = clamp((east + half_size()) / res, 0.0, n_ - 1.000001);
    const int i = static_cast<int>(gx), j = static_cast<int>(gy);
    const double tx = gx - i, ty = gy - j;
    return lerp(lerp(f[idx(i, j)], f[idx(i + 1, j)], tx), lerp(f[idx(i, j + 1)], f[idx(i + 1, j + 1)], tx), ty);
  };
  for (size_t k = 0; k < p_.flats.size(); ++k) {
    const auto& F = p_.flats[k];
    const double fh = std::isnan(F.height) ? sample(h, F.center.x(), F.center.y()) : F.height;
    flat_h_[k] = fh;
    const double c = std::cos(F.yaw), s = std::sin(F.yaw);
    const double reach = 0.5 * F.size.norm() + F.blend + (F.farmland ? 900.0 : 0.0);
    const int i0 = std::max(0, static_cast<int>((F.center.x() - reach + half_size()) / res));
    const int i1 = std::min(n_ - 1, static_cast<int>((F.center.x() + reach + half_size()) / res) + 1);
    const int j0 = std::max(0, static_cast<int>((F.center.y() - reach + half_size()) / res));
    const int j1 = std::min(n_ - 1, static_cast<int>((F.center.y() + reach + half_size()) / res) + 1);
    for (int i = i0; i <= i1; ++i)
      for (int j = j0; j <= j1; ++j) {
        const Vec2 d = grid_point(i, j) - F.center;
        const double ln = c * d.x() + s * d.y(), le = -s * d.x() + c * d.y();
        const double dx = std::max(0.0, std::abs(ln) - 0.5 * F.size.x());
        const double dy = std::max(0.0, std::abs(le) - 0.5 * F.size.y());
        const double dist = std::hypot(dx, dy);
        const size_t q = idx(i, j);
        if (F.farmland && dist < 900.0) farm[q] = std::max(farm[q], static_cast<float>(1.0 - dist / 900.0));
        if (dist > F.blend) continue;
        const double w = dist <= 0.0 ? 1.0 : 1.0 - smooth01(dist / F.blend);
        h[q] = lerp(h[q], fh, w);
        developed[q] = std::max(developed[q], static_cast<float>(w));
        if (dist <= 0.0) over[q] = static_cast<uint8_t>(F.surface);
      }
  }
  // 4. roads: level shelves that follow a smoothed height profile
  std::vector<float> road_d(N, 1e9f), road_h(N, 0.0f);
  std::vector<uint8_t> road_s(N, 0);
  std::vector<float> road_w(N, 0.0f), road_b(N, 0.0f);
  for (const auto& R : p_.roads) {
    if (R.points.size() < 2) continue;
    // arc-length samples of the natural height
    std::vector<double> cum{0.0};
    for (size_t k = 1; k < R.points.size(); ++k) cum.push_back(cum.back() + (R.points[k] - R.points[k - 1]).norm());
    const double ds = 0.5 * res;
    const int ns = std::max(2, static_cast<int>(cum.back() / ds) + 1);
    std::vector<double> prof(static_cast<size_t>(ns));
    auto at = [&](double sarc) {
      size_t k = 1;
      while (k + 1 < cum.size() && cum[k] < sarc) ++k;
      const double t = clamp((sarc - cum[k - 1]) / std::max(1e-9, cum[k] - cum[k - 1]), 0.0, 1.0);
      return Vec2(R.points[k - 1] + t * (R.points[k] - R.points[k - 1]));
    };
    for (int k = 0; k < ns; ++k) {
      const Vec2 p = at(k * cum.back() / (ns - 1));
      prof[static_cast<size_t>(k)] = std::max(sample(h, p.x(), p.y()), p_.water_level + 1.0);
    }
    const int win = std::max(1, static_cast<int>(120.0 / ds));
    std::vector<double> sm(prof.size());
    for (int k = 0; k < ns; ++k) {
      double a = 0.0;
      int cnt = 0;
      for (int m = std::max(0, k - win); m <= std::min(ns - 1, k + win); ++m, ++cnt) a += prof[static_cast<size_t>(m)];
      sm[static_cast<size_t>(k)] = a / cnt;
    }
    const double reach = 0.5 * R.width + R.blend;
    for (size_t k = 1; k < R.points.size(); ++k) {
      const Vec2 A = R.points[k - 1], B = R.points[k];
      const Vec2 AB = B - A;
      const double L2 = std::max(1e-9, AB.squaredNorm());
      const int i0 = std::max(0, static_cast<int>((std::min(A.x(), B.x()) - reach + half_size()) / res));
      const int i1 = std::min(n_ - 1, static_cast<int>((std::max(A.x(), B.x()) + reach + half_size()) / res) + 1);
      const int j0 = std::max(0, static_cast<int>((std::min(A.y(), B.y()) - reach + half_size()) / res));
      const int j1 = std::min(n_ - 1, static_cast<int>((std::max(A.y(), B.y()) + reach + half_size()) / res) + 1);
      for (int i = i0; i <= i1; ++i)
        for (int j = j0; j <= j1; ++j) {
          const Vec2 g = grid_point(i, j);
          const double t = clamp((g - A).dot(AB) / L2, 0.0, 1.0);
          const double d = (g - (A + t * AB)).norm();
          const size_t q = idx(i, j);
          if (d > reach || d >= road_d[q]) continue;
          const double sarc = cum[k - 1] + t * std::sqrt(L2);
          const double fk = clamp(sarc / cum.back() * (ns - 1), 0.0, ns - 1.0);
          const int k0 = std::min(ns - 2, static_cast<int>(fk));
          road_d[q] = static_cast<float>(d);
          road_h[q] = static_cast<float>(lerp(sm[static_cast<size_t>(k0)], sm[static_cast<size_t>(k0 + 1)], fk - k0));
          road_s[q] = static_cast<uint8_t>(R.surface);
          road_w[q] = static_cast<float>(0.5 * R.width);
          road_b[q] = static_cast<float>(R.blend);
        }
    }
  }
  for (size_t q = 0; q < N; ++q) {
    if (road_d[q] > 1e8f) continue;
    const double d = road_d[q];
    const double w = d <= road_w[q] ? 1.0 : 1.0 - smooth01((d - road_w[q]) / std::max(1.0f, road_b[q]));
    // inside a levelled site the site wins; elsewhere the road cuts its shelf
    const double keep = developed[q] >= 0.999f ? 0.0 : 1.0;
    h[q] = lerp(h[q], road_h[q], w * keep);
    developed[q] = std::max(developed[q], static_cast<float>(w));
  }
  // roads are painted from a distance field, so they stay crisp between grid points
  rd_.assign(N, 50.0f);
  rs_.assign(N, static_cast<uint8_t>(Surface::Road));
  for (size_t q = 0; q < N; ++q)
    if (road_d[q] < 1e8f) {
      rd_[q] = static_cast<float>(std::min(50.0, static_cast<double>(road_d[q] - road_w[q])));
      rs_[q] = road_s[q];
    }

  // 5. surfaces, canopy
  h_.assign(N, 0.0f);
  for (size_t q = 0; q < N; ++q) h_[q] = static_cast<float>(h[q]);
  c_.assign(N, 0.0f);
  s_.assign(N, static_cast<uint8_t>(Surface::Grass));
  v_.assign(N, 0);
  const double fc = clamp(p_.forest_cover, 0.0, 1.0);
  const double forest_thresh = (0.5 - fc) * 0.62;
  const double ca = std::cos(0.3), sa = std::sin(0.3);
  for (int i = 0; i < n_; ++i)
    for (int j = 0; j < n_; ++j) {
      const size_t q = idx(i, j);
      const Vec2 g = grid_point(i, j);
      const double hn = (h[idx(std::min(i + 1, n_ - 1), j)] - h[idx(std::max(i - 1, 0), j)]) / (2 * res);
      const double he = (h[idx(i, std::min(j + 1, n_ - 1))] - h[idx(i, std::max(j - 1, 0))]) / (2 * res);
      const double slope = std::hypot(hn, he);
      const double v = h[q];
      Surface s = Surface::Grass;
      if (over[q] != 255) {
        s = static_cast<Surface>(over[q]);
      } else if (v < p_.water_level) {
        s = Surface::Water;
      } else if (v < p_.water_level + 1.0) {
        s = Surface::Sand;
      } else if (v > p_.snow_line) {
        s = Surface::Snow;
      } else if (slope > p_.rock_slope) {
        s = Surface::Rock;
      } else {
        const bool open = developed[q] < 0.05f;
        // farm fields: a tilted patchwork of plots near the farmland sites
        const double u = ca * g.x() + sa * g.y(), w = -sa * g.x() + ca * g.y();
        const int64_t pu = static_cast<int64_t>(std::floor(u / 230.0)), pw = static_cast<int64_t>(std::floor(w / 160.0));
        const double plot = 0.5 + 0.5 * lattice(seed + 31, pu, pw);
        if (open && slope < 0.14 && farm[q] > 0.0f && plot < 0.25 + 0.75 * farm[q]) {
          s = Surface::Field;
          v_[q] = static_cast<uint8_t>(mix(seed ^ static_cast<uint64_t>(pu * 7919 + pw)) % 5);
        } else if (open && fbm(seed + 5, g.x() / 650.0, g.y() / 650.0, 4) > forest_thresh) {
          s = Surface::Forest;
        }
      }
      s_[q] = static_cast<uint8_t>(s);
      if (s == Surface::Forest)
        c_[q] = static_cast<float>(p_.tree_height * (0.8 + 0.25 * value_noise(seed + 9, g.x() / 35.0, g.y() / 35.0)));
    }
  // keep the canopy off the first grid cell of every clearing so bilinear edges stay inside the forest
  std::vector<float> c2 = c_;
  for (int i = 0; i < n_; ++i)
    for (int j = 0; j < n_; ++j) {
      const size_t q = idx(i, j);
      if (c_[q] <= 0.0f) continue;
      bool edge = false;
      for (int di = -1; di <= 1 && !edge; ++di)
        for (int dj = -1; dj <= 1; ++dj) {
          const int a = std::clamp(i + di, 0, n_ - 1), b = std::clamp(j + dj, 0, n_ - 1);
          if (s_[idx(a, b)] != static_cast<uint8_t>(Surface::Forest)) { edge = true; break; }
        }
      if (edge) c2[q] = 0.6f * c_[q];
    }
  c_.swap(c2);
  min_h_ = 1e9;
  max_h_ = -1e9;
  for (size_t q = 0; q < N; ++q) {
    min_h_ = std::min(min_h_, static_cast<double>(h_[q]));
    max_h_ = std::max(max_h_, std::max(static_cast<double>(h_[q]), p_.water_level) + c_[q]);
  }
}

}  // namespace aerosim
