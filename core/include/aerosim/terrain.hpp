#pragma once
// Terrain: the ground of an open world.  A seeded, deterministic heightfield
// (rolling hills, a mountain ridge, lakes) with surface types (grass, farm
// fields, forest, rock, water, roads, paved areas), flattened sites for an
// airfield and a town, and roads that cut level shelves through the hills.
//
// Coordinates follow the rest of the core: north / east in metres from the
// scenario origin, heights in metres ABOVE the datum (so NED z = -height).
// Everything that touches the ground goes through this class: vehicle ground
// contact, tree and water crashes, the camera's ray caster (RGB, depth and
// segmentation), the rangefinder / height-above-ground, and the Unreal mesh.
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "math.hpp"

namespace aerosim {

using Vec2 = Eigen::Vector2d;   // (north, east)

enum class Surface : uint8_t { Grass, Field, Forest, Rock, Snow, Water, Sand, Road, Paved, Town, Soil, Count };
const char* to_string(Surface s);

struct TerrainFlat {                     // a levelled site (runway, town, quarry, landing zone)
  std::string name;
  Vec2 center = Vec2::Zero();
  Vec2 size = Vec2(100, 100);            // north x east extent before yaw (m)
  double yaw = 0.0;                      // rad
  double height = std::numeric_limits<double>::quiet_NaN();   // NaN: natural height at the centre
  double blend = 150.0;                  // m of smooth slope around the edge
  Surface surface = Surface::Grass;      // surface inside the site
  bool farmland = false;                 // fields around it
};

struct TerrainLake {
  std::string name;
  Vec2 center = Vec2::Zero();
  double radius = 300.0;
  double depth = 12.0;
};

struct TerrainMountain {
  std::string name;
  Vec2 center = Vec2::Zero();
  double radius = 1200.0;
  double height = 350.0;
};

struct TerrainRoad {
  std::string name;
  std::vector<Vec2> points;              // centreline
  double width = 8.0;
  double blend = 30.0;                   // cut / fill shoulders
  Surface surface = Surface::Road;
};

struct TerrainParams {
  double size = 6000.0;                  // square side (m), centred on the origin
  double resolution = 10.0;              // grid spacing (m)
  uint64_t seed = 7;
  double hill_height = 90.0;             // rolling-hill relief (m)
  double hill_scale = 1600.0;            // largest hill wavelength (m)
  int octaves = 6;
  double water_level = -2.0;             // lake surface (m above datum)
  double tree_height = 14.0;             // forest canopy (m)
  double forest_cover = 0.35;            // share of open countryside that is forest
  double rock_slope = 0.75;              // steeper than this (rise / run) shows bare rock
  double snow_line = 1e9;                // m above datum
  std::vector<TerrainFlat> flats;
  std::vector<TerrainLake> lakes;
  std::vector<TerrainMountain> mountains;
  std::vector<TerrainRoad> roads;
};

struct TerrainHit {
  double t = 0.0;
  Vec3 point = Vec3::Zero();
  Vec3 normal = Vec3(0, 0, -1);          // NED, pointing out of the ground
  Surface surface = Surface::Grass;
};

class Terrain {
 public:
  explicit Terrain(const TerrainParams& p);

  const TerrainParams& params() const { return p_; }
  int samples() const { return n_; }                       // grid points per side
  double resolution() const { return p_.resolution; }
  double half_size() const { return 0.5 * p_.size; }
  bool inside(double north, double east) const;
  double min_height() const { return min_h_; }
  double max_height() const { return max_h_; }             // incl. canopy

  /// Bare ground (lake beds included).
  double ground_height(double north, double east) const;
  /// What a vehicle lands on: ground, or the water surface over a lake.
  double contact_height(double north, double east) const;
  /// What a ray or a low-flying vehicle hits: contact height plus tree canopy.
  double surface_height(double north, double east) const;
  double canopy(double north, double east) const;
  bool is_water(double north, double east) const;
  Surface surface(double north, double east) const;
  /// Surface normal in NED (points up, i.e. negative z).
  Vec3 normal(double north, double east) const;
  /// Height of the visible surface below an NED position (+ above, - below).
  double height_above(const Vec3& pos_ned) const { return -pos_ned.z() - surface_height(pos_ned.x(), pos_ned.y()); }
  bool raycast(const Vec3& origin, const Vec3& dir, double max_t, TerrainHit& hit) const;

  // grid access (renderers, Python, Unreal mesh): i = north index, j = east index
  Vec2 grid_point(int i, int j) const;
  double grid_ground(int i, int j) const { return h_[idx(i, j)]; }
  double grid_canopy(int i, int j) const { return c_[idx(i, j)]; }
  Surface grid_surface(int i, int j) const;
  /// Distance from the nearest road edge (m, <= 0 on the road).
  double road_distance(double north, double east) const { return bilinear(rd_, north, east); }
  uint8_t grid_variant(int i, int j) const { return v_[idx(i, j)]; }
  /// Display colour of a surface (linear RGB); variant picks the crop of a field.
  static Vec3 surface_color(Surface s, uint8_t variant = 0);

  /// Height of the flat called `name` (NaN if there is none).
  double flat_height(const std::string& name) const;

 private:
  size_t idx(int i, int j) const { return static_cast<size_t>(i) * static_cast<size_t>(n_) + static_cast<size_t>(j); }
  double bilinear(const std::vector<float>& f, double north, double east) const;
  void generate();

  TerrainParams p_;
  int n_ = 0;
  double min_h_ = 0.0, max_h_ = 0.0;
  std::vector<float> h_, c_, rd_;  // ground height, canopy height, distance to road edge
  std::vector<uint8_t> s_, v_, rs_; // surface (without roads), variant, road surface
  std::vector<double> flat_h_;     // resolved heights of p_.flats
};

/// Value noise / fractal Brownian motion used by the generator (exposed for tests).
double value_noise(uint64_t seed, double x, double y);              // [-1, 1]
double fbm(uint64_t seed, double x, double y, int octaves);         // about [-1, 1]

}  // namespace aerosim
