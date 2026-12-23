#pragma once
// JSON configuration: vehicles, tracks, environments (arenas, airfields) and
// scenarios.  Relative paths resolve against the referencing file's folder,
// then the data directory (AEROSIM_DATA environment variable, else the
// repository's data/ folder).  These functions throw std::runtime_error on bad
// input; Simulation::load_scenario_* wraps them and never throws.
#include <string>
#include <vector>

#include "racing.hpp"
#include "simulation.hpp"

namespace aerosim {

std::string data_dir();
std::string resolve_path(const std::string& path, const std::string& base_dir);

VehicleSpec load_vehicle_file(const std::string& path);
VehicleSpec parse_vehicle_json(const std::string& json_text, const std::string& base_dir);
TrackSpec load_track_file(const std::string& path);
TrackSpec parse_track_json(const std::string& json_text);
std::vector<SceneObject> load_environment_file(const std::string& path, Weather* weather = nullptr);
/// Parts of an environment file besides objects: ground paint and the ground plane's colours.
struct EnvironmentExtras {
  std::vector<GroundPaint> paint;
  bool has_ground_color = false;
  Vec3 ground_color = Vec3::Zero(), ground_color2 = Vec3::Zero();
  double ground_tile = 2.0;
};
std::vector<SceneObject> parse_environment_json(const std::string& json_text, Weather* weather = nullptr,
                                                bool* has_ground = nullptr,
                                                std::shared_ptr<const Terrain>* terrain = nullptr,
                                                EnvironmentExtras* extras = nullptr);
/// The "terrain" block of an environment file.
TerrainParams parse_terrain_params(const std::string& json_text);
std::string track_to_json(const TrackSpec& t);

/// Procedural worlds used by the environment files ("generators").
std::vector<SceneObject> make_indoor_arena(double length, double width, double height, int light_rows);
std::vector<SceneObject> make_airfield(double runway_length, int seed, bool trees = true);

/// Open-world generators: everything is placed on the terrain (flat ground if null).
struct TownParams {
  Vec2 center = Vec2::Zero();
  Vec2 size = Vec2(700, 700);         // north x east (m)
  double yaw = 0.0;
  double block = 95.0;                // street spacing (m)
  double street = 14.0;               // street width (m)
  int max_floors = 12;
  uint64_t seed = 5;
};
std::vector<SceneObject> make_town(const TownParams& p, const Terrain* terrain);
/// The street grid of a town as terrain roads (paint and level the streets).
std::vector<TerrainRoad> town_streets(const TownParams& p);
std::vector<SceneObject> make_wind_farm(const std::vector<Vec2>& sites, double hub_height, double rotor_diameter,
                                        double wind_from_deg, const Terrain* terrain);
std::vector<SceneObject> make_radio_tower(const Vec2& site, double height, const Terrain* terrain);
std::vector<SceneObject> make_power_line(const std::vector<Vec2>& points, double spacing, double height,
                                         const Terrain* terrain);
std::vector<SceneObject> make_farms(const std::vector<Vec2>& centers, double radius, int count, uint64_t seed,
                                    const Terrain* terrain);

}  // namespace aerosim
