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
std::vector<SceneObject> parse_environment_json(const std::string& json_text, Weather* weather = nullptr,
                                                bool* has_ground = nullptr);
std::string track_to_json(const TrackSpec& t);

/// Procedural worlds used by the environment files ("generators").
std::vector<SceneObject> make_indoor_arena(double length, double width, double height, int light_rows);
std::vector<SceneObject> make_airfield(double runway_length, int seed);

}  // namespace aerosim
