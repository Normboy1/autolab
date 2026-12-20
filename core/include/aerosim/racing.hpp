#pragma once
// Drone racing: gates, tracks, checkpoint validation, lap timing, collisions and
// race statistics.  Track rules follow the usual autonomous-racing time-trial
// format (AI Grand Prix, A2RL): gates must be flown in order and in the right
// direction, gate 0 is start/finish, the timer starts when the drone first
// crosses gate 0, and touching anything ends the run (configurable).
#include <string>
#include <vector>

#include "scene.hpp"

namespace aerosim {

struct GateSpec {
  std::string name;
  Vec3 center = Vec3(0, 0, -2);     // NED
  double yaw = 0.0;                 // fly-through direction (rad, 0 = north)
  double pitch = 0.0;               // tilted gates for 3D circuits (rad)
  double roll = 0.0;                // banked gates (rad)
  double width = 1.6, height = 1.6; // inner opening, m
  double frame = 0.15;              // bar thickness, m
  double depth = 0.15;
  Vec3 color = Vec3(0.08, 0.08, 0.09);
  Vec3 light_color = Vec3(0.1, 0.75, 1.0);   // illuminated LED strip
  bool illuminated = true;
  bool stacked_ground_post = true;           // draw support posts down to the floor
  Quat orientation() const { return quat_from_euler(roll, pitch, yaw); }
};

struct TrackSpec {
  std::string name = "track";
  std::vector<GateSpec> gates;
  int laps = 3;
  /// true: circuit, gate 0 is start/finish and laps count; false: point to point,
  /// the clock starts at gate 0 and stops at the last gate (laps ignored).
  bool loop = true;
  Vec3 start_position = Vec3(0, 0, -0.2);
  double start_yaw = 0.0;
  bool crash_on_collision = true;
};

/// Add a gate's frame (4 bars + LED strips + posts) to the scene.
void build_gate_geometry(Scene& scene, const GateSpec& g, int index);

enum class RaceEventType { GatePassed, LapCompleted, RaceFinished, Collision, MissedGate, WrongWay, Crash };
const char* to_string(RaceEventType t);

struct RaceEvent {
  double t = 0.0;
  RaceEventType type = RaceEventType::GatePassed;
  int gate = -1;
  int lap = 0;
  double value = 0.0;       // split / lap time, s
  std::string text;
};

struct RaceStats {
  int next_gate = 0;
  int laps_completed = 0;
  int gates_passed = 0;
  int missed_gates = 0;
  int collisions = 0;
  bool started = false, finished = false, dnf = false;
  std::string dnf_reason;
  double start_time = 0.0, finish_time = 0.0, lap_start = 0.0;
  std::vector<double> lap_times;
  std::vector<double> splits;          // time since lap start at each gate, current lap
  double best_lap = 0.0;
  double distance = 0.0, max_speed = 0.0;
  double race_time(double now) const { return !started ? 0.0 : (finished ? finish_time : now) - start_time; }
  double current_lap_time(double now) const { return started && !finished ? now - lap_start : 0.0; }
  double avg_speed(double now) const { double t = race_time(now); return t > 0 ? distance / t : 0.0; }
};

class RaceManager {
 public:
  void configure(const TrackSpec& track, double vehicle_radius);
  void reset();
  /// Call once per physics step with the vehicle path segment p0 -> p1.
  std::vector<RaceEvent> update(double t, const Vec3& p0, const Vec3& p1, const Vec3& vel, int collided_object,
                                bool crashed, const std::string& crash_reason);
  const RaceStats& stats() const { return stats_; }
  const TrackSpec& track() const { return track_; }
  bool active() const { return !track_.gates.empty(); }

 private:
  struct Crossing { bool crossed = false, inside = false, forward = false; };
  Crossing crossing(const GateSpec& g, const Vec3& p0, const Vec3& p1) const;
  TrackSpec track_;
  double radius_ = 0.15;
  RaceStats stats_;
  int last_collision_object_ = -1;
};

}  // namespace aerosim
