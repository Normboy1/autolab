#include "aerosim/racing.hpp"

#include <algorithm>

namespace aerosim {

const char* to_string(RaceEventType t) {
  switch (t) {
    case RaceEventType::GatePassed: return "gate_passed";
    case RaceEventType::LapCompleted: return "lap_completed";
    case RaceEventType::RaceFinished: return "race_finished";
    case RaceEventType::Collision: return "collision";
    case RaceEventType::MissedGate: return "missed_gate";
    case RaceEventType::WrongWay: return "wrong_way";
    case RaceEventType::Crash: return "crash";
  }
  return "?";
}

void build_gate_geometry(Scene& scene, const GateSpec& g, int index) {
  const std::string group = "track/gate_" + std::string(index < 10 ? "0" : "") + std::to_string(index);
  const Quat q = g.orientation();
  const double w = g.width, h = g.height, f = g.frame, d = g.depth;
  auto bar = [&](const std::string& n, const Vec3& local_center, const Vec3& size, const Vec3& color, double emit,
                 bool coll, const std::string& kind) {
    SceneObject o;
    o.name = g.name.empty() ? n : g.name + "/" + n;
    o.group = group;
    o.kind = kind;
    o.center = g.center + q * local_center;
    o.half_extents = 0.5 * size;
    o.q = q;
    o.color = color;
    o.emissive = emit;
    o.collidable = coll;
    scene.add_object(o);
  };
  // gate local frame: x = fly-through, y = right, z = down
  bar("top", Vec3(0, 0, -(h + f) / 2), Vec3(d, w + 2 * f, f), g.color, 0.0, true, "gate_bar");
  bar("bottom", Vec3(0, 0, (h + f) / 2), Vec3(d, w + 2 * f, f), g.color, 0.0, true, "gate_bar");
  bar("left", Vec3(0, -(w + f) / 2, 0), Vec3(d, f, h), g.color, 0.0, true, "gate_bar");
  bar("right", Vec3(0, (w + f) / 2, 0), Vec3(d, f, h), g.color, 0.0, true, "gate_bar");
  if (g.illuminated) {
    const double s = 0.06;   // LED strip on the inner edge (visual only, inside the bar's footprint)
    const Vec3 c = g.light_color;
    bar("led_top", Vec3(-d / 2 - 0.01, 0, -h / 2 - s), Vec3(0.02, w, s), c, 2.5, false, "light");
    bar("led_bottom", Vec3(-d / 2 - 0.01, 0, h / 2 + s), Vec3(0.02, w, s), c, 2.5, false, "light");
    bar("led_left", Vec3(-d / 2 - 0.01, -w / 2 - s, 0), Vec3(0.02, s, h), c, 2.5, false, "light");
    bar("led_right", Vec3(-d / 2 - 0.01, w / 2 + s, 0), Vec3(0.02, s, h), c, 2.5, false, "light");
  }
  if (g.stacked_ground_post && std::abs(g.pitch) < 1e-6 && std::abs(g.roll) < 1e-6) {
    const double bottom = g.center.z() + h / 2 + f;     // NED: larger z = lower
    if (bottom < -0.05) {
      for (int side : {-1, 1}) {
        const Vec3 post_top = g.center + q * Vec3(0, side * (w / 2 + f / 2), h / 2 + f);
        SceneObject o;
        o.name = (g.name.empty() ? std::string("gate") : g.name) + (side < 0 ? "/post_left" : "/post_right");
        o.group = group;
        o.kind = "post";
        o.center = Vec3(post_top.x(), post_top.y(), bottom / 2);
        o.half_extents = Vec3(0.05, 0.05, -bottom / 2);
        o.q = quat_from_euler(0, 0, g.yaw);
        o.color = Vec3(0.15, 0.15, 0.16);
        scene.add_object(o);
      }
    }
  }
}

void RaceManager::configure(const TrackSpec& track, double vehicle_radius) {
  track_ = track;
  radius_ = vehicle_radius;
  reset();
}

void RaceManager::reset() {
  stats_ = RaceStats{};
  last_collision_object_ = -1;
}

RaceManager::Crossing RaceManager::crossing(const GateSpec& g, const Vec3& p0, const Vec3& p1) const {
  Crossing c;
  const Mat3 Rt = g.orientation().toRotationMatrix().transpose();
  const Vec3 a = Rt * (p0 - g.center), b = Rt * (p1 - g.center);
  if ((a.x() < 0.0) == (b.x() < 0.0)) return c;
  const double f = a.x() / (a.x() - b.x());
  const Vec3 x = a + f * (b - a);
  const double margin = 2.0 * std::max(g.width, g.height);
  if (std::abs(x.y()) > margin || std::abs(x.z()) > margin) return c;
  c.crossed = true;
  c.forward = a.x() < 0.0;
  c.inside = std::abs(x.y()) <= g.width / 2 - radius_ && std::abs(x.z()) <= g.height / 2 - radius_;
  return c;
}

std::vector<RaceEvent> RaceManager::update(double t, const Vec3& p0, const Vec3& p1, const Vec3& vel,
                                           int collided_object, bool crashed, const std::string& crash_reason) {
  std::vector<RaceEvent> ev;
  if (!active() || stats_.finished || stats_.dnf) return ev;
  auto& s = stats_;
  const int n = static_cast<int>(track_.gates.size());
  if (s.started) {
    s.distance += (p1 - p0).norm();
    s.max_speed = std::max(s.max_speed, vel.norm());
  }
  if (collided_object >= 0 && collided_object != last_collision_object_) {
    ++s.collisions;
    ev.push_back({t, RaceEventType::Collision, s.next_gate, s.laps_completed, 0.0, "collision"});
    if (track_.crash_on_collision) {
      s.dnf = true;
      s.dnf_reason = "collision";
    }
  }
  last_collision_object_ = collided_object;
  if (crashed && !s.dnf) {
    s.dnf = true;
    s.dnf_reason = crash_reason.empty() ? "crash" : crash_reason;
    ev.push_back({t, RaceEventType::Crash, s.next_gate, s.laps_completed, 0.0, s.dnf_reason});
  }
  if (s.dnf) return ev;

  for (int i = 0; i < n; ++i) {
    const Crossing c = crossing(track_.gates[static_cast<size_t>(i)], p0, p1);
    if (!c.crossed || !c.inside) continue;
    if (!c.forward) {
      ev.push_back({t, RaceEventType::WrongWay, i, s.laps_completed, 0.0, "gate flown backwards"});
      continue;
    }
    if (i != s.next_gate) {
      if (s.started) {
        ++s.missed_gates;
        ev.push_back({t, RaceEventType::MissedGate, s.next_gate, s.laps_completed, 0.0,
                      "expected gate " + std::to_string(s.next_gate) + ", flew gate " + std::to_string(i)});
      }
      continue;
    }
    // valid checkpoint
    if (!s.started) {
      s.started = true;
      s.start_time = s.lap_start = t;
      s.next_gate = n > 1 ? 1 : 0;
      s.splits.clear();
      ev.push_back({t, RaceEventType::GatePassed, 0, 0, 0.0, "start"});
      continue;
    }
    ++s.gates_passed;
    s.splits.push_back(t - s.lap_start);
    ev.push_back({t, RaceEventType::GatePassed, i, s.laps_completed, t - s.lap_start, ""});
    if (!track_.loop && i == n - 1) {           // point to point: the last gate is the finish
      const double lap = t - s.lap_start;
      s.lap_times.push_back(lap);
      s.best_lap = lap;
      s.laps_completed = 1;
      s.finished = true;
      s.finish_time = t;
      ev.push_back({t, RaceEventType::LapCompleted, i, 1, lap, ""});
      ev.push_back({t, RaceEventType::RaceFinished, i, 1, t - s.start_time, ""});
      return ev;
    }
    if (i == 0) {
      const double lap = t - s.lap_start;
      s.lap_times.push_back(lap);
      s.best_lap = s.best_lap > 0.0 ? std::min(s.best_lap, lap) : lap;
      ++s.laps_completed;
      s.lap_start = t;
      s.splits.clear();
      ev.push_back({t, RaceEventType::LapCompleted, 0, s.laps_completed, lap, ""});
      if (s.laps_completed >= track_.laps) {
        s.finished = true;
        s.finish_time = t;
        ev.push_back({t, RaceEventType::RaceFinished, 0, s.laps_completed, t - s.start_time, ""});
        return ev;
      }
    }
    s.next_gate = (i + 1) % n;
  }
  return ev;
}

}  // namespace aerosim
