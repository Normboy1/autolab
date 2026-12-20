#include "aerosim/telemetry.hpp"

#include <fstream>
#include <nlohmann/json.hpp>

namespace aerosim {

using nlohmann::json;

namespace {
json vec_to_json(const Vec3& v) { return json::array({v.x(), v.y(), v.z()}); }
Vec3 json_to_vec(const json& j) { return Vec3(j.at(0).get<double>(), j.at(1).get<double>(), j.at(2).get<double>()); }

json frame_json(const TelemetryFrame& f) {
  return json{{"t", f.t}, {"vehicle", f.vehicle}, {"pos", vec_to_json(f.pos)}, {"vel", vec_to_json(f.vel)}, {"acc", vec_to_json(f.acc)},
              {"q", json::array({f.q.w(), f.q.x(), f.q.y(), f.q.z()})}, {"euler", vec_to_json(f.euler)},
              {"omega", vec_to_json(f.omega)}, {"airspeed", f.airspeed}, {"alpha", f.alpha}, {"beta", f.beta},
              {"rotor_rpm", f.rotor_rpm}, {"actuators", f.actuators}, {"battery_v", f.battery_v},
              {"battery_soc", f.battery_soc}, {"battery_a", f.battery_a}, {"wind", vec_to_json(f.wind)},
              {"imu_accel", vec_to_json(f.imu_accel)}, {"imu_gyro", vec_to_json(f.imu_gyro)}, {"gps_lat", f.gps_lat},
              {"gps_lon", f.gps_lon}, {"gps_alt", f.gps_alt}, {"baro_alt", f.baro_alt}, {"agl", f.agl}, {"lap", f.lap},
              {"next_gate", f.next_gate}, {"gates_passed", f.gates_passed}, {"lap_time", f.lap_time},
              {"race_time", f.race_time}, {"crashed", f.crashed}, {"on_ground", f.on_ground}, {"mode", f.mode}};
}
}  // namespace

std::string TelemetryRecorder::to_json(const TelemetryFrame& f) { return frame_json(f).dump(); }

std::vector<TelemetryFrame> TelemetryRecorder::vehicle(int id) const {
  std::vector<TelemetryFrame> out;
  for (const auto& f : frames_)
    if (f.vehicle == id) out.push_back(f);
  return out;
}

TelemetryFrame TelemetryRecorder::sample(int vehicle, double t) const {
  const TelemetryFrame* a = nullptr;
  const TelemetryFrame* b = nullptr;
  for (const auto& f : frames_) {
    if (f.vehicle != vehicle) continue;
    if (f.t <= t) a = &f;
    if (f.t >= t) { b = &f; break; }
  }
  if (!a && !b) return {};
  if (!a) return *b;
  if (!b || b->t <= a->t) return *a;
  const double k = (t - a->t) / (b->t - a->t);
  TelemetryFrame o = k < 0.5 ? *a : *b;
  o.t = t;
  o.pos = a->pos + k * (b->pos - a->pos);
  o.vel = a->vel + k * (b->vel - a->vel);
  o.q = a->q.slerp(k, b->q);
  o.euler = euler_from_quat(o.q);
  return o;
}

bool TelemetryRecorder::write_jsonl(const std::string& path) const {
  std::ofstream f(path);
  if (!f) return false;
  for (const auto& fr : frames_) f << frame_json(fr).dump() << '\n';
  return static_cast<bool>(f);
}

bool TelemetryRecorder::write_csv(const std::string& path) const {
  std::ofstream f(path);
  if (!f) return false;
  f << "t,vehicle,n,e,d,vn,ve,vd,roll,pitch,yaw,p,q,r,airspeed,alpha,beta,battery_v,battery_soc,lap,next_gate,"
       "gates_passed,lap_time,crashed,agl\n";
  for (const auto& r : frames_) {
    f << r.t << ',' << r.vehicle << ',' << r.pos.x() << ',' << r.pos.y() << ',' << r.pos.z() << ',' << r.vel.x() << ','
      << r.vel.y() << ',' << r.vel.z() << ',' << r.euler.x() << ',' << r.euler.y() << ',' << r.euler.z() << ','
      << r.omega.x() << ',' << r.omega.y() << ',' << r.omega.z() << ',' << r.airspeed << ',' << r.alpha << ','
      << r.beta << ',' << r.battery_v << ',' << r.battery_soc << ',' << r.lap << ',' << r.next_gate << ','
      << r.gates_passed << ',' << r.lap_time << ',' << (r.crashed ? 1 : 0) << ',' << r.agl << '\n';
  }
  return static_cast<bool>(f);
}

bool TelemetryRecorder::load_jsonl(const std::string& path) {
  std::ifstream f(path);
  if (!f) return false;
  frames_.clear();
  std::string line;
  while (std::getline(f, line)) {
    if (line.empty()) continue;
    const json j = json::parse(line, nullptr, false);
    if (j.is_discarded()) return false;
    TelemetryFrame r;
    r.t = j.value("t", 0.0);
    r.vehicle = j.value("vehicle", 0);
    r.pos = json_to_vec(j.at("pos"));
    r.vel = json_to_vec(j.at("vel"));
    r.acc = json_to_vec(j.at("acc"));
    const auto& q = j.at("q");
    r.q = Quat(q.at(0).get<double>(), q.at(1).get<double>(), q.at(2).get<double>(), q.at(3).get<double>());
    r.euler = json_to_vec(j.at("euler"));
    r.omega = json_to_vec(j.at("omega"));
    r.airspeed = j.value("airspeed", 0.0);
    r.alpha = j.value("alpha", 0.0);
    r.beta = j.value("beta", 0.0);
    r.rotor_rpm = j.value("rotor_rpm", std::vector<double>{});
    r.actuators = j.value("actuators", std::vector<double>{});
    r.battery_v = j.value("battery_v", 0.0);
    r.battery_soc = j.value("battery_soc", 0.0);
    r.lap = j.value("lap", 0);
    r.next_gate = j.value("next_gate", 0);
    r.gates_passed = j.value("gates_passed", 0);
    r.lap_time = j.value("lap_time", 0.0);
    r.race_time = j.value("race_time", 0.0);
    r.crashed = j.value("crashed", false);
    r.on_ground = j.value("on_ground", false);
    r.agl = j.value("agl", 0.0);
    r.mode = j.value("mode", "");
    frames_.push_back(r);
  }
  return true;
}

}  // namespace aerosim
