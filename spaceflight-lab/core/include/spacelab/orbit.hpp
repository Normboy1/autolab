#pragma once
#include <memory>
#include <string>
#include <vector>

#include "spacelab/frames.hpp"

namespace spacelab {

// ---- Numerical integration: the forces, added up -------------------------------------------------------------------------------

struct Forces {
  int degree = 20;          // of the gravity field, 0 (a point mass) to 20
  bool sun_and_moon = true;
  double drag = 0.0;        // drag coefficient x area / mass, m2/kg; 0 turns drag off
  double density_scale = 1.0;
};

class Propagator {
 public:
  explicit Propagator(const Forces& forces, EarthRotationTable rotation = {});
  // In J2000. Throws std::domain_error below 150 km with drag on.
  [[nodiscard]] Vec3 acceleration(Time t, const State& s) const;
  // Fourth-order Runge-Kutta, one step.
  [[nodiscard]] State step(Time t, const State& s, double dt) const;
  // Whole steps of at most max_step seconds. Backwards in time as well.
  [[nodiscard]] State advance(Time from, const State& s, Time to, double max_step = 10.0) const;
  [[nodiscard]] const EarthRotationTable& rotation() const { return rotation_; }

 private:
  Forces forces_;
  EarthRotationTable rotation_;
};

// Gravity of the EGM96 field up to the given degree and order, in and from Earth-fixed coordinates.
[[nodiscard]] Vec3 gravity(const Vec3& ecef, int degree);

struct Orbit {
  double a = 0, e = 0, i = 0, raan = 0, argp = 0, anomaly = 0;  // m and rad; the true anomaly
};
[[nodiscard]] State to_state(const Orbit& o);

// ---- SGP4: the model that belongs to the public orbital elements ---------------------------------------------------------------

struct MeanElements {
  std::string name;
  int catalog_number = 0;
  Time epoch;
  double mean_motion = 0;  // turns a day
  double eccentricity = 0, inclination = 0, raan = 0, argp = 0, mean_anomaly = 0;  // angles in degrees, as published
  double bstar = 0;
};

// Reads CelesTrak's JSON (CCSDS 502.0 names). Throws std::runtime_error with the reason if a value is missing or impossible.
[[nodiscard]] std::vector<MeanElements> read_elements(const std::string& json);

class Sgp4 {
 public:
  explicit Sgp4(const MeanElements& el);
  ~Sgp4();
  Sgp4(Sgp4&&) noexcept;
  Sgp4& operator=(Sgp4&&) noexcept;
  // In TEME. Throws std::runtime_error if the model says the satellite has decayed or the elements are impossible.
  [[nodiscard]] State at(Time t) const;
  [[nodiscard]] Time epoch() const { return epoch_; }

 private:
  struct Record;
  std::unique_ptr<Record> record_;
  Time epoch_;
};

// ---- A published trajectory: CCSDS Orbit Ephemeris Message ---------------------------------------------------------------------

class Ephemeris {
 public:
  // Accepts one object around the Earth in EME2000 and UTC, as NASA publishes for the space station. Throws std::runtime_error.
  static Ephemeris read(std::istream& in);
  // In J2000, by eighth-order Lagrange interpolation. Throws std::out_of_range outside the published times.
  [[nodiscard]] State at(Time t) const;
  [[nodiscard]] Time start() const { return times_.front(); }
  [[nodiscard]] Time stop() const { return times_.back(); }
  [[nodiscard]] const std::vector<Time>& times() const { return times_; }
  [[nodiscard]] const std::vector<State>& states() const { return states_; }
  double mass = 0, drag_area = 0, drag_coefficient = 0;  // from the file's comments; 0 if absent

 private:
  std::vector<Time> times_;
  std::vector<State> states_;
};

}  // namespace spacelab
