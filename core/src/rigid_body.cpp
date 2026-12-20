#include "aerosim/rigid_body.hpp"

namespace aerosim {

StateDerivative rigid_body_derivative(const RigidBodyState& s, const MassProperties& m, const Mat3& inertia_inv,
                                      const Wrench& w) {
  StateDerivative d;
  d.dpos = s.vel;
  d.dvel = (s.q * w.force_body + w.force_world) / m.mass;
  d.dvel.z() += kGravity;
  const double qw = s.q.w(), qx = s.q.x(), qy = s.q.y(), qz = s.q.z();
  const double p = s.omega.x(), q = s.omega.y(), r = s.omega.z();
  d.dq << 0.5 * (-qx * p - qy * q - qz * r), 0.5 * (qw * p + qy * r - qz * q), 0.5 * (qw * q + qz * p - qx * r),
      0.5 * (qw * r + qx * q - qy * p);
  d.domega = inertia_inv * (w.torque_body - s.omega.cross(m.inertia * s.omega));
  return d;
}

namespace {
RigidBodyState advance(const RigidBodyState& s, const StateDerivative& d, double h) {
  RigidBodyState o;
  o.pos = s.pos + h * d.dpos;
  o.vel = s.vel + h * d.dvel;
  Eigen::Vector4d qv(s.q.w(), s.q.x(), s.q.y(), s.q.z());
  qv += h * d.dq;
  o.q = Quat(qv[0], qv[1], qv[2], qv[3]);   // not normalised inside the step (same as flightsim)
  o.omega = s.omega + h * d.domega;
  return o;
}
}  // namespace

Vec3 rk4_step(RigidBodyState& s, const MassProperties& m, const WrenchFn& loads, double dt) {
  const Mat3 inv = m.inertia.inverse();
  auto f = [&](const RigidBodyState& x) { return rigid_body_derivative(x, m, inv, loads(x)); };
  const StateDerivative k1 = f(s);
  const StateDerivative k2 = f(advance(s, k1, 0.5 * dt));
  const StateDerivative k3 = f(advance(s, k2, 0.5 * dt));
  const StateDerivative k4 = f(advance(s, k3, dt));
  const Vec3 v0 = s.vel;
  s.pos += dt / 6.0 * (k1.dpos + 2 * k2.dpos + 2 * k3.dpos + k4.dpos);
  s.vel += dt / 6.0 * (k1.dvel + 2 * k2.dvel + 2 * k3.dvel + k4.dvel);
  Eigen::Vector4d qv(s.q.w(), s.q.x(), s.q.y(), s.q.z());
  qv += dt / 6.0 * (k1.dq + 2 * k2.dq + 2 * k3.dq + k4.dq);
  qv.normalize();
  s.q = Quat(qv[0], qv[1], qv[2], qv[3]);
  s.omega += dt / 6.0 * (k1.domega + 2 * k2.domega + 2 * k3.domega + k4.domega);
  return (s.vel - v0) / dt;
}

}  // namespace aerosim
