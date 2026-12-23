#pragma once
#include <functional>

#include "math.hpp"

namespace aerosim {

struct RigidBodyState {
  Vec3 pos = Vec3::Zero();      // NED, m
  Vec3 vel = Vec3::Zero();      // NED, m/s
  Quat q = Quat::Identity();    // body -> world
  Vec3 omega = Vec3::Zero();    // body rates p, q, r (rad/s)
};

struct MassProperties {
  double mass = 1.0;                         // kg
  Mat3 inertia = Mat3::Identity() * 0.01;    // kg m^2, body axes (off-diagonal allowed, e.g. Jxz)
};

/// External loads on the body, excluding gravity (the integrator adds it).
struct Wrench {
  Vec3 force_body = Vec3::Zero();
  Vec3 force_world = Vec3::Zero();
  Vec3 torque_body = Vec3::Zero();
};

/// Loads as a function of the (intermediate) state: evaluated at each RK4 stage.
using WrenchFn = std::function<Wrench(const RigidBodyState&)>;

struct StateDerivative {
  Vec3 dpos, dvel;
  Eigen::Vector4d dq;   // (w, x, y, z)
  Vec3 domega;
};

/// d/dt of the state: Newton in the world frame, Euler's equations in the body frame.
StateDerivative rigid_body_derivative(const RigidBodyState& s, const MassProperties& m, const Mat3& inertia_inv,
                                      const Wrench& w);

/// One classical RK4 step.  Returns the world-frame acceleration of the step
/// (average, for IMU simulation).
Vec3 rk4_step(RigidBodyState& s, const MassProperties& m, const WrenchFn& loads, double dt);

}  // namespace aerosim
