// Compiles the engine-independent core library (repo/core/src) into this module.
// Nothing here may include Unreal headers: the core stays standalone.
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4100 4127 4189 4244 4267 4456 4458 4459 4701 4702 4996)
#endif
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wshadow"
#pragma clang diagnostic ignored "-Wunused-parameter"
#endif

#include "../../../../../../../core/src/rigid_body.cpp"
#include "../../../../../../../core/src/environment.cpp"
#include "../../../../../../../core/src/propulsion.cpp"
#include "../../../../../../../core/src/vehicle.cpp"
#include "../../../../../../../core/src/control.cpp"
#include "../../../../../../../core/src/sensors.cpp"
#include "../../../../../../../core/src/terrain.cpp"
#include "../../../../../../../core/src/scene.cpp"
#include "../../../../../../../core/src/scenery.cpp"
#include "../../../../../../../core/src/cinematic.cpp"
#include "../../../../../../../core/src/racing.cpp"
#include "../../../../../../../core/src/telemetry.cpp"
#include "../../../../../../../core/src/simulation.cpp"
#include "../../../../../../../core/src/config.cpp"
#include "../../../../../../../core/src/autopilot.cpp"
#include "../../../../../../../core/src/mavlink.cpp"
#include "../../../../../../../core/src/mavlink_bridge.cpp"
// net.cpp (sockets) is compiled in AeroSimCoreNet.cpp, which wraps the Windows headers.

#if defined(__clang__)
#pragma clang diagnostic pop
#endif
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
