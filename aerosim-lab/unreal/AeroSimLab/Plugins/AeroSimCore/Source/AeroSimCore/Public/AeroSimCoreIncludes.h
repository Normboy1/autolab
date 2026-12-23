#pragma once
// Include the engine-independent AeroSim headers from Unreal code.  Unreal
// defines macros (check, verify, PI, ...) that clash with third-party code, so
// they are parked while Eigen and the AeroSim headers are parsed.
#include "CoreMinimal.h"

THIRD_PARTY_INCLUDES_START
#pragma push_macro("check")
#pragma push_macro("verify")
#pragma push_macro("PI")
#undef check
#undef verify
#undef PI
#include "aerosim/autopilot.hpp"
#include "aerosim/config.hpp"
#include "aerosim/mavlink_bridge.hpp"
#include "aerosim/simulation.hpp"
#pragma pop_macro("PI")
#pragma pop_macro("verify")
#pragma pop_macro("check")
THIRD_PARTY_INCLUDES_END
