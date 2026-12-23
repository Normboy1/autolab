// Sockets for the MAVLink bridges (core/src/net.cpp).  On Windows the Winsock
// headers must be wrapped so they do not clash with Unreal's own Windows types.
#include "CoreMinimal.h"

#if PLATFORM_WINDOWS
#include "Windows/AllowWindowsPlatformTypes.h"
#include "Windows/PreWindowsApi.h"
#endif

#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4100 4244 4267 4456 4458 4459 4996)
#endif

#include "../../../../../../../core/src/net.cpp"

#if defined(_MSC_VER)
#pragma warning(pop)
#endif

#if PLATFORM_WINDOWS
#include "Windows/PostWindowsApi.h"
#include "Windows/HideWindowsPlatformTypes.h"
#endif
