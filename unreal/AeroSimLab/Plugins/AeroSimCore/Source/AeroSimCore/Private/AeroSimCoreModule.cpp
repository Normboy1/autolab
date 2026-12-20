#include "AeroSimCoreModule.h"

#include "HAL/PlatformMisc.h"
#include "Misc/Paths.h"

void FAeroSimCoreModule::StartupModule()
{
	// The core reads AEROSIM_DATA to find vehicles/, tracks/, arenas/, scenarios/.
	// Packaged builds stage the data folder as Content/AeroSimData (see README).
	const FString Staged = FPaths::Combine(FPaths::ProjectContentDir(), TEXT("AeroSimData"));
	const FString Dir = FPaths::DirectoryExists(Staged) ? Staged : FString(TEXT(AEROSIM_DATA_DIR));
	if (FPlatformMisc::GetEnvironmentVariable(TEXT("AEROSIM_DATA")).IsEmpty())
	{
		FPlatformMisc::SetEnvironmentVar(TEXT("AEROSIM_DATA"), *Dir);
	}
}

IMPLEMENT_MODULE(FAeroSimCoreModule, AeroSimCore)
