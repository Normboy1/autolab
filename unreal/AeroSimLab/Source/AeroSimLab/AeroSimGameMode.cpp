#include "AeroSimGameMode.h"

#include "AeroSimPlayerController.h"
#include "AeroSimWorld.h"
#include "EngineUtils.h"
#include "GameFramework/SpectatorPawn.h"

AAeroSimGameMode::AAeroSimGameMode()
{
	PlayerControllerClass = AAeroSimPlayerController::StaticClass();
	DefaultPawnClass = ASpectatorPawn::StaticClass();
}

void AAeroSimGameMode::StartPlay()
{
	bool bHasWorld = false;
	for (TActorIterator<AAeroSimWorld> It(GetWorld()); It; ++It)
	{
		bHasWorld = true;
	}
	if (!bHasWorld)
	{
		GetWorld()->SpawnActor<AAeroSimWorld>(FVector::ZeroVector, FRotator::ZeroRotator);
	}
	Super::StartPlay();
}
