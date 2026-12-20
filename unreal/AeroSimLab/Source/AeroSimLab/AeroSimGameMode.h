#pragma once
#include "CoreMinimal.h"
#include "GameFramework/GameModeBase.h"
#include "AeroSimGameMode.generated.h"

/** Spawns the simulation world (if the level has none), the vehicle pawns and the engineering UI. */
UCLASS()
class AEROSIMLAB_API AAeroSimGameMode : public AGameModeBase
{
	GENERATED_BODY()
public:
	AAeroSimGameMode();
	virtual void StartPlay() override;
};
