#pragma once
#include "CoreMinimal.h"
#include "GameFramework/PlayerController.h"
#include "AeroSimVehiclePawn.h"
#include "AeroSimPlayerController.generated.h"

class AAeroSimWorld;
class SAeroSimShell;
class UInputAction;
class UInputMappingContext;

/**
 * Manual flight (keyboard, gamepad, FPV radio through Raw Input), camera switching
 * (FPV / chase / free observer) and the engineering UI.  All input actions and mappings
 * are created in C++, so the project needs no input assets.
 *
 *   Keyboard   W/S throttle (climb / descend in alt-hold)   A/D yaw   arrows pitch / roll
 *   Gamepad    left stick throttle + yaw, right stick pitch + roll (mode 2)
 *   RC radio   Raw Input axes 1-4 (see README: set your radio's vendor / product id)
 *   C camera   M flight mode   P pause   R reset   [ ] slower / faster   G reference autopilot
 *   Tab UI     F2 general / racing mode   V replay   F5 depth capture on/off
 */
UCLASS()
class AEROSIMLAB_API AAeroSimPlayerController : public APlayerController
{
	GENERATED_BODY()
public:
	virtual void BeginPlay() override;
	virtual void PlayerTick(float DeltaTime) override;
	virtual void SetupInputComponent() override;
	virtual void EndPlay(const EEndPlayReason::Type Reason) override;

private:
	UInputAction* MakeAction(const TCHAR* Name, bool bAxis);
	void MapAxis(UInputAction* A, const FKey& Key, bool bNegate);
	void CycleCamera();
	void CycleFlightMode();
	void ToggleUI();
	void AttachToVehicle();
	void OnPause();
	void OnReset();
	void OnFaster();
	void OnSlower();
	void OnAutopilot();
	void OnReplay();
	void OnToggleMode();
	void OnToggleDepth();

	UPROPERTY() TObjectPtr<UInputMappingContext> Mapping;
	UPROPERTY() TObjectPtr<UInputAction> ThrottleAction;
	UPROPERTY() TObjectPtr<UInputAction> RollAction;
	UPROPERTY() TObjectPtr<UInputAction> PitchAction;
	UPROPERTY() TObjectPtr<UInputAction> YawAction;
	UPROPERTY() TObjectPtr<AAeroSimWorld> SimWorld;
	UPROPERTY() TObjectPtr<APawn> ObserverPawn;
	TSharedPtr<SAeroSimShell> Shell;
	EAeroSimCameraMode CameraMode = EAeroSimCameraMode::Chase;
	bool bUIVisible = true;
	bool bAutopilot = false;
	bool bDepth = false;
	TWeakObjectPtr<AAeroSimVehiclePawn> AttachedPawn;
	void* Pilot = nullptr;   // aerosim::GatePilot (kept out of the reflected header)
};
