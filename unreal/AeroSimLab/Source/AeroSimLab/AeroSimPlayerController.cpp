#include "AeroSimPlayerController.h"

#include "AeroSimCoreIncludes.h"
#include "AeroSimWorld.h"
#include "EnhancedInputComponent.h"
#include "EnhancedInputSubsystems.h"
#include "EnhancedPlayerInput.h"
#include "Engine/GameViewportClient.h"
#include "EngineUtils.h"
#include "Framework/Application/SlateApplication.h"
#include "GameFramework/SpectatorPawn.h"
#include "InputAction.h"
#include "InputMappingContext.h"
#include "InputModifiers.h"
#include "UI/SAeroSimShell.h"

UInputAction* AAeroSimPlayerController::MakeAction(const TCHAR* Name, bool bAxis)
{
	UInputAction* A = NewObject<UInputAction>(this, Name);
	A->ValueType = bAxis ? EInputActionValueType::Axis1D : EInputActionValueType::Boolean;
	return A;
}

void AAeroSimPlayerController::MapAxis(UInputAction* A, const FKey& Key, bool bNegate)
{
	FEnhancedActionKeyMapping& M = Mapping->MapKey(A, Key);
	if (bNegate) M.Modifiers.Add(NewObject<UInputModifierNegate>(this));
}

void AAeroSimPlayerController::SetupInputComponent()
{
	Super::SetupInputComponent();
	Mapping = NewObject<UInputMappingContext>(this, TEXT("AeroSimFlight"));
	ThrottleAction = MakeAction(TEXT("Throttle"), true);
	RollAction = MakeAction(TEXT("Roll"), true);
	PitchAction = MakeAction(TEXT("Pitch"), true);
	YawAction = MakeAction(TEXT("Yaw"), true);
	// keyboard
	MapAxis(ThrottleAction, EKeys::W, false);
	MapAxis(ThrottleAction, EKeys::S, true);
	MapAxis(YawAction, EKeys::D, false);
	MapAxis(YawAction, EKeys::A, true);
	MapAxis(PitchAction, EKeys::Down, false);     // stick back / nose up
	MapAxis(PitchAction, EKeys::Up, true);
	MapAxis(RollAction, EKeys::Right, false);
	MapAxis(RollAction, EKeys::Left, true);
	// gamepad, mode 2
	MapAxis(ThrottleAction, EKeys::Gamepad_LeftY, false);
	MapAxis(YawAction, EKeys::Gamepad_LeftX, false);
	MapAxis(PitchAction, EKeys::Gamepad_RightY, true);
	MapAxis(RollAction, EKeys::Gamepad_RightX, false);
	// FPV radio as a USB joystick (Raw Input plugin, Windows): AETR channel order
	MapAxis(RollAction, FKey(TEXT("GenericUSBController_Axis1")), false);
	MapAxis(PitchAction, FKey(TEXT("GenericUSBController_Axis2")), false);
	MapAxis(ThrottleAction, FKey(TEXT("GenericUSBController_Axis3")), false);
	MapAxis(YawAction, FKey(TEXT("GenericUSBController_Axis4")), false);

	if (UEnhancedInputLocalPlayerSubsystem* Sub = ULocalPlayer::GetSubsystem<UEnhancedInputLocalPlayerSubsystem>(GetLocalPlayer()))
	{
		Sub->AddMappingContext(Mapping, 0);
	}
	// discrete keys go through the classic key bindings (no assets needed either)
	InputComponent->BindKey(EKeys::C, IE_Pressed, this, &AAeroSimPlayerController::CycleCamera);
	InputComponent->BindKey(EKeys::M, IE_Pressed, this, &AAeroSimPlayerController::CycleFlightMode);
	InputComponent->BindKey(EKeys::Tab, IE_Pressed, this, &AAeroSimPlayerController::ToggleUI);
	InputComponent->BindKey(EKeys::P, IE_Pressed, this, &AAeroSimPlayerController::OnPause);
	InputComponent->BindKey(EKeys::R, IE_Pressed, this, &AAeroSimPlayerController::OnReset);
	InputComponent->BindKey(EKeys::RightBracket, IE_Pressed, this, &AAeroSimPlayerController::OnFaster);
	InputComponent->BindKey(EKeys::LeftBracket, IE_Pressed, this, &AAeroSimPlayerController::OnSlower);
	InputComponent->BindKey(EKeys::G, IE_Pressed, this, &AAeroSimPlayerController::OnAutopilot);
	InputComponent->BindKey(EKeys::V, IE_Pressed, this, &AAeroSimPlayerController::OnReplay);
	InputComponent->BindKey(EKeys::F2, IE_Pressed, this, &AAeroSimPlayerController::OnToggleMode);
	InputComponent->BindKey(EKeys::F5, IE_Pressed, this, &AAeroSimPlayerController::OnToggleDepth);
}

void AAeroSimPlayerController::BeginPlay()
{
	Super::BeginPlay();
	for (TActorIterator<AAeroSimWorld> It(GetWorld()); It; ++It) { SimWorld = *It; break; }
	Pilot = new aerosim::GatePilot();
	if (GEngine && GEngine->GameViewport)
	{
		Shell = SNew(SAeroSimShell).World(SimWorld).Controller(this);
		GEngine->GameViewport->AddViewportWidgetContent(Shell.ToSharedRef(), 10);
	}
	bShowMouseCursor = true;
	FInputModeGameAndUI Mode;
	Mode.SetHideCursorDuringCapture(false);
	SetInputMode(Mode);
}

void AAeroSimPlayerController::EndPlay(const EEndPlayReason::Type Reason)
{
	if (Shell.IsValid() && GEngine && GEngine->GameViewport) GEngine->GameViewport->RemoveViewportWidgetContent(Shell.ToSharedRef());
	delete static_cast<aerosim::GatePilot*>(Pilot);
	Pilot = nullptr;
	Super::EndPlay(Reason);
}

void AAeroSimPlayerController::AttachToVehicle()
{
	if (!SimWorld || SimWorld->NumVehicles() == 0) return;
	AAeroSimVehiclePawn* P = SimWorld->GetVehiclePawn(0);
	if (!P || P == AttachedPawn.Get()) return;
	AttachedPawn = P;
	if (CameraMode == EAeroSimCameraMode::Observer) CameraMode = EAeroSimCameraMode::Chase;
	Possess(P);
	P->SetCameraMode(CameraMode);
}

void AAeroSimPlayerController::PlayerTick(float DeltaTime)
{
	Super::PlayerTick(DeltaTime);
	if (!SimWorld || !SimWorld->GetSim()) return;
	if (!AttachedPawn.IsValid() && CameraMode != EAeroSimCameraMode::Observer) AttachToVehicle();

	aerosim::Simulation& Sim = *SimWorld->GetSim();
	if (Sim.num_vehicles() == 0) return;
	UEnhancedPlayerInput* In = Cast<UEnhancedPlayerInput>(PlayerInput);
	if (!In) return;
	const float Thr = In->GetActionValue(ThrottleAction).Get<float>();
	aerosim::PilotInput Pi;
	Pi.throttle = FMath::Clamp(0.5f + 0.5f * Thr, 0.0f, 1.0f);   // centred stick = hover in alt-hold
	Pi.roll = FMath::Clamp(In->GetActionValue(RollAction).Get<float>(), -1.0f, 1.0f);
	Pi.pitch = FMath::Clamp(In->GetActionValue(PitchAction).Get<float>(), -1.0f, 1.0f);
	Pi.yaw = FMath::Clamp(In->GetActionValue(YawAction).Get<float>(), -1.0f, 1.0f);
	aerosim::VehicleSlot& Slot = Sim.slot(0);
	Slot.input = Pi;
	if (bAutopilot && Pilot && !Sim.track.gates.empty() && Slot.vehicle->type() == aerosim::VehicleType::Multirotor)
	{
		static_cast<aerosim::GatePilot*>(Pilot)->update(Sim, 0);
	}
}

void AAeroSimPlayerController::CycleCamera()
{
	if (!SimWorld) return;
	CameraMode = CameraMode == EAeroSimCameraMode::Chase ? EAeroSimCameraMode::FPV
	           : CameraMode == EAeroSimCameraMode::FPV  ? EAeroSimCameraMode::Observer
	                                                    : EAeroSimCameraMode::Chase;
	if (CameraMode == EAeroSimCameraMode::Observer)
	{
		// free-moving observer: a spectator pawn (WASD + mouse, E/Q up/down); the drone keeps its last sticks
		const FVector Loc = AttachedPawn.IsValid() ? AttachedPawn->GetActorLocation() + FVector(-800, 0, 400) : FVector(0, 0, 500);
		if (!ObserverPawn) ObserverPawn = GetWorld()->SpawnActor<ASpectatorPawn>(Loc, FRotator(-20, 0, 0));
		else ObserverPawn->SetActorLocation(Loc);
		Possess(ObserverPawn);
		AttachedPawn = nullptr;
	}
	else
	{
		AttachedPawn = nullptr;
		AttachToVehicle();
		if (AttachedPawn.IsValid()) AttachedPawn->SetCameraMode(CameraMode);
	}
}

void AAeroSimPlayerController::CycleFlightMode()
{
	if (!SimWorld || !SimWorld->GetSim() || SimWorld->GetSim()->num_vehicles() == 0) return;
	aerosim::VehicleSlot& S = SimWorld->GetSim()->slot(0);
	using aerosim::FlightMode;
	if (S.vehicle->type() == aerosim::VehicleType::Multirotor)
	{
		S.mode = S.mode == FlightMode::AltHold ? FlightMode::Angle : S.mode == FlightMode::Angle ? FlightMode::Rate : FlightMode::AltHold;
	}
	else
	{
		S.mode = S.mode == FlightMode::Stabilized ? FlightMode::Manual : S.mode == FlightMode::Manual ? FlightMode::Autopilot : FlightMode::Stabilized;
	}
	bAutopilot = false;
	SimWorld->SetPlayerOnMission(false);     // you have the sticks now
	S.external_actuators = false;
}

void AAeroSimPlayerController::ToggleUI()
{
	bUIVisible = !bUIVisible;
	if (Shell.IsValid()) Shell->SetVisibility(bUIVisible ? EVisibility::SelfHitTestInvisible : EVisibility::Collapsed);
	bShowMouseCursor = bUIVisible;
	if (bUIVisible) SetInputMode(FInputModeGameAndUI());
	else SetInputMode(FInputModeGameOnly());
}

void AAeroSimPlayerController::OnPause() { if (SimWorld) SimWorld->TogglePause(); }
void AAeroSimPlayerController::OnReset() { if (SimWorld) SimWorld->ResetSimulation(); }
void AAeroSimPlayerController::OnFaster() { if (SimWorld) SimWorld->SetTimeScale(FMath::Min(SimWorld->GetTimeScale() * 2.0f, 16.0f)); }
void AAeroSimPlayerController::OnSlower() { if (SimWorld) SimWorld->SetTimeScale(FMath::Max(SimWorld->GetTimeScale() * 0.5f, 0.0625f)); }
void AAeroSimPlayerController::OnAutopilot()
{
	bAutopilot = !bAutopilot;
	// open world: the same key hands your vehicle to (or takes it back from) its mission
	if (SimWorld && SimWorld->HasMission(0)) SimWorld->SetPlayerOnMission(bAutopilot);
}
void AAeroSimPlayerController::OnReplay() { if (SimWorld) SimWorld->SetReplay(!SimWorld->IsReplaying()); }
void AAeroSimPlayerController::OnToggleMode()
{
	if (!SimWorld) return;
	// cycle general -> open world -> racing
	if (SimWorld->IsRacingMode()) SimWorld->SetRacingMode(false);
	else if (SimWorld->IsOpenWorld()) SimWorld->SetRacingMode(true);
	else SimWorld->SetOpenWorld();
	AttachedPawn = nullptr;
	if (Shell.IsValid()) Shell->RefreshScene();
}
void AAeroSimPlayerController::OnToggleDepth()
{
	bDepth = !bDepth;
	if (AttachedPawn.IsValid()) AttachedPawn->SetCaptureEnabled(true, bDepth);
}
