#pragma once
#include "CoreMinimal.h"
#include "GameFramework/Pawn.h"
#include "AeroSimVehiclePawn.generated.h"

class UCameraComponent;
class USpringArmComponent;
class USceneCaptureComponent2D;
class UStaticMeshComponent;
class UTextureRenderTarget2D;

UENUM(BlueprintType)
enum class EAeroSimCameraMode : uint8 { FPV, Chase, Observer };

/** Visual stand-in for one simulated vehicle.  Its transform comes from the core every frame. */
UCLASS()
class AEROSIMLAB_API AAeroSimVehiclePawn : public APawn
{
	GENERATED_BODY()
public:
	AAeroSimVehiclePawn();
	void Build(bool bFixedWing, float ArmLengthM, float FpvFovDeg, float FpvUptiltDeg, FVector FpvMountUE);
	void SyncFromSim(const FVector& PositionUE, const FQuat& RotationUE, const TArray<float>& RotorRpm, float DeltaSeconds);
	void SetCameraMode(EAeroSimCameraMode Mode);
	void SetCaptureEnabled(bool bRgb, bool bDepth);

	UPROPERTY(VisibleAnywhere) TObjectPtr<UCameraComponent> FpvCamera;
	UPROPERTY(VisibleAnywhere) TObjectPtr<USpringArmComponent> ChaseArm;
	UPROPERTY(VisibleAnywhere) TObjectPtr<UCameraComponent> ChaseCamera;
	UPROPERTY(VisibleAnywhere) TObjectPtr<USceneCaptureComponent2D> FpvCapture;
	UPROPERTY(VisibleAnywhere) TObjectPtr<USceneCaptureComponent2D> DepthCapture;
	UPROPERTY() TObjectPtr<UTextureRenderTarget2D> FpvTarget;
	UPROPERTY() TObjectPtr<UTextureRenderTarget2D> DepthTarget;
	int32 VehicleIndex = 0;

private:
	UStaticMeshComponent* AddPart(const TCHAR* Name, UStaticMesh* Mesh, const FVector& Pos, const FVector& Scale, const FLinearColor& Color);
	UPROPERTY() TObjectPtr<USceneComponent> Body;
	UPROPERTY() TArray<TObjectPtr<UStaticMeshComponent>> Rotors;
	TArray<float> RotorAngle;
};
