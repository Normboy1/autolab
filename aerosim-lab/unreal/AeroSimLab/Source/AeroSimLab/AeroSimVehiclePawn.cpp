#include "AeroSimVehiclePawn.h"

#include "Camera/CameraComponent.h"
#include "Components/SceneCaptureComponent2D.h"
#include "Components/StaticMeshComponent.h"
#include "Engine/TextureRenderTarget2D.h"
#include "GameFramework/SpringArmComponent.h"
#include "Materials/MaterialInstanceDynamic.h"

AAeroSimVehiclePawn::AAeroSimVehiclePawn()
{
	PrimaryActorTick.bCanEverTick = false;
	Body = CreateDefaultSubobject<USceneComponent>(TEXT("Body"));
	RootComponent = Body;

	FpvCamera = CreateDefaultSubobject<UCameraComponent>(TEXT("FpvCamera"));
	FpvCamera->SetupAttachment(Body);

	ChaseArm = CreateDefaultSubobject<USpringArmComponent>(TEXT("ChaseArm"));
	ChaseArm->SetupAttachment(Body);
	ChaseArm->TargetArmLength = 350.0f;
	ChaseArm->SocketOffset = FVector(0, 0, 90.0f);
	ChaseArm->bEnableCameraLag = true;
	ChaseArm->bEnableCameraRotationLag = true;
	ChaseArm->CameraLagSpeed = 8.0f;
	ChaseArm->CameraRotationLagSpeed = 6.0f;
	ChaseArm->bDoCollisionTest = false;
	ChaseArm->bInheritPitch = false;
	ChaseArm->bInheritRoll = false;
	ChaseCamera = CreateDefaultSubobject<UCameraComponent>(TEXT("ChaseCamera"));
	ChaseCamera->SetupAttachment(ChaseArm);

	FpvCapture = CreateDefaultSubobject<USceneCaptureComponent2D>(TEXT("FpvCapture"));
	FpvCapture->SetupAttachment(FpvCamera);
	FpvCapture->bCaptureEveryFrame = true;
	FpvCapture->CaptureSource = ESceneCaptureSource::SCS_FinalColorLDR;
	DepthCapture = CreateDefaultSubobject<USceneCaptureComponent2D>(TEXT("DepthCapture"));
	DepthCapture->SetupAttachment(FpvCamera);
	DepthCapture->bCaptureEveryFrame = false;
	DepthCapture->CaptureSource = ESceneCaptureSource::SCS_SceneDepth;
}

UStaticMeshComponent* AAeroSimVehiclePawn::AddPart(const TCHAR* Name, UStaticMesh* Mesh, const FVector& Pos, const FVector& Scale,
                                                   const FLinearColor& Color)
{
	UStaticMeshComponent* C = NewObject<UStaticMeshComponent>(this, Name);
	C->SetStaticMesh(Mesh);
	C->SetupAttachment(Body);
	C->SetRelativeLocation(Pos);
	C->SetRelativeScale3D(Scale);
	C->SetCollisionEnabled(ECollisionEnabled::NoCollision);
	C->RegisterComponent();
	static UMaterialInterface* Base = LoadObject<UMaterialInterface>(nullptr, TEXT("/Engine/BasicShapes/BasicShapeMaterial.BasicShapeMaterial"));
	if (UMaterialInstanceDynamic* M = C->CreateDynamicMaterialInstance(0, Base))
	{
		M->SetVectorParameterValue(TEXT("Color"), Color);
	}
	return C;
}

void AAeroSimVehiclePawn::Build(bool bFixedWing, float ArmLengthM, float FpvFovDeg, float FpvUptiltDeg, FVector FpvMountUE)
{
	UStaticMesh* Cube = LoadObject<UStaticMesh>(nullptr, TEXT("/Engine/BasicShapes/Cube.Cube"));
	UStaticMesh* Cyl = LoadObject<UStaticMesh>(nullptr, TEXT("/Engine/BasicShapes/Cylinder.Cylinder"));
	const FLinearColor Dark(0.05f, 0.05f, 0.06f), Accent(0.95f, 0.45f, 0.05f), White(0.85f, 0.85f, 0.85f);
	if (!bFixedWing)
	{
		const float A = ArmLengthM * 100.0f;
		AddPart(TEXT("Hull"), Cube, FVector::ZeroVector, FVector(A / 140.0f, A / 220.0f, A / 500.0f), Dark);
		AddPart(TEXT("Canopy"), Cube, FVector(A * 0.15f, 0, A * 0.12f), FVector(A / 400.0f, A / 400.0f, A / 800.0f), Accent);
		const float D = A / FMath::Sqrt(2.0f);
		const FVector Hub[4] = {FVector(D, D, 0), FVector(-D, -D, 0), FVector(D, -D, 0), FVector(-D, D, 0)};
		for (int32 i = 0; i < 4; ++i)
		{
			const FVector Mid = Hub[i] * 0.5f;
			UStaticMeshComponent* Arm = AddPart(*FString::Printf(TEXT("Arm%d"), i), Cube, Mid, FVector(A / 100.0f, 0.04f * A / 25.0f, 0.03f * A / 25.0f), Dark);
			Arm->SetRelativeRotation(FRotator(0, FMath::RadiansToDegrees(FMath::Atan2(Hub[i].Y, Hub[i].X)), 0));
			UStaticMeshComponent* Disc = AddPart(*FString::Printf(TEXT("Rotor%d"), i), Cyl, Hub[i] + FVector(0, 0, A * 0.08f),
			                                     FVector(A * 0.65f / 100.0f, A * 0.65f / 100.0f, 0.01f), i < 2 ? Accent : White);
			Disc->SetRenderCustomDepth(false);
			Rotors.Add(Disc);
		}
	}
	else
	{
		AddPart(TEXT("Fuselage"), Cube, FVector::ZeroVector, FVector(1.8f, 0.18f, 0.18f), White);
		AddPart(TEXT("Wing"), Cube, FVector(10, 0, 5), FVector(0.22f, 2.9f, 0.03f), White);
		AddPart(TEXT("Tailplane"), Cube, FVector(-80, 0, 5), FVector(0.15f, 0.8f, 0.02f), White);
		AddPart(TEXT("Fin"), Cube, FVector(-80, 0, 20), FVector(0.15f, 0.02f, 0.3f), Accent);
		UStaticMeshComponent* Prop = AddPart(TEXT("Prop"), Cyl, FVector(92, 0, 0), FVector(0.4f, 0.4f, 0.01f), Dark);
		Prop->SetRelativeRotation(FRotator(90, 0, 0));
		Rotors.Add(Prop);
	}
	RotorAngle.Init(0.0f, Rotors.Num());

	FpvCamera->SetRelativeLocation(FpvMountUE);
	FpvCamera->SetRelativeRotation(FRotator(FpvUptiltDeg, 0, 0));
	FpvCamera->SetFieldOfView(FpvFovDeg);

	FpvTarget = NewObject<UTextureRenderTarget2D>(this);
	FpvTarget->InitAutoFormat(320, 240);                     // small: GTX 1050 Ti friendly
	FpvCapture->TextureTarget = FpvTarget;
	FpvCapture->FOVAngle = FpvFovDeg;
	DepthTarget = NewObject<UTextureRenderTarget2D>(this);
	DepthTarget->RenderTargetFormat = ETextureRenderTargetFormat::RTF_R32f;
	DepthTarget->InitAutoFormat(160, 120);
	DepthCapture->TextureTarget = DepthTarget;
	DepthCapture->FOVAngle = FpvFovDeg;
	SetCameraMode(EAeroSimCameraMode::Chase);
}

void AAeroSimVehiclePawn::SyncFromSim(const FVector& PositionUE, const FQuat& RotationUE, const TArray<float>& RotorRpm, float DeltaSeconds)
{
	SetActorLocationAndRotation(PositionUE, RotationUE);
	for (int32 i = 0; i < Rotors.Num() && i < RotorRpm.Num(); ++i)
	{
		// show a slowed-down spin so the rotor discs read well on screen
		RotorAngle[i] = FMath::Fmod(RotorAngle[i] + RotorRpm[i] * 6.0f * DeltaSeconds * 0.02f, 360.0f);
		Rotors[i]->SetRelativeRotation(Rotors.Num() == 1 ? FRotator(90, 0, RotorAngle[i]) : FRotator(0, RotorAngle[i], 0));
	}
}

void AAeroSimVehiclePawn::SetCameraMode(EAeroSimCameraMode Mode)
{
	FpvCamera->SetActive(Mode == EAeroSimCameraMode::FPV);
	ChaseCamera->SetActive(Mode == EAeroSimCameraMode::Chase);
}

void AAeroSimVehiclePawn::SetCaptureEnabled(bool bRgb, bool bDepth)
{
	FpvCapture->bCaptureEveryFrame = bRgb;
	DepthCapture->bCaptureEveryFrame = bDepth;
}
