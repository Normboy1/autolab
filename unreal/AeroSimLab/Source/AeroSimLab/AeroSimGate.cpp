#include "AeroSimGate.h"

#include "Components/StaticMeshComponent.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "UObject/ConstructorHelpers.h"

namespace
{
UStaticMesh* CubeMesh()
{
	static UStaticMesh* Mesh = LoadObject<UStaticMesh>(nullptr, TEXT("/Engine/BasicShapes/Cube.Cube"));
	return Mesh;
}
UMaterialInterface* BasicMaterial()
{
	static UMaterialInterface* M = LoadObject<UMaterialInterface>(nullptr, TEXT("/Engine/BasicShapes/BasicShapeMaterial.BasicShapeMaterial"));
	return M;
}
}

AAeroSimGate::AAeroSimGate()
{
	PrimaryActorTick.bCanEverTick = false;
	Root = CreateDefaultSubobject<USceneComponent>(TEXT("Root"));
	RootComponent = Root;
	for (int32 i = 0; i < 4; ++i)
	{
		UStaticMeshComponent* Bar = CreateDefaultSubobject<UStaticMeshComponent>(*FString::Printf(TEXT("Bar%d"), i));
		Bar->SetupAttachment(Root);
		Bar->SetCollisionEnabled(ECollisionEnabled::QueryOnly);   // collisions are judged by the core, not Chaos
		Bars.Add(Bar);
		UStaticMeshComponent* Led = CreateDefaultSubobject<UStaticMeshComponent>(*FString::Printf(TEXT("Led%d"), i));
		Led->SetupAttachment(Root);
		Led->SetCollisionEnabled(ECollisionEnabled::NoCollision);
		Led->SetCastShadow(false);
		Leds.Add(Led);
	}
}

void AAeroSimGate::OnConstruction(const FTransform& Transform)
{
	Super::OnConstruction(Transform);
	Rebuild();
}

void AAeroSimGate::Rebuild()
{
	// Unreal units: cm.  Cube mesh is 100 cm, so scale = metres.
	const float W = Width, H = Height, F = Frame, D = 0.15f, S = 0.06f;
	const FVector BarPos[4] = {FVector(0, 0, (H + F) * 50), FVector(0, 0, -(H + F) * 50), FVector(0, -(W + F) * 50, 0), FVector(0, (W + F) * 50, 0)};
	const FVector BarScale[4] = {FVector(D, W + 2 * F, F), FVector(D, W + 2 * F, F), FVector(D, F, H), FVector(D, F, H)};
	const FVector LedPos[4] = {FVector(-(D / 2 + 0.01f) * 100, 0, (H / 2 + S) * 100), FVector(-(D / 2 + 0.01f) * 100, 0, -(H / 2 + S) * 100),
	                           FVector(-(D / 2 + 0.01f) * 100, -(W / 2 + S) * 100, 0), FVector(-(D / 2 + 0.01f) * 100, (W / 2 + S) * 100, 0)};
	const FVector LedScale[4] = {FVector(0.02f, W, S), FVector(0.02f, W, S), FVector(0.02f, S, H), FVector(0.02f, S, H)};
	for (int32 i = 0; i < 4; ++i)
	{
		Bars[i]->SetStaticMesh(CubeMesh());
		Bars[i]->SetRelativeLocation(BarPos[i]);
		Bars[i]->SetRelativeScale3D(BarScale[i]);
		if (UMaterialInstanceDynamic* M = Bars[i]->CreateDynamicMaterialInstance(0, BasicMaterial()))
		{
			M->SetVectorParameterValue(TEXT("Color"), FLinearColor(0.08f, 0.08f, 0.09f));
		}
		Leds[i]->SetStaticMesh(CubeMesh());
		Leds[i]->SetRelativeLocation(LedPos[i]);
		Leds[i]->SetRelativeScale3D(LedScale[i]);
		Leds[i]->SetVisibility(bIlluminated);
		UMaterialInterface* Base = EmissiveMaterial ? EmissiveMaterial.Get() : BasicMaterial();
		if (UMaterialInstanceDynamic* M = Leds[i]->CreateDynamicMaterialInstance(0, Base))
		{
			M->SetVectorParameterValue(TEXT("Color"), LightColor);
			M->SetScalarParameterValue(TEXT("Emissive"), 20.0f);
		}
	}
}

void AAeroSimGate::SetHighlighted(bool bOn)
{
	const FLinearColor C = bOn ? FLinearColor(1.0f, 0.8f, 0.1f) : LightColor;
	for (UStaticMeshComponent* Led : Leds)
	{
		if (UMaterialInstanceDynamic* M = Cast<UMaterialInstanceDynamic>(Led->GetMaterial(0)))
		{
			M->SetVectorParameterValue(TEXT("Color"), C);
		}
	}
}
