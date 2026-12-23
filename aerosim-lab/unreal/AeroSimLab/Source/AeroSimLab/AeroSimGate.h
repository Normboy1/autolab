#pragma once
#include "CoreMinimal.h"
#include "GameFramework/Actor.h"
#include "AeroSimGate.generated.h"

class UStaticMeshComponent;

/**
 * A racing gate you can place, move and rotate in the Unreal Editor.  When a level contains
 * AeroSim gates, AAeroSimWorld builds the track from them (ordered by GateIndex) instead of the
 * scenario's track file.  The actor's forward (X) axis is the fly-through direction.
 */
UCLASS(Blueprintable)
class AEROSIMLAB_API AAeroSimGate : public AActor
{
	GENERATED_BODY()
public:
	AAeroSimGate();
	virtual void OnConstruction(const FTransform& Transform) override;

	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Gate") int32 GateIndex = 0;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Gate", meta = (ClampMin = "0.3", Units = "Meters")) float Width = 1.6f;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Gate", meta = (ClampMin = "0.3", Units = "Meters")) float Height = 1.6f;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Gate", meta = (ClampMin = "0.02", Units = "Meters")) float Frame = 0.15f;
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Gate") FLinearColor LightColor = FLinearColor(0.1f, 0.75f, 1.0f);
	UPROPERTY(EditAnywhere, BlueprintReadWrite, Category = "Gate") bool bIlluminated = true;
	/** Optional material with "Color" and "Emissive" parameters for the LED strips. */
	UPROPERTY(EditAnywhere, Category = "Gate") TObjectPtr<UMaterialInterface> EmissiveMaterial;

	/** Highlight as the next gate to fly (racing HUD). */
	void SetHighlighted(bool bOn);

private:
	void Rebuild();
	UPROPERTY() TArray<TObjectPtr<UStaticMeshComponent>> Bars;
	UPROPERTY() TArray<TObjectPtr<UStaticMeshComponent>> Leds;
	UPROPERTY() TObjectPtr<USceneComponent> Root;
};
