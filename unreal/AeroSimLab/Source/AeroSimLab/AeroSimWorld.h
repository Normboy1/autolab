#pragma once
#include "CoreMinimal.h"
#include "GameFramework/Actor.h"
#include "AeroSimWorld.generated.h"

namespace aerosim { class Simulation; }
class AAeroSimVehiclePawn;
class AAeroSimGate;
class UStaticMeshComponent;
class ADirectionalLight;
class ASkyLight;
class AExponentialHeightFog;

/**
 * Bridge between the engine-independent core (aerosim::Simulation) and Unreal.
 * Owns the simulation, steps it on the fixed-timestep clock, mirrors the core's
 * scene (arena, airfield, gates) into mesh components, drives the vehicle pawns,
 * applies weather to the lights and fog, and draws flown trajectories.
 */
UCLASS()
class AEROSIMLAB_API AAeroSimWorld : public AActor
{
	GENERATED_BODY()
public:
	AAeroSimWorld();
	virtual void BeginPlay() override;
	virtual void EndPlay(const EEndPlayReason::Type Reason) override;
	virtual void Tick(float DeltaSeconds) override;

	/** Scenario for each mode, relative to the repository's data/ folder. */
	UPROPERTY(EditAnywhere, Category = "AeroSim") FString GeneralScenario = TEXT("scenarios/general_airfield.json");
	UPROPERTY(EditAnywhere, Category = "AeroSim") FString RacingScenario = TEXT("scenarios/racing_aigp.json");
	UPROPERTY(EditAnywhere, Category = "AeroSim") bool bStartInRacingMode = true;
	/** When the level contains AeroSim Gate actors, use them as the track (edit gates in the level editor). */
	UPROPERTY(EditAnywhere, Category = "AeroSim") bool bUseLevelGates = true;
	UPROPERTY(EditAnywhere, Category = "AeroSim") bool bDrawTrajectories = true;
	UPROPERTY(EditAnywhere, Category = "AeroSim", meta = (ClampMin = "100")) int32 TrajectoryPoints = 3000;
	/** Optional material with "Color" and "Emissive" parameters (glowing gate LEDs and arena lights). */
	UPROPERTY(EditAnywhere, Category = "AeroSim|Rendering") TObjectPtr<UMaterialInterface> EmissiveMaterial;
	/** Gate track file for the editor buttons below. */
	UPROPERTY(EditAnywhere, Category = "AeroSim|Editor") FString TrackFile = TEXT("tracks/aigp_circuit.json");

	/** Spawn movable AeroSim Gate actors in the level from TrackFile. */
	UFUNCTION(CallInEditor, Category = "AeroSim|Editor") void ImportTrackIntoLevel();
	/** Write the level's AeroSim Gate actors back to TrackFile (JSON). */
	UFUNCTION(CallInEditor, Category = "AeroSim|Editor") void ExportLevelGatesToTrack();

	// ------------------------------------------------------------ runtime API (UI, input)
	bool LoadScenario(const FString& RelativePath, FString& OutError);
	void SetRacingMode(bool bRacing);
	bool IsRacingMode() const { return bRacingMode; }
	void TogglePause();
	bool IsPaused() const;
	void ResetSimulation();
	void SetTimeScale(float Scale);
	float GetTimeScale() const;
	void SetWeatherPreset(const FString& Preset);
	void SetWind(float NorthMs, float EastMs);
	void SetTimeOfDay(float Hours);
	void SetReplay(bool bOn);
	bool IsReplaying() const { return bReplay; }
	void SetReplayTime(double T) { ReplayTime = T; }
	double GetReplayTime() const { return ReplayTime; }
	aerosim::Simulation* GetSim() const { return Sim; }
	AAeroSimVehiclePawn* GetVehiclePawn(int32 Index) const { return VehiclePawns.IsValidIndex(Index) ? VehiclePawns[Index] : nullptr; }
	int32 NumVehicles() const { return VehiclePawns.Num(); }
	FString LastError;

private:
	void BuildSceneVisuals();
	void ClearSceneVisuals();
	void SpawnVehiclePawns();
	void ApplyWeather();
	void ApplyLevelGates();
	void SyncVehicles(float DeltaSeconds);
	void DrawTrajectories() const;

	aerosim::Simulation* Sim = nullptr;
	bool bRacingMode = true;
	bool bReplay = false;
	double ReplayTime = 0.0;
	UPROPERTY() TArray<TObjectPtr<UStaticMeshComponent>> SceneMeshes;
	UPROPERTY() TArray<TObjectPtr<AAeroSimVehiclePawn>> VehiclePawns;
	UPROPERTY() TObjectPtr<UStaticMeshComponent> Ground;
	UPROPERTY() TObjectPtr<ADirectionalLight> Sun;
	UPROPERTY() TObjectPtr<ASkyLight> Sky;
	UPROPERTY() TObjectPtr<AExponentialHeightFog> Fog;
	TArray<TArray<FVector>> Trails;
};
