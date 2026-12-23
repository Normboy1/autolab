#pragma once
#include "CoreMinimal.h"
#include "GameFramework/Actor.h"
#include "AeroSimWorld.generated.h"

namespace aerosim { class Simulation; class Px4SitlBridge; class GcsBridge; class WaypointPilot; }
class AAeroSimVehiclePawn;
class AAeroSimGate;
class UStaticMeshComponent;
class UProceduralMeshComponent;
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
	/** Miles of terrain, a town, roads, forests and lakes; the vehicles fly long missions. */
	UPROPERTY(EditAnywhere, Category = "AeroSim") FString OpenWorldScenario = TEXT("scenarios/general_open_world.json");
	/** Fly the missions written in the scenario (every vehicle but yours, unless you turn your autopilot on). */
	UPROPERTY(EditAnywhere, Category = "AeroSim") bool bFlyMissions = true;
	UPROPERTY(EditAnywhere, Category = "AeroSim") bool bStartInRacingMode = true;
	/** When the level contains AeroSim Gate actors, use them as the track (edit gates in the level editor). */
	UPROPERTY(EditAnywhere, Category = "AeroSim") bool bUseLevelGates = true;
	UPROPERTY(EditAnywhere, Category = "AeroSim") bool bDrawTrajectories = true;
	UPROPERTY(EditAnywhere, Category = "AeroSim", meta = (ClampMin = "100")) int32 TrajectoryPoints = 3000;
	/** Optional material with "Color" and "Emissive" parameters (glowing gate LEDs and arena lights). */
	UPROPERTY(EditAnywhere, Category = "AeroSim|Rendering") TObjectPtr<UMaterialInterface> EmissiveMaterial;
	/** MAVLink ground-station link: telemetry to QGroundControl (or MAVSDK, pymavlink) and its commands back. */
	UPROPERTY(EditAnywhere, Category = "AeroSim|MAVLink") bool bGroundStationLink = false;
	UPROPERTY(EditAnywhere, Category = "AeroSim|MAVLink", meta = (EditCondition = "bGroundStationLink")) FString GroundStationAddress = TEXT("127.0.0.1:14550");
	UPROPERTY(EditAnywhere, Category = "AeroSim|MAVLink", meta = (EditCondition = "bGroundStationLink")) int32 GroundStationLocalPort = 14555;
	/** PX4 SITL flies one vehicle (simulator_mavlink over TCP, lockstep). Start PX4 after pressing Play. */
	UPROPERTY(EditAnywhere, Category = "AeroSim|MAVLink") bool bPx4Sitl = false;
	UPROPERTY(EditAnywhere, Category = "AeroSim|MAVLink", meta = (EditCondition = "bPx4Sitl")) int32 Px4Port = 4560;
	UPROPERTY(EditAnywhere, Category = "AeroSim|MAVLink", meta = (EditCondition = "bPx4Sitl")) int32 Px4Vehicle = 0;
	/** One-line MAVLink status for the UI. */
	FString GetMavlinkStatus() const;

	/** Open-world terrain mesh: one vertex every N terrain samples (1 = full 10 m grid, 2 = 20 m, lighter). */
	UPROPERTY(EditAnywhere, Category = "AeroSim|Rendering", meta = (ClampMin = "1", ClampMax = "8")) int32 TerrainMeshStep = 2;
	/** Draw forest canopy as a raised green surface (the core collides with the same canopy). */
	UPROPERTY(EditAnywhere, Category = "AeroSim|Rendering") bool bDrawForestCanopy = true;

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
	void SetOpenWorld();
	bool IsOpenWorld() const { return bOpenWorld; }
	/** Let the mission pilot fly vehicle 0 too (the one you fly). */
	void SetPlayerOnMission(bool bOn) { bPlayerOnMission = bOn; }
	bool IsPlayerOnMission() const { return bPlayerOnMission; }
	bool HasMission(int32 Index) const;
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
	void BuildTerrainMesh();
	void SpawnVehiclePawns();
	void ApplyWeather();
	void ApplyLevelGates();
	void SyncVehicles(float DeltaSeconds);
	void DrawTrajectories() const;

	void StartMavlink();
	void StopMavlink();
	void StepWithPx4(float DeltaSeconds);

	aerosim::Simulation* Sim = nullptr;
	aerosim::Px4SitlBridge* Px4 = nullptr;
	aerosim::GcsBridge* Gcs = nullptr;
	double Px4WallDebt = 0.0;
	bool bRacingMode = true;
	bool bOpenWorld = false;
	bool bPlayerOnMission = true;
	TArray<aerosim::WaypointPilot*> MissionPilots;
	void ResetMissionPilots();
	bool bReplay = false;
	double ReplayTime = 0.0;
	UPROPERTY() TArray<TObjectPtr<UStaticMeshComponent>> SceneMeshes;
	UPROPERTY() TArray<TObjectPtr<AAeroSimVehiclePawn>> VehiclePawns;
	UPROPERTY() TObjectPtr<UStaticMeshComponent> Ground;
	UPROPERTY() TArray<TObjectPtr<UProceduralMeshComponent>> TerrainTiles;
	UPROPERTY() TObjectPtr<ADirectionalLight> Sun;
	UPROPERTY() TObjectPtr<ASkyLight> Sky;
	UPROPERTY() TObjectPtr<AExponentialHeightFog> Fog;
	TArray<TArray<FVector>> Trails;
};
