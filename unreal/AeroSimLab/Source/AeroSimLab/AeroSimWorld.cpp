#include "AeroSimWorld.h"

#include "AeroSimConversions.h"
#include "AeroSimCoreIncludes.h"
#include "AeroSimGate.h"
#include "AeroSimVehiclePawn.h"
#include "Components/DirectionalLightComponent.h"
#include "Components/ExponentialHeightFogComponent.h"
#include "Components/SkyLightComponent.h"
#include "Components/StaticMeshComponent.h"
#include "DrawDebugHelpers.h"
#include "Engine/DirectionalLight.h"
#include "Engine/ExponentialHeightFog.h"
#include "Engine/SkyLight.h"
#include "EngineUtils.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "ProceduralMeshComponent.h"

namespace
{
FString DataPath(const FString& Rel)
{
	return FPaths::Combine(FPlatformMisc::GetEnvironmentVariable(TEXT("AEROSIM_DATA")), Rel);
}
std::string Std(const FString& S) { return std::string(TCHAR_TO_UTF8(*S)); }
}

AAeroSimWorld::AAeroSimWorld()
{
	PrimaryActorTick.bCanEverTick = true;
	PrimaryActorTick.TickGroup = TG_PrePhysics;
	RootComponent = CreateDefaultSubobject<USceneComponent>(TEXT("Root"));
}

void AAeroSimWorld::BeginPlay()
{
	Super::BeginPlay();
	Sim = new aerosim::Simulation();
	SetRacingMode(bStartInRacingMode);
	StartMavlink();
}

void AAeroSimWorld::StartMavlink()
{
	if (bGroundStationLink)
	{
		aerosim::GcsConfig C;
		const FString Addr = GroundStationAddress;
		FString Host = Addr, Port;
		if (Addr.Split(TEXT(":"), &Host, &Port, ESearchCase::IgnoreCase, ESearchDir::FromEnd)) C.remote_port = static_cast<uint16_t>(FCString::Atoi(*Port));
		C.remote_host = Std(Host);
		C.local_port = static_cast<uint16_t>(GroundStationLocalPort);
		Gcs = new aerosim::GcsBridge();
		if (!Gcs->start(C))
		{
			UE_LOG(LogTemp, Error, TEXT("AeroSim: cannot open UDP port %d for the ground station"), GroundStationLocalPort);
			delete Gcs;
			Gcs = nullptr;
		}
	}
	if (bPx4Sitl)
	{
		aerosim::Px4BridgeConfig C;
		C.port = static_cast<uint16_t>(Px4Port);
		C.vehicle = static_cast<size_t>(FMath::Max(0, Px4Vehicle));
		C.timeout_ms = 250;   // never freeze the editor for long if PX4 stalls
		Px4 = new aerosim::Px4SitlBridge();
		if (!Px4->start(C))
		{
			UE_LOG(LogTemp, Error, TEXT("AeroSim: cannot listen on TCP port %d for PX4"), Px4Port);
			delete Px4;
			Px4 = nullptr;
		}
	}
}

void AAeroSimWorld::StopMavlink()
{
	delete Px4;
	Px4 = nullptr;
	delete Gcs;
	Gcs = nullptr;
}

void AAeroSimWorld::StepWithPx4(float DeltaSeconds)
{
	if (!Px4->connected())
	{
		Px4->wait_for_px4(0);   // non-blocking accept; the simulation waits for PX4
		return;
	}
	if (Sim->clock.paused()) return;
	// Lockstep: each bridge step is one PX4 sensor period. Keep up with wall time,
	// but cap the work per frame so a slow PX4 cannot stall the game thread.
	Px4WallDebt = FMath::Min(Px4WallDebt + DeltaSeconds * Sim->clock.time_scale(), 0.1);
	const double Period = 1.0 / 250.0;
	while (Px4WallDebt >= Period)
	{
		Px4WallDebt -= Period;
		if (!Px4->step(*Sim)) break;
	}
}

FString AAeroSimWorld::GetMavlinkStatus() const
{
	FString S;
	if (Px4) S += Px4->connected() ? FString::Printf(TEXT("PX4 connected (%s)  "), Px4->armed ? TEXT("armed") : TEXT("disarmed"))
	                               : FString::Printf(TEXT("PX4: waiting on TCP %d  "), Px4Port);
	if (Gcs) S += FString::Printf(TEXT("GCS: %llu out / %llu in"), static_cast<unsigned long long>(Gcs->messages_sent),
	                              static_cast<unsigned long long>(Gcs->messages_received));
	return S.IsEmpty() ? FString(TEXT("MAVLink off (enable it on the AeroSim World actor)")) : S;
}

void AAeroSimWorld::EndPlay(const EEndPlayReason::Type Reason)
{
	StopMavlink();
	for (aerosim::WaypointPilot* P : MissionPilots) delete P;
	MissionPilots.Reset();
	delete Sim;
	Sim = nullptr;
	Super::EndPlay(Reason);
}

bool AAeroSimWorld::LoadScenario(const FString& RelativePath, FString& OutError)
{
	std::string Err;
	if (!Sim->load_scenario_file(Std(DataPath(RelativePath)), &Err))
	{
		OutError = UTF8_TO_TCHAR(Err.c_str());
		LastError = OutError;
		UE_LOG(LogTemp, Error, TEXT("AeroSim: %s"), *OutError);
		return false;
	}
	ApplyLevelGates();
	ClearSceneVisuals();
	BuildSceneVisuals();
	SpawnVehiclePawns();
	ApplyWeather();
	Trails.SetNum(Sim->num_vehicles());
	for (auto& T : Trails) T.Reset();
	bReplay = false;
	ResetMissionPilots();
	return true;
}

void AAeroSimWorld::SetRacingMode(bool bRacing)
{
	bRacingMode = bRacing;
	bOpenWorld = false;
	FString Err;
	LoadScenario(bRacing ? RacingScenario : GeneralScenario, Err);
}

void AAeroSimWorld::SetOpenWorld()
{
	bRacingMode = false;
	bOpenWorld = true;
	FString Err;
	LoadScenario(OpenWorldScenario, Err);
}

void AAeroSimWorld::ResetMissionPilots()
{
	for (aerosim::WaypointPilot* P : MissionPilots) delete P;
	MissionPilots.Reset();
	if (!Sim) return;
	for (size_t i = 0; i < Sim->num_vehicles(); ++i)
	{
		MissionPilots.Add(Sim->slot(i).spec.mission.empty() ? nullptr
		                  : new aerosim::WaypointPilot(aerosim::WaypointPilot::from_mission(*Sim, i)));
	}
}

bool AAeroSimWorld::HasMission(int32 Index) const
{
	return MissionPilots.IsValidIndex(Index) && MissionPilots[Index] != nullptr;
}

void AAeroSimWorld::ApplyLevelGates()
{
	if (!bUseLevelGates || Sim->mode != aerosim::SimMode::Racing) return;
	TArray<AAeroSimGate*> Gates;
	for (TActorIterator<AAeroSimGate> It(GetWorld()); It; ++It) Gates.Add(*It);
	if (Gates.Num() < 2) return;
	Gates.Sort([](const AAeroSimGate& A, const AAeroSimGate& B) { return A.GateIndex < B.GateIndex; });
	aerosim::TrackSpec Track = Sim->track;
	Track.gates.clear();
	for (AAeroSimGate* G : Gates)
	{
		aerosim::GateSpec S;
#if WITH_EDITOR
		S.name = Std(G->GetActorLabel(false));
#else
		S.name = Std(G->GetName());
#endif
		S.center = AeroSimUnits::ToNed(G->GetActorLocation());
		const aerosim::Vec3 E = aerosim::euler_from_quat(AeroSimUnits::ToNed(G->GetActorQuat()));
		S.roll = E.x();
		S.pitch = E.y();
		S.yaw = E.z();
		S.width = G->Width;
		S.height = G->Height;
		S.frame = G->Frame;
		S.illuminated = false;          // the level actors draw themselves
		S.light_color = aerosim::Vec3(G->LightColor.R, G->LightColor.G, G->LightColor.B);
		Track.gates.push_back(S);
	}
	Sim->set_track(Track);
	Sim->reset();
}

void AAeroSimWorld::ClearSceneVisuals()
{
	for (UStaticMeshComponent* C : SceneMeshes)
	{
		if (C) C->DestroyComponent();
	}
	SceneMeshes.Reset();
	if (Ground) Ground->DestroyComponent();
	Ground = nullptr;
	for (UProceduralMeshComponent* T : TerrainTiles)
	{
		if (T) T->DestroyComponent();
	}
	TerrainTiles.Reset();
	for (AAeroSimVehiclePawn* P : VehiclePawns)
	{
		if (P) P->Destroy();
	}
	VehiclePawns.Reset();
}

void AAeroSimWorld::BuildSceneVisuals()
{
	UStaticMesh* Cube = LoadObject<UStaticMesh>(nullptr, TEXT("/Engine/BasicShapes/Cube.Cube"));
	UStaticMesh* Plane = LoadObject<UStaticMesh>(nullptr, TEXT("/Engine/BasicShapes/Plane.Plane"));
	UMaterialInterface* Basic = LoadObject<UMaterialInterface>(nullptr, TEXT("/Engine/BasicShapes/BasicShapeMaterial.BasicShapeMaterial"));
	const bool bLevelGates = bUseLevelGates && TActorIterator<AAeroSimGate>(GetWorld());
	for (const aerosim::SceneObject& O : Sim->scene.objects)
	{
		if (bLevelGates && O.group.rfind("track/", 0) == 0) continue;    // gate actors in the level draw themselves
		UStaticMeshComponent* C = NewObject<UStaticMeshComponent>(this);
		C->SetStaticMesh(Cube);
		C->SetupAttachment(RootComponent);
		C->SetCollisionEnabled(ECollisionEnabled::NoCollision);       // the core does collision
		C->SetMobility(EComponentMobility::Movable);
		C->SetCastShadow(O.kind != "light" && O.kind != "marker");
		C->RegisterComponent();
		C->SetWorldLocationAndRotation(AeroSimUnits::ToUE(O.center), AeroSimUnits::ToUE(O.q));
		C->SetWorldScale3D(FVector(O.half_extents.x() * 2.0, O.half_extents.y() * 2.0, O.half_extents.z() * 2.0));
		UMaterialInterface* Base = (O.emissive > 0.0 && EmissiveMaterial) ? EmissiveMaterial.Get() : Basic;
		if (UMaterialInstanceDynamic* M = C->CreateDynamicMaterialInstance(0, Base))
		{
			M->SetVectorParameterValue(TEXT("Color"), AeroSimUnits::ToUE(O.color, 1.0));
			M->SetScalarParameterValue(TEXT("Emissive"), static_cast<float>(O.emissive * 8.0));
		}
		C->ComponentTags.Add(FName(UTF8_TO_TCHAR(O.group.c_str())));
		SceneMeshes.Add(C);
	}
	if (Sim->terrain())
	{
		BuildTerrainMesh();
	}
	else if (Sim->scene.has_ground)
	{
		Ground = NewObject<UStaticMeshComponent>(this);
		Ground->SetStaticMesh(Plane);
		Ground->SetupAttachment(RootComponent);
		Ground->RegisterComponent();
		const double Size = Sim->mode == aerosim::SimMode::Racing ? 80.0 : 2000.0;   // metres
		Ground->SetWorldScale3D(FVector(Size, Size, 1.0));
		Ground->SetWorldLocation(FVector::ZeroVector);
		if (UMaterialInstanceDynamic* M = Ground->CreateDynamicMaterialInstance(0, Basic))
		{
			M->SetVectorParameterValue(TEXT("Color"), AeroSimUnits::ToUE(Sim->scene.ground_color, 1.0));
		}
	}
}

void AAeroSimWorld::BuildTerrainMesh()
{
	// The core's heightfield as tiles of quads.  Each tile has one mesh section per
	// surface type (grass, fields, forest canopy, water, roads ...) so the plain
	// colour material used for every other scene object can colour it.
	const aerosim::Terrain& T = *Sim->terrain();
	UMaterialInterface* Basic = LoadObject<UMaterialInterface>(nullptr, TEXT("/Engine/BasicShapes/BasicShapeMaterial.BasicShapeMaterial"));
	const int32 Step = FMath::Clamp(TerrainMeshStep, 1, 8);
	const int32 N = T.samples();
	const int32 Quads = (N - 1) / Step;
	const int32 TileQuads = 64;
	const double Water = T.params().water_level;
	auto Height = [&](int32 I, int32 J)
	{
		const double G = T.grid_ground(I, J);
		const double Top = FMath::Max(G, Water);
		return bDrawForestCanopy ? Top + T.grid_canopy(I, J) : Top;
	};
	auto VertexAt = [&](int32 I, int32 J)
	{
		const aerosim::Vec2 P = T.grid_point(I, J);
		return FVector(P.x() * 100.0, P.y() * 100.0, Height(I, J) * 100.0);
	};
	auto NormalAt = [&](int32 I, int32 J)
	{
		const aerosim::Vec2 P = T.grid_point(I, J);
		const aerosim::Vec3 Nn = T.normal(P.x(), P.y());
		return FVector(Nn.x(), Nn.y(), -Nn.z());
	};
	// several crops for fields: encode surface * 8 + variant as the section key
	for (int32 Ti = 0; Ti < Quads; Ti += TileQuads)
	{
		for (int32 Tj = 0; Tj < Quads; Tj += TileQuads)
		{
			TMap<int32, int32> SectionOf;
			TArray<TArray<FVector>> Verts;
			TArray<TArray<FVector>> Norms;
			TArray<TArray<int32>> Tris;
			TArray<FLinearColor> Colors;
			for (int32 Qi = Ti; Qi < FMath::Min(Ti + TileQuads, Quads); ++Qi)
			{
				for (int32 Qj = Tj; Qj < FMath::Min(Tj + TileQuads, Quads); ++Qj)
				{
					const int32 I0 = Qi * Step, J0 = Qj * Step, I1 = I0 + Step, J1 = J0 + Step;
					const aerosim::Vec2 C = T.grid_point(I0, J0) + 0.5 * Step * aerosim::Vec2(T.resolution(), T.resolution());
					const aerosim::Surface Sf = T.surface(C.x(), C.y());
					const uint8 Variant = Sf == aerosim::Surface::Field ? T.grid_variant(I0, J0) : 0;
					const int32 Key = static_cast<int32>(Sf) * 8 + Variant;
					int32* Found = SectionOf.Find(Key);
					int32 Sec;
					if (Found) Sec = *Found;
					else
					{
						Sec = Verts.Num();
						SectionOf.Add(Key, Sec);
						Verts.AddDefaulted();
						Norms.AddDefaulted();
						Tris.AddDefaulted();
						Colors.Add(AeroSimUnits::ToUE(aerosim::Terrain::surface_color(Sf, Variant), 1.0));
					}
					const int32 Base = Verts[Sec].Num();
					Verts[Sec].Append({VertexAt(I0, J0), VertexAt(I1, J0), VertexAt(I1, J1), VertexAt(I0, J1)});
					Norms[Sec].Append({NormalAt(I0, J0), NormalAt(I1, J0), NormalAt(I1, J1), NormalAt(I0, J1)});
					// UE front faces are clockwise seen from the front; seen from above (X up the
					// screen, Y to the right) 0 -> 1 -> 2 is clockwise, so these face the sky
					Tris[Sec].Append({Base, Base + 1, Base + 2, Base, Base + 2, Base + 3});
				}
			}
			UProceduralMeshComponent* Tile = NewObject<UProceduralMeshComponent>(this);
			Tile->SetupAttachment(RootComponent);
			Tile->SetCollisionEnabled(ECollisionEnabled::NoCollision);   // the core does collision
			Tile->bUseAsyncCooking = true;
			Tile->RegisterComponent();
			for (int32 Sec = 0; Sec < Verts.Num(); ++Sec)
			{
				Tile->CreateMeshSection_LinearColor(Sec, Verts[Sec], Tris[Sec], Norms[Sec], TArray<FVector2D>(),
				                                    TArray<FLinearColor>(), TArray<FProcMeshTangent>(), false);
				if (UMaterialInstanceDynamic* M = UMaterialInstanceDynamic::Create(Basic, this))
				{
					M->SetVectorParameterValue(TEXT("Color"), Colors[Sec]);
					Tile->SetMaterial(Sec, M);
				}
			}
			Tile->ComponentTags.Add(FName(TEXT("terrain")));
			TerrainTiles.Add(Tile);
		}
	}
}

void AAeroSimWorld::SpawnVehiclePawns()
{
	for (size_t i = 0; i < Sim->num_vehicles(); ++i)
	{
		const aerosim::VehicleSlot& S = Sim->slot(i);
		FActorSpawnParameters P;
		P.SpawnCollisionHandlingOverride = ESpawnActorCollisionHandlingMethod::AlwaysSpawn;
		AAeroSimVehiclePawn* Pawn = GetWorld()->SpawnActor<AAeroSimVehiclePawn>(FVector::ZeroVector, FRotator::ZeroRotator, P);
		const bool bFixedWing = S.vehicle->type() == aerosim::VehicleType::FixedWing;
		const auto& Cam = S.spec.sensors.camera;
		const float Arm = bFixedWing ? 1.0f : static_cast<float>(S.spec.multirotor.arm_length());
		Pawn->Build(bFixedWing, Arm, static_cast<float>(Cam.hfov_deg), static_cast<float>(Cam.uptilt_deg),
		            AeroSimUnits::ToUE(Cam.mount_position) * FVector(1, 1, 1));
		Pawn->VehicleIndex = static_cast<int32>(i);
		Pawn->SetCaptureEnabled(i == 0, false);        // one FPV feed by default (GTX 1050 Ti budget)
		VehiclePawns.Add(Pawn);
	}
	SyncVehicles(0.0f);
}

void AAeroSimWorld::ApplyWeather()
{
	UWorld* W = GetWorld();
	if (!Sun)
	{
		for (TActorIterator<ADirectionalLight> It(W); It; ++It) { Sun = *It; break; }
		if (!Sun) Sun = W->SpawnActor<ADirectionalLight>();
	}
	if (!Sky)
	{
		for (TActorIterator<ASkyLight> It(W); It; ++It) { Sky = *It; break; }
		if (!Sky) Sky = W->SpawnActor<ASkyLight>();
	}
	if (!Fog)
	{
		for (TActorIterator<AExponentialHeightFog> It(W); It; ++It) { Fog = *It; break; }
		if (!Fog) Fog = W->SpawnActor<AExponentialHeightFog>();
	}
	const aerosim::Weather& Wx = Sim->weather;
	const aerosim::Vec3 ToSun = Wx.indoor ? aerosim::Vec3(0.2, 0.3, -1.0).normalized() : Wx.sun_direction();
	// light travels away from the sun
	const FVector Dir = -AeroSimUnits::ToUE(ToSun).GetSafeNormal();
	Sun->SetActorRotation(Dir.Rotation());
	if (UDirectionalLightComponent* L = Cast<UDirectionalLightComponent>(Sun->GetLightComponent()))
	{
		L->SetMobility(EComponentMobility::Movable);
		L->SetIntensity(Wx.indoor ? 3.0f : 1.0f + 9.0f * static_cast<float>(Wx.sun_intensity()));
		L->SetCastShadows(!Wx.indoor);               // the arena roof would otherwise black out the hall
		L->SetLightColor(Wx.time_of_day_h > 18.5 || Wx.time_of_day_h < 7.0 ? FLinearColor(1.0f, 0.6f, 0.35f) : FLinearColor::White);
	}
	if (USkyLightComponent* S = Sky->GetLightComponent())
	{
		S->SetMobility(EComponentMobility::Movable);
		S->SetIntensity(Wx.indoor ? 1.5f : 0.6f + 0.6f * static_cast<float>(1.0 - Wx.cloud_cover));
		S->RecaptureSky();
	}
	if (UExponentialHeightFogComponent* F = Fog->GetComponent())
	{
		F->SetFogDensity(static_cast<float>(FMath::Clamp(3.0 / FMath::Max(Wx.visibility_m, 10.0), 0.0002, 0.05)));
		F->SetFogInscatteringColor(Wx.indoor ? FLinearColor(0.02f, 0.02f, 0.03f) : FLinearColor(0.45f, 0.55f, 0.7f));
	}
}

void AAeroSimWorld::Tick(float DeltaSeconds)
{
	Super::Tick(DeltaSeconds);
	if (!Sim) return;
	if (!bReplay)
	{
		if (bFlyMissions)
		{
			for (int32 i = 0; i < MissionPilots.Num(); ++i)
			{
				if (MissionPilots[i] && (i > 0 || bPlayerOnMission)) MissionPilots[i]->update(*Sim, static_cast<size_t>(i));
			}
		}
		if (Px4) StepWithPx4(DeltaSeconds);
		else Sim->advance(DeltaSeconds);
		if (Gcs) Gcs->update(*Sim);
	}
	SyncVehicles(DeltaSeconds);
	if (bDrawTrajectories) DrawTrajectories();
}

void AAeroSimWorld::SyncVehicles(float DeltaSeconds)
{
	for (int32 i = 0; i < VehiclePawns.Num(); ++i)
	{
		aerosim::Vec3 Pos;
		aerosim::Quat Q;
		TArray<float> Rpm;
		if (bReplay)
		{
			const aerosim::TelemetryFrame F = Sim->recorder.sample(i, ReplayTime);
			Pos = F.pos;
			Q = F.q;
			for (double R : F.rotor_rpm) Rpm.Add(static_cast<float>(R));
		}
		else
		{
			const aerosim::Vehicle& V = *Sim->slot(static_cast<size_t>(i)).vehicle;
			Pos = V.state.pos;
			Q = V.state.q;
			for (double W : V.rotor_speeds()) Rpm.Add(static_cast<float>(W * 60.0 / (2.0 * aerosim::kPi)));
			if (Trails.IsValidIndex(i) && !Sim->clock.paused())
			{
				const FVector P = AeroSimUnits::ToUE(Pos);
				if (Trails[i].Num() == 0 || FVector::DistSquared(Trails[i].Last(), P) > 400.0)   // every 20 cm
				{
					Trails[i].Add(P);
					if (Trails[i].Num() > TrajectoryPoints) Trails[i].RemoveAt(0, Trails[i].Num() - TrajectoryPoints);
				}
			}
		}
		VehiclePawns[i]->SyncFromSim(AeroSimUnits::ToUE(Pos), AeroSimUnits::ToUE(Q), Rpm, DeltaSeconds);
	}
}

void AAeroSimWorld::DrawTrajectories() const
{
	static const FColor Colors[] = {FColor(255, 140, 20), FColor(40, 200, 255), FColor(120, 255, 120), FColor(255, 80, 200)};
	for (int32 v = 0; v < Trails.Num(); ++v)
	{
		const TArray<FVector>& T = Trails[v];
		for (int32 k = 1; k < T.Num(); ++k)
		{
			DrawDebugLine(GetWorld(), T[k - 1], T[k], Colors[v % 4], false, -1.0f, 0, 3.0f);
		}
	}
}

void AAeroSimWorld::TogglePause()
{
	if (Sim->clock.paused()) Sim->clock.resume();
	else Sim->clock.pause();
}
bool AAeroSimWorld::IsPaused() const { return Sim && Sim->clock.paused(); }
void AAeroSimWorld::ResetSimulation()
{
	Sim->reset();
	for (auto& T : Trails) T.Reset();
	bReplay = false;
	ResetMissionPilots();
}
void AAeroSimWorld::SetTimeScale(float Scale) { Sim->clock.set_time_scale(Scale); }
float AAeroSimWorld::GetTimeScale() const { return Sim ? static_cast<float>(Sim->clock.time_scale()) : 1.0f; }

void AAeroSimWorld::SetWeatherPreset(const FString& Preset)
{
	aerosim::Weather W = aerosim::Weather::preset(Std(Preset));
	if (Sim->mode == aerosim::SimMode::Racing) W.indoor = true;
	Sim->set_weather(W);
	ApplyWeather();
}

void AAeroSimWorld::SetWind(float NorthMs, float EastMs)
{
	aerosim::Weather W = Sim->weather;
	W.wind = aerosim::Vec3(NorthMs, EastMs, 0.0);
	Sim->set_weather(W);
}

void AAeroSimWorld::SetTimeOfDay(float Hours)
{
	aerosim::Weather W = Sim->weather;
	W.time_of_day_h = Hours;
	Sim->set_weather(W);
	ApplyWeather();
}

void AAeroSimWorld::SetReplay(bool bOn)
{
	bReplay = bOn && Sim->recorder.size() > 0;
	if (bReplay)
	{
		Sim->clock.pause();
		ReplayTime = Sim->recorder.frames().front().t;
	}
}

void AAeroSimWorld::ImportTrackIntoLevel()
{
#if WITH_EDITOR
	std::string Err;
	aerosim::TrackSpec Track;
	try
	{
		Track = aerosim::load_track_file(Std(DataPath(TrackFile)));
	}
	catch (const std::exception& E)
	{
		UE_LOG(LogTemp, Error, TEXT("AeroSim: %s"), UTF8_TO_TCHAR(E.what()));
		return;
	}
	for (TActorIterator<AAeroSimGate> It(GetWorld()); It; ++It) It->Destroy();
	int32 Index = 0;
	for (const aerosim::GateSpec& G : Track.gates)
	{
		const FTransform T(AeroSimUnits::ToUE(G.orientation()), AeroSimUnits::ToUE(G.center));
		AAeroSimGate* A = GetWorld()->SpawnActorDeferred<AAeroSimGate>(AAeroSimGate::StaticClass(), T);
		A->GateIndex = Index++;
		A->Width = static_cast<float>(G.width);
		A->Height = static_cast<float>(G.height);
		A->Frame = static_cast<float>(G.frame);
		A->LightColor = AeroSimUnits::ToUE(G.light_color, 1.0);
		A->EmissiveMaterial = EmissiveMaterial;
		A->FinishSpawning(T);
		A->SetActorLabel(UTF8_TO_TCHAR(G.name.c_str()));
	}
#endif
}

void AAeroSimWorld::ExportLevelGatesToTrack()
{
#if WITH_EDITOR
	aerosim::TrackSpec Track;
	try
	{
		Track = aerosim::load_track_file(Std(DataPath(TrackFile)));   // keep laps / start / rules
	}
	catch (const std::exception&)
	{
	}
	Track.gates.clear();
	TArray<AAeroSimGate*> Gates;
	for (TActorIterator<AAeroSimGate> It(GetWorld()); It; ++It) Gates.Add(*It);
	Gates.Sort([](const AAeroSimGate& A, const AAeroSimGate& B) { return A.GateIndex < B.GateIndex; });
	for (AAeroSimGate* G : Gates)
	{
		aerosim::GateSpec S;
#if WITH_EDITOR
		S.name = Std(G->GetActorLabel(false));
#else
		S.name = Std(G->GetName());
#endif
		S.center = AeroSimUnits::ToNed(G->GetActorLocation());
		const aerosim::Vec3 E = aerosim::euler_from_quat(AeroSimUnits::ToNed(G->GetActorQuat()));
		S.roll = E.x(); S.pitch = E.y(); S.yaw = E.z();
		S.width = G->Width; S.height = G->Height; S.frame = G->Frame;
		S.light_color = aerosim::Vec3(G->LightColor.R, G->LightColor.G, G->LightColor.B);
		Track.gates.push_back(S);
	}
	const std::string Json = aerosim::track_to_json(Track);
	FFileHelper::SaveStringToFile(UTF8_TO_TCHAR(Json.c_str()), *DataPath(TrackFile));
	UE_LOG(LogTemp, Log, TEXT("AeroSim: wrote %d gates to %s"), Gates.Num(), *DataPath(TrackFile));
#endif
}
