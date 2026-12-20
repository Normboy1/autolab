#include "SAeroSimShell.h"

#include "../AeroSimPlayerController.h"
#include "../AeroSimVehiclePawn.h"
#include "../AeroSimWorld.h"
#include "AeroSimCoreIncludes.h"
#include "Engine/TextureRenderTarget2D.h"
#include "GameFramework/GameUserSettings.h"
#include "HAL/IConsoleManager.h"
#include "SAeroSimPlot.h"
#include "Styling/CoreStyle.h"
#include "Widgets/Images/SImage.h"
#include "Widgets/Input/SButton.h"
#include "Widgets/Input/SCheckBox.h"
#include "Widgets/Input/SComboBox.h"
#include "Widgets/Input/SSlider.h"
#include "Widgets/Layout/SBorder.h"
#include "Widgets/Layout/SBox.h"
#include "Widgets/Layout/SScrollBox.h"
#include "Widgets/SBoxPanel.h"
#include "Widgets/SOverlay.h"
#include "Widgets/Text/STextBlock.h"

namespace
{
const FLinearColor PanelBg(0.018f, 0.02f, 0.026f, 0.90f);
const FLinearColor Accent(0.10f, 0.70f, 1.0f);
const FLinearColor TextDim(0.62f, 0.66f, 0.72f);
FSlateFontInfo Mono(int32 S = 9) { return FCoreStyle::GetDefaultFontStyle("Mono", S); }
FSlateFontInfo Bold(int32 S = 10) { return FCoreStyle::GetDefaultFontStyle("Bold", S); }
TSharedRef<SWidget> Button(const FString& Label, TFunction<void()> Fn)
{
	return SNew(SButton)
		.ButtonColorAndOpacity(FLinearColor(0.08f, 0.09f, 0.11f))
		.ContentPadding(FMargin(8, 3))
		.OnClicked_Lambda([Fn]() { Fn(); return FReply::Handled(); })
		[SNew(STextBlock).Text(FText::FromString(Label)).Font(Bold(9)).ColorAndOpacity(FLinearColor::White)];
}
TSharedRef<SWidget> Combo(TArray<TSharedPtr<FString>>* Options, TFunction<FString()> Current, TFunction<void(const FString&)> OnPick)
{
	return SNew(SComboBox<TSharedPtr<FString>>)
		.OptionsSource(Options)
		.OnGenerateWidget_Lambda([](TSharedPtr<FString> S) { return SNew(STextBlock).Text(FText::FromString(*S)).Font(Mono(9)); })
		.OnSelectionChanged_Lambda([OnPick](TSharedPtr<FString> S, ESelectInfo::Type) { if (S.IsValid()) OnPick(*S); })
		[SNew(STextBlock).Text_Lambda([Current]() { return FText::FromString(Current()); }).Font(Mono(9))];
}
}

void SAeroSimShell::Construct(const FArguments& InArgs)
{
	World = InArgs._World;
	Controller = InArgs._Controller;
	for (const TCHAR* M : {TEXT("General aerospace"), TEXT("Open world"), TEXT("Drone racing")}) ModeOptions.Add(MakeShared<FString>(M));
	for (const TCHAR* W : {TEXT("clear"), TEXT("breezy"), TEXT("windy"), TEXT("fog"), TEXT("rain"), TEXT("dusk")}) WeatherOptions.Add(MakeShared<FString>(W));
	for (const TCHAR* Q : {TEXT("Low (GTX 1050 Ti)"), TEXT("Medium"), TEXT("High"), TEXT("Epic")}) QualityOptions.Add(MakeShared<FString>(Q));
	FpvBrush.ImageSize = FVector2D(320, 240);
	FpvBrush.DrawAs = ESlateBrushDrawType::Image;

	ChildSlot
	[
		SNew(SOverlay)
		+ SOverlay::Slot().VAlign(VAlign_Top).HAlign(HAlign_Fill)[MakeTopBar()]
		+ SOverlay::Slot().VAlign(VAlign_Fill).HAlign(HAlign_Left).Padding(FMargin(6, 44, 0, 210))[MakeLeftPanel()]
		+ SOverlay::Slot().VAlign(VAlign_Fill).HAlign(HAlign_Right).Padding(FMargin(0, 44, 6, 210))[MakeRightPanel()]
		+ SOverlay::Slot().VAlign(VAlign_Bottom).HAlign(HAlign_Fill).Padding(6)[MakeBottomPanel()]
	];
	RefreshScene();
}

TSharedRef<SWidget> SAeroSimShell::Panel(const FString& Title, TSharedRef<SWidget> Content)
{
	return SNew(SBorder)
		.BorderImage(FCoreStyle::Get().GetBrush("WhiteBrush"))
		.BorderBackgroundColor(PanelBg)
		.Padding(8)
		[
			SNew(SVerticalBox)
			+ SVerticalBox::Slot().AutoHeight().Padding(0, 0, 0, 4)
			[SNew(STextBlock).Text(FText::FromString(Title.ToUpper())).Font(Bold(9)).ColorAndOpacity(Accent)]
			+ SVerticalBox::Slot().AutoHeight()[Content]
		];
}

TSharedRef<SWidget> SAeroSimShell::MakeTopBar()
{
	auto W = World;
	TSharedRef<SHorizontalBox> Speeds = SNew(SHorizontalBox);
	for (float S : {0.25f, 0.5f, 1.0f, 2.0f, 4.0f, 8.0f})
	{
		Speeds->AddSlot().AutoWidth().Padding(1, 0)[Button(FString::Printf(TEXT("%gx"), S), [W, S]() { if (W.IsValid()) W->SetTimeScale(S); })];
	}
	return SNew(SBorder)
		.BorderImage(FCoreStyle::Get().GetBrush("WhiteBrush"))
		.BorderBackgroundColor(FLinearColor(0.01f, 0.012f, 0.016f, 0.95f))
		.Padding(FMargin(10, 6))
		[
			SNew(SHorizontalBox)
			+ SHorizontalBox::Slot().AutoWidth().VAlign(VAlign_Center).Padding(0, 0, 14, 0)
			[SNew(STextBlock).Text(FText::FromString(TEXT("AEROSIM LAB"))).Font(Bold(12)).ColorAndOpacity(Accent)]
			+ SHorizontalBox::Slot().AutoWidth().VAlign(VAlign_Center).Padding(0, 0, 12, 0)
			[Combo(&ModeOptions,
			       [W]() { return !W.IsValid() ? FString() : W->IsRacingMode() ? FString(TEXT("Drone racing"))
			                                  : W->IsOpenWorld() ? FString(TEXT("Open world")) : FString(TEXT("General aerospace")); },
			       [this, W](const FString& S) {
			           if (!W.IsValid()) return;
			           if (S.StartsWith(TEXT("Open"))) W->SetOpenWorld();
			           else W->SetRacingMode(S.StartsWith(TEXT("Drone")));
			           RefreshScene(); })]
			+ SHorizontalBox::Slot().AutoWidth().Padding(2, 0)
			[Button(TEXT("Play / Pause"), [W]() { if (W.IsValid()) W->TogglePause(); })]
			+ SHorizontalBox::Slot().AutoWidth().Padding(2, 0)
			[Button(TEXT("Reset"), [W]() { if (W.IsValid()) W->ResetSimulation(); })]
			+ SHorizontalBox::Slot().AutoWidth().Padding(8, 0)[Speeds]
			+ SHorizontalBox::Slot().FillWidth(1.0f).VAlign(VAlign_Center).Padding(12, 0)
			[SNew(STextBlock).Text_Lambda([this]() { return ClockText(); }).Font(Mono(10)).ColorAndOpacity(FLinearColor::White)]
			+ SHorizontalBox::Slot().AutoWidth().VAlign(VAlign_Center).Padding(4, 0)
			[SNew(STextBlock).Text(FText::FromString(TEXT("Graphics"))).Font(Mono(9)).ColorAndOpacity(TextDim)]
			+ SHorizontalBox::Slot().AutoWidth().VAlign(VAlign_Center)
			[Combo(&QualityOptions, []() { return FString(TEXT("quality")); },
			       [this](const FString& S) { SetQuality(S.StartsWith(TEXT("Low")) ? 0 : S.StartsWith(TEXT("Medium")) ? 1 : S.StartsWith(TEXT("High")) ? 2 : 3, bAdvancedRendering); })]
			+ SHorizontalBox::Slot().AutoWidth().VAlign(VAlign_Center).Padding(6, 0)
			[SNew(SCheckBox)
				.IsChecked_Lambda([this]() { return bAdvancedRendering ? ECheckBoxState::Checked : ECheckBoxState::Unchecked; })
				.OnCheckStateChanged_Lambda([this](ECheckBoxState S) { bAdvancedRendering = S == ECheckBoxState::Checked; SetQuality(3, bAdvancedRendering); })
				[SNew(STextBlock).Text(FText::FromString(TEXT("Lumen + VSM (fast GPUs)"))).Font(Mono(9)).ColorAndOpacity(TextDim)]]
		];
}

TSharedRef<SWidget> SAeroSimShell::MakeLeftPanel()
{
	auto W = World;
	SAssignNew(SceneTree, STreeView<TSharedPtr<FAeroSimSceneNode>>)
		.TreeItemsSource(&SceneRoots)
		.OnGenerateRow(this, &SAeroSimShell::GenerateSceneRow)
		.OnGetChildren(this, &SAeroSimShell::GetSceneChildren);
	return SNew(SBox).WidthOverride(270)
	[
		SNew(SVerticalBox)
		+ SVerticalBox::Slot().FillHeight(1.0f).Padding(0, 0, 0, 6)
		[Panel(TEXT("Scene hierarchy"), SNew(SBox).HeightOverride(360)[SceneTree.ToSharedRef()])]
		+ SVerticalBox::Slot().AutoHeight()
		[Panel(TEXT("Environment"),
			SNew(SVerticalBox)
			+ SVerticalBox::Slot().AutoHeight().Padding(0, 2)
			[Combo(&WeatherOptions, [W]() { return W.IsValid() && W->GetSim() ? FString(UTF8_TO_TCHAR(W->GetSim()->weather.name.c_str())) : FString(); },
			       [W](const FString& S) { if (W.IsValid()) W->SetWeatherPreset(S); })]
			+ SVerticalBox::Slot().AutoHeight()[SNew(STextBlock).Text_Lambda([this]() { return FText::FromString(FString::Printf(TEXT("Wind north %.1f m/s"), WindN)); }).Font(Mono(8)).ColorAndOpacity(TextDim)]
			+ SVerticalBox::Slot().AutoHeight()[SNew(SSlider).MinValue(-12.0f).MaxValue(12.0f).Value_Lambda([this]() { return WindN; })
				.OnValueChanged_Lambda([this, W](float V) { WindN = V; if (W.IsValid()) W->SetWind(WindN, WindE); })]
			+ SVerticalBox::Slot().AutoHeight()[SNew(STextBlock).Text_Lambda([this]() { return FText::FromString(FString::Printf(TEXT("Wind east %.1f m/s"), WindE)); }).Font(Mono(8)).ColorAndOpacity(TextDim)]
			+ SVerticalBox::Slot().AutoHeight()[SNew(SSlider).MinValue(-12.0f).MaxValue(12.0f).Value_Lambda([this]() { return WindE; })
				.OnValueChanged_Lambda([this, W](float V) { WindE = V; if (W.IsValid()) W->SetWind(WindN, WindE); })]
			+ SVerticalBox::Slot().AutoHeight()[SNew(STextBlock).Text_Lambda([this]() { return FText::FromString(FString::Printf(TEXT("Time of day %.1f h"), TimeOfDay)); }).Font(Mono(8)).ColorAndOpacity(TextDim)]
			+ SVerticalBox::Slot().AutoHeight()[SNew(SSlider).MinValue(5.0f).MaxValue(20.0f).Value_Lambda([this]() { return TimeOfDay; })
				.OnValueChanged_Lambda([this, W](float V) { TimeOfDay = V; if (W.IsValid()) W->SetTimeOfDay(V); })]
			+ SVerticalBox::Slot().AutoHeight().Padding(0, 6, 0, 0)[SNew(STextBlock).Text(FText::FromString(TEXT("MAVLink"))).Font(Bold(8)).ColorAndOpacity(TextDim)]
			+ SVerticalBox::Slot().AutoHeight()[SNew(STextBlock).AutoWrapText(true).Text_Lambda([W]() {
				return FText::FromString(W.IsValid() ? W->GetMavlinkStatus() : FString()); }).Font(Mono(8)).ColorAndOpacity(FLinearColor::White)]
		)]
	];
}

TSharedRef<SWidget> SAeroSimShell::MakeRightPanel()
{
	return SNew(SBox).WidthOverride(340)
	[
		SNew(SScrollBox)
		+ SScrollBox::Slot().Padding(0, 0, 0, 6)
		[Panel(TEXT("FPV camera"), SNew(SImage).Image(&FpvBrush))]
		+ SScrollBox::Slot().Padding(0, 0, 0, 6)
		[Panel(TEXT("Vehicle inspector"), SNew(STextBlock).Text_Lambda([this]() { return InspectorText(); }).Font(Mono(9)).ColorAndOpacity(FLinearColor::White))]
		+ SScrollBox::Slot()
		[SNew(SBox).Visibility_Lambda([this]() { return World.IsValid() && World->IsRacingMode() ? EVisibility::Visible : EVisibility::Collapsed; })
			[Panel(TEXT("Race statistics"), SNew(STextBlock).Text_Lambda([this]() { return RaceText(); }).Font(Mono(10)).ColorAndOpacity(FLinearColor(1.0f, 0.85f, 0.3f)))]]
	];
}

TSharedRef<SWidget> SAeroSimShell::MakeBottomPanel()
{
	auto W = World;
	auto Plot = [this](const TCHAR* Title, int32 What, TArray<FLinearColor> Colors, TArray<FString> Labels) {
		return SNew(SAeroSimPlot).Title(FText::FromString(Title)).Colors(Colors).Labels(Labels)
			.OnGetSeries(SAeroSimPlot::FGetSeries::CreateLambda([this, What](TArray<TArray<float>>& Out) { Series(What, Out); }));
	};
	return SNew(SBorder)
		.BorderImage(FCoreStyle::Get().GetBrush("WhiteBrush"))
		.BorderBackgroundColor(PanelBg)
		.Padding(6)
		[
			SNew(SVerticalBox)
			+ SVerticalBox::Slot().AutoHeight()
			[
				SNew(SHorizontalBox)
				+ SHorizontalBox::Slot().FillWidth(1).Padding(2)[Plot(TEXT("Altitude m"), 0, {Accent}, {TEXT("alt")})]
				+ SHorizontalBox::Slot().FillWidth(1).Padding(2)[Plot(TEXT("Speed m/s"), 1, {FLinearColor(1.0f, 0.55f, 0.1f), FLinearColor(0.5f, 1.0f, 0.5f)}, {TEXT("ground"), TEXT("air")})]
				+ SHorizontalBox::Slot().FillWidth(1).Padding(2)[Plot(TEXT("Attitude deg"), 2, {FLinearColor(1.0f, 0.3f, 0.3f), FLinearColor(0.3f, 1.0f, 0.3f)}, {TEXT("roll"), TEXT("pitch")})]
				+ SHorizontalBox::Slot().FillWidth(1).Padding(2)[Plot(TEXT("Rotor / prop rpm (x1000)"), 3, {FLinearColor(0.9f, 0.9f, 0.3f), FLinearColor(0.3f, 0.9f, 0.9f), FLinearColor(0.9f, 0.4f, 0.9f), FLinearColor(0.6f, 0.6f, 1.0f)}, {TEXT("m1"), TEXT("m2"), TEXT("m3"), TEXT("m4")})]
			]
			+ SVerticalBox::Slot().AutoHeight().Padding(2, 6, 2, 0)
			[
				SNew(SHorizontalBox)
				+ SHorizontalBox::Slot().AutoWidth().Padding(0, 0, 8, 0)
				[Button(TEXT("Live / Replay"), [W]() { if (W.IsValid()) W->SetReplay(!W->IsReplaying()); })]
				+ SHorizontalBox::Slot().FillWidth(1).VAlign(VAlign_Center)
				[SNew(SSlider)
					.Value_Lambda([W]() {
						if (!W.IsValid() || !W->GetSim() || W->GetSim()->recorder.size() == 0) return 1.0f;
						const auto& F = W->GetSim()->recorder.frames();
						const double T0 = F.front().t, T1 = F.back().t;
						return W->IsReplaying() && T1 > T0 ? static_cast<float>((W->GetReplayTime() - T0) / (T1 - T0)) : 1.0f; })
					.OnValueChanged_Lambda([W](float V) {
						if (!W.IsValid() || !W->GetSim() || W->GetSim()->recorder.size() == 0) return;
						if (!W->IsReplaying()) W->SetReplay(true);
						const auto& F = W->GetSim()->recorder.frames();
						W->SetReplayTime(F.front().t + V * (F.back().t - F.front().t)); })]
				+ SHorizontalBox::Slot().AutoWidth().VAlign(VAlign_Center).Padding(8, 0)
				[SNew(STextBlock).Text_Lambda([W]() {
						if (!W.IsValid() || !W->GetSim()) return FText();
						return FText::FromString(W->IsReplaying() ? FString::Printf(TEXT("REPLAY %.2f s"), W->GetReplayTime())
						                                          : FString::Printf(TEXT("LIVE  %.2f s recorded"), W->GetSim()->recorder.duration())); })
					.Font(Mono(9)).ColorAndOpacity(TextDim)]
			]
		];
}

TSharedRef<ITableRow> SAeroSimShell::GenerateSceneRow(TSharedPtr<FAeroSimSceneNode> Node, const TSharedRef<STableViewBase>& Owner)
{
	return SNew(STableRow<TSharedPtr<FAeroSimSceneNode>>, Owner)
		[SNew(STextBlock).Text(FText::FromString(Node->Label)).Font(Mono(9)).ColorAndOpacity(Node->Children.Num() ? FLinearColor::White : TextDim)];
}

void SAeroSimShell::GetSceneChildren(TSharedPtr<FAeroSimSceneNode> Node, TArray<TSharedPtr<FAeroSimSceneNode>>& Out) { Out = Node->Children; }

void SAeroSimShell::RefreshScene()
{
	SceneRoots.Reset();
	VehicleOptions.Reset();
	if (!World.IsValid() || !World->GetSim()) return;
	const aerosim::Simulation& Sim = *World->GetSim();
	TSharedPtr<FAeroSimSceneNode> Vehicles = MakeShared<FAeroSimSceneNode>();
	Vehicles->Label = TEXT("vehicles");
	for (size_t i = 0; i < Sim.num_vehicles(); ++i)
	{
		auto N = MakeShared<FAeroSimSceneNode>();
		N->Label = FString::Printf(TEXT("%s (%s)"), UTF8_TO_TCHAR(Sim.slot(i).vehicle->name.c_str()), UTF8_TO_TCHAR(aerosim::to_string(Sim.slot(i).vehicle->type())));
		Vehicles->Children.Add(N);
	}
	SceneRoots.Add(Vehicles);
	TMap<FString, TSharedPtr<FAeroSimSceneNode>> Groups;
	for (const aerosim::SceneObject& O : Sim.scene.objects)
	{
		const FString G = UTF8_TO_TCHAR(O.group.c_str());
		TSharedPtr<FAeroSimSceneNode>& Node = Groups.FindOrAdd(G);
		if (!Node.IsValid())
		{
			Node = MakeShared<FAeroSimSceneNode>();
			Node->Label = G;
			SceneRoots.Add(Node);
		}
		auto Leaf = MakeShared<FAeroSimSceneNode>();
		Leaf->Label = UTF8_TO_TCHAR(O.name.c_str());
		Node->Children.Add(Leaf);
	}
	LastObjectCount = Sim.scene.objects.size();
	if (SceneTree.IsValid()) SceneTree->RequestTreeRefresh();
}

void SAeroSimShell::Tick(const FGeometry& Geo, const double Now, const float Dt)
{
	SCompoundWidget::Tick(Geo, Now, Dt);
	if (!World.IsValid() || !World->GetSim()) return;
	if (World->GetSim()->scene.objects.size() != LastObjectCount) RefreshScene();
	if (AAeroSimVehiclePawn* P = World->GetVehiclePawn(SelectedVehicle))
	{
		if (FpvBrush.GetResourceObject() != P->FpvTarget) FpvBrush.SetResourceObject(P->FpvTarget);
	}
}

FText SAeroSimShell::ClockText() const
{
	if (!World.IsValid() || !World->GetSim()) return FText::FromString(TEXT("no simulation"));
	const aerosim::Simulation& S = *World->GetSim();
	return FText::FromString(FString::Printf(TEXT("%s   t = %8.2f s   x%.2f   %s   %d Hz physics"), UTF8_TO_TCHAR(S.name.c_str()), S.time(),
	                                         S.clock.time_scale(), S.clock.paused() ? TEXT("PAUSED") : TEXT("RUNNING"),
	                                         static_cast<int32>(FMath::RoundToInt(1.0 / S.clock.dt()))));
}

FText SAeroSimShell::InspectorText() const
{
	if (!World.IsValid() || !World->GetSim() || World->GetSim()->num_vehicles() == 0) return FText();
	const aerosim::Simulation& S = *World->GetSim();
	const size_t i = static_cast<size_t>(FMath::Clamp(SelectedVehicle, 0, static_cast<int32>(S.num_vehicles()) - 1));
	const aerosim::TelemetryFrame F = S.telemetry(i);
	FString Rpm;
	for (double R : F.rotor_rpm) Rpm += FString::Printf(TEXT("%5.0f "), R);
	const double Spd = F.vel.norm();
	return FText::FromString(FString::Printf(
		TEXT("%s  [%s]  mode %s\n")
		TEXT("pos  N %7.2f  E %7.2f  D %7.2f m\n")
		TEXT("vel  %6.2f %6.2f %6.2f  |v| %5.2f m/s\n")
		TEXT("acc  %6.2f %6.2f %6.2f m/s2\n")
		TEXT("att  roll %6.1f  pitch %6.1f  yaw %6.1f\n")
		TEXT("alt  %6.2f m   heading %5.1f deg\n")
		TEXT("air  %5.2f m/s  alpha %5.1f  beta %5.1f\n")
		TEXT("rpm  %s\n")
		TEXT("batt %5.2f V  %5.1f A  %3.0f %%\n")
		TEXT("imu  a %5.2f %5.2f %5.2f  g %5.2f %5.2f %5.2f\n")
		TEXT("gps  %.6f %.6f  %.1f m\n")
		TEXT("baro %6.2f m   wind %4.1f %4.1f %4.1f\n%s"),
		UTF8_TO_TCHAR(S.slot(i).vehicle->name.c_str()), UTF8_TO_TCHAR(aerosim::to_string(S.slot(i).vehicle->type())), UTF8_TO_TCHAR(F.mode.c_str()),
		F.pos.x(), F.pos.y(), F.pos.z(), F.vel.x(), F.vel.y(), F.vel.z(), Spd, F.acc.x(), F.acc.y(), F.acc.z(),
		FMath::RadiansToDegrees(F.euler.x()), FMath::RadiansToDegrees(F.euler.y()), FMath::RadiansToDegrees(F.euler.z()),
		F.altitude(), F.heading_deg(), F.airspeed, FMath::RadiansToDegrees(F.alpha), FMath::RadiansToDegrees(F.beta), *Rpm,
		F.battery_v, F.battery_a, 100.0 * F.battery_soc, F.imu_accel.x(), F.imu_accel.y(), F.imu_accel.z(), F.imu_gyro.x(), F.imu_gyro.y(),
		F.imu_gyro.z(), F.gps_lat, F.gps_lon, F.gps_alt, F.baro_alt, F.wind.x(), F.wind.y(), F.wind.z(),
		F.crashed ? *FString::Printf(TEXT("CRASHED: %s"), UTF8_TO_TCHAR(S.slot(i).vehicle->crash_reason.c_str())) : TEXT("")));
}

FText SAeroSimShell::RaceText() const
{
	if (!World.IsValid() || !World->GetSim() || World->GetSim()->num_vehicles() == 0) return FText();
	const aerosim::Simulation& S = *World->GetSim();
	const aerosim::RaceStats& R = S.slot(0).race.stats();
	const double Now = S.time();
	FString Laps;
	for (size_t k = 0; k < R.lap_times.size(); ++k) Laps += FString::Printf(TEXT("  lap %d  %6.2f s%s\n"), static_cast<int32>(k + 1), R.lap_times[k], R.lap_times[k] == R.best_lap ? TEXT("  best") : TEXT(""));
	const FString State = R.finished ? TEXT("FINISHED") : R.dnf ? FString::Printf(TEXT("DNF (%s)"), UTF8_TO_TCHAR(R.dnf_reason.c_str())) : R.started ? TEXT("RACING") : TEXT("ON THE GRID");
	return FText::FromString(FString::Printf(
		TEXT("%s\nlap %d / %d   next gate %d / %d\nlap time  %7.2f s\nrace time %7.2f s\nbest lap  %7.2f s\n%s")
		TEXT("checkpoints %d   missed %d   collisions %d\nspeed %5.1f m/s   top %5.1f   avg %5.1f"),
		*State, FMath::Min(R.laps_completed + 1, S.track.laps), S.track.laps, R.next_gate + 1, static_cast<int32>(S.track.gates.size()),
		R.current_lap_time(Now), R.race_time(Now), R.best_lap, *Laps, R.gates_passed, R.missed_gates, R.collisions,
		S.slot(0).vehicle->state.vel.norm(), R.max_speed, R.avg_speed(Now)));
}

void SAeroSimShell::Series(int32 What, TArray<TArray<float>>& Out) const
{
	if (!World.IsValid() || !World->GetSim()) return;
	const auto& Frames = World->GetSim()->recorder.frames();
	const int32 V = SelectedVehicle;
	TArray<const aerosim::TelemetryFrame*> Last;
	for (int64 k = static_cast<int64>(Frames.size()) - 1; k >= 0 && Last.Num() < 400; --k)
	{
		if (Frames[static_cast<size_t>(k)].vehicle == V) Last.Insert(&Frames[static_cast<size_t>(k)], 0);
	}
	const int32 NSeries = What == 0 ? 1 : What == 3 ? 4 : 2;
	Out.SetNum(NSeries);
	for (const aerosim::TelemetryFrame* F : Last)
	{
		switch (What)
		{
			case 0: Out[0].Add(static_cast<float>(F->altitude())); break;
			case 1: Out[0].Add(static_cast<float>(F->vel.norm())); Out[1].Add(static_cast<float>(F->airspeed)); break;
			case 2: Out[0].Add(FMath::RadiansToDegrees(static_cast<float>(F->euler.x()))); Out[1].Add(FMath::RadiansToDegrees(static_cast<float>(F->euler.y()))); break;
			default:
				for (int32 m = 0; m < 4; ++m) Out[m].Add(m < static_cast<int32>(F->rotor_rpm.size()) ? static_cast<float>(F->rotor_rpm[m] / 1000.0) : 0.0f);
		}
	}
}

void SAeroSimShell::SetQuality(int32 Level, bool bAdvanced)
{
	if (UGameUserSettings* GS = UGameUserSettings::GetGameUserSettings())
	{
		GS->SetOverallScalabilityLevel(Level);
		GS->ApplySettings(false);
	}
	auto Set = [](const TCHAR* Name, int32 Value) {
		if (IConsoleVariable* V = IConsoleManager::Get().FindConsoleVariable(Name)) V->Set(Value, ECVF_SetByGameSetting);
	};
	// Lumen, virtual shadow maps and SSR reflections only when asked for (default off for 4 GB GPUs)
	Set(TEXT("r.DynamicGlobalIlluminationMethod"), bAdvanced ? 1 : 0);
	Set(TEXT("r.ReflectionMethod"), bAdvanced ? 1 : 2);
	Set(TEXT("r.Shadow.Virtual.Enable"), bAdvanced ? 1 : 0);
}
