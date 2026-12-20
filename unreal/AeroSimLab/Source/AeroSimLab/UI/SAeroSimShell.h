#pragma once
#include "CoreMinimal.h"
#include "Widgets/SCompoundWidget.h"
#include "Widgets/Views/STableRow.h"
#include "Widgets/Views/STreeView.h"

class AAeroSimWorld;
class AAeroSimPlayerController;

struct FAeroSimSceneNode
{
	FString Label;
	TArray<TSharedPtr<FAeroSimSceneNode>> Children;
};

/**
 * Dark engineering interface laid over the 3D viewport: mode selector, play / pause /
 * reset / speed, scene hierarchy, environment settings, FPV panel, vehicle inspector,
 * telemetry graphs, timeline and racing statistics.
 */
class SAeroSimShell : public SCompoundWidget
{
public:
	SLATE_BEGIN_ARGS(SAeroSimShell) {}
		SLATE_ARGUMENT(TWeakObjectPtr<AAeroSimWorld>, World)
		SLATE_ARGUMENT(TWeakObjectPtr<AAeroSimPlayerController>, Controller)
	SLATE_END_ARGS()

	void Construct(const FArguments& InArgs);
	virtual void Tick(const FGeometry& Geo, const double Now, const float Dt) override;
	void RefreshScene();

private:
	TSharedRef<SWidget> MakeTopBar();
	TSharedRef<SWidget> MakeLeftPanel();
	TSharedRef<SWidget> MakeRightPanel();
	TSharedRef<SWidget> MakeBottomPanel();
	TSharedRef<SWidget> Panel(const FString& Title, TSharedRef<SWidget> Content);
	TSharedRef<ITableRow> GenerateSceneRow(TSharedPtr<FAeroSimSceneNode> Node, const TSharedRef<STableViewBase>& Owner);
	void GetSceneChildren(TSharedPtr<FAeroSimSceneNode> Node, TArray<TSharedPtr<FAeroSimSceneNode>>& Out);
	FText InspectorText() const;
	FText RaceText() const;
	FText ClockText() const;
	void Series(int32 What, TArray<TArray<float>>& Out) const;
	void SetQuality(int32 Level, bool bAdvanced);

	TWeakObjectPtr<AAeroSimWorld> World;
	TWeakObjectPtr<AAeroSimPlayerController> Controller;
	TArray<TSharedPtr<FAeroSimSceneNode>> SceneRoots;
	TSharedPtr<STreeView<TSharedPtr<FAeroSimSceneNode>>> SceneTree;
	TArray<TSharedPtr<FString>> ModeOptions, WeatherOptions, QualityOptions, VehicleOptions;
	FSlateBrush FpvBrush;
	int32 SelectedVehicle = 0;
	float WindN = 0.0f, WindE = 0.0f, TimeOfDay = 12.0f;
	bool bAdvancedRendering = false;
	size_t LastObjectCount = 0;
};
