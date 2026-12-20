#pragma once
#include "CoreMinimal.h"
#include "Widgets/SLeafWidget.h"

/** Minimal strip chart: one or more series drawn as polylines over a dark grid. */
class SAeroSimPlot : public SLeafWidget
{
public:
	DECLARE_DELEGATE_OneParam(FGetSeries, TArray<TArray<float>>& /*Series*/);
	SLATE_BEGIN_ARGS(SAeroSimPlot) {}
		SLATE_ARGUMENT(FText, Title)
		SLATE_ARGUMENT(TArray<FLinearColor>, Colors)
		SLATE_ARGUMENT(TArray<FString>, Labels)
		SLATE_EVENT(FGetSeries, OnGetSeries)
	SLATE_END_ARGS()

	void Construct(const FArguments& InArgs);
	virtual int32 OnPaint(const FPaintArgs& Args, const FGeometry& Geo, const FSlateRect& Cull, FSlateWindowElementList& Out,
	                      int32 Layer, const FWidgetStyle& Style, bool bParentEnabled) const override;
	virtual FVector2D ComputeDesiredSize(float) const override { return FVector2D(360, 110); }

private:
	FText Title;
	TArray<FLinearColor> Colors;
	TArray<FString> Labels;
	FGetSeries GetSeries;
};
