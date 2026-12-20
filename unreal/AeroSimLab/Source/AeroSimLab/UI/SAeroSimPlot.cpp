#include "SAeroSimPlot.h"

#include "Fonts/FontMeasure.h"
#include "Framework/Application/SlateApplication.h"
#include "Rendering/DrawElements.h"
#include "Styling/CoreStyle.h"

void SAeroSimPlot::Construct(const FArguments& InArgs)
{
	Title = InArgs._Title;
	Colors = InArgs._Colors;
	Labels = InArgs._Labels;
	GetSeries = InArgs._OnGetSeries;
}

int32 SAeroSimPlot::OnPaint(const FPaintArgs& Args, const FGeometry& Geo, const FSlateRect& Cull, FSlateWindowElementList& Out,
                            int32 Layer, const FWidgetStyle& Style, bool bParentEnabled) const
{
	const FVector2D Size = Geo.GetLocalSize();
	const FSlateBrush* White = FCoreStyle::Get().GetBrush("WhiteBrush");
	FSlateDrawElement::MakeBox(Out, Layer, Geo.ToPaintGeometry(), White, ESlateDrawEffect::None, FLinearColor(0.03f, 0.035f, 0.045f, 0.95f));
	// grid
	for (int32 i = 1; i < 4; ++i)
	{
		const float Y = static_cast<float>(Size.Y) * i / 4.0f;
		TArray<FVector2f> L = {FVector2f(0.0f, Y), FVector2f(static_cast<float>(Size.X), Y)};
		FSlateDrawElement::MakeLines(Out, Layer + 1, Geo.ToPaintGeometry(), L, ESlateDrawEffect::None, FLinearColor(1, 1, 1, 0.06f), true, 1.0f);
	}
	TArray<TArray<float>> Series;
	GetSeries.ExecuteIfBound(Series);
	float Lo = TNumericLimits<float>::Max(), Hi = TNumericLimits<float>::Lowest();
	for (const auto& S : Series)
		for (float V : S) { Lo = FMath::Min(Lo, V); Hi = FMath::Max(Hi, V); }
	if (Hi - Lo < 1e-3f) { Hi += 0.5f; Lo -= 0.5f; }
	const FSlateFontInfo Font = FCoreStyle::GetDefaultFontStyle("Mono", 8);
	for (int32 s = 0; s < Series.Num(); ++s)
	{
		const TArray<float>& S = Series[s];
		if (S.Num() < 2) continue;
		TArray<FVector2f> Pts;
		Pts.Reserve(S.Num());
		for (int32 k = 0; k < S.Num(); ++k)
		{
			Pts.Add(FVector2f(static_cast<float>(Size.X) * k / (S.Num() - 1), static_cast<float>(Size.Y) - 14.0f - (static_cast<float>(Size.Y) - 28.0f) * (S[k] - Lo) / (Hi - Lo)));
		}
		const FLinearColor C = Colors.IsValidIndex(s) ? Colors[s] : FLinearColor::White;
		FSlateDrawElement::MakeLines(Out, Layer + 2, Geo.ToPaintGeometry(), Pts, ESlateDrawEffect::None, C, true, 1.5f);
		const FString L = FString::Printf(TEXT("%s %.2f"), Labels.IsValidIndex(s) ? *Labels[s] : TEXT(""), S.Last());
		FSlateDrawElement::MakeText(Out, Layer + 3, Geo.ToPaintGeometry(FVector2f(120, 12), FSlateLayoutTransform(FVector2f(6.0f + 110.0f * s, static_cast<float>(Size.Y) - 13.0f))),
		                            L, Font, ESlateDrawEffect::None, C);
	}
	FSlateDrawElement::MakeText(Out, Layer + 3, Geo.ToPaintGeometry(FVector2f(200, 12), FSlateLayoutTransform(FVector2f(6, 2))),
	                            FString::Printf(TEXT("%s   [%.1f .. %.1f]"), *Title.ToString(), Lo, Hi), Font, ESlateDrawEffect::None,
	                            FLinearColor(0.7f, 0.75f, 0.8f));
	return Layer + 3;
}
