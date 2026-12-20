#pragma once
// Frame conversions between the core (NED metres, FRD body, right-handed) and
// Unreal (X forward/north, Y right/east, Z up, centimetres, left-handed).
// Mapping: UE = 100 * (n, e, -d).  A rotation R in NED becomes S R S in Unreal
// coordinates with S = diag(1, 1, -1), i.e. quaternion (w, x, y, z) -> (w, -x, -y, z).
#include "AeroSimCoreIncludes.h"

namespace AeroSimUnits
{
	inline FVector ToUE(const aerosim::Vec3& Ned) { return FVector(Ned.x() * 100.0, Ned.y() * 100.0, -Ned.z() * 100.0); }
	inline aerosim::Vec3 ToNed(const FVector& Ue) { return aerosim::Vec3(Ue.X / 100.0, Ue.Y / 100.0, -Ue.Z / 100.0); }
	inline FQuat ToUE(const aerosim::Quat& Q) { return FQuat(-Q.x(), -Q.y(), Q.z(), Q.w()); }
	inline aerosim::Quat ToNed(const FQuat& Q) { return aerosim::Quat(Q.W, -Q.X, -Q.Y, Q.Z); }
	inline FLinearColor ToUE(const aerosim::Vec3& Rgb, double Scale)
	{
		return FLinearColor(static_cast<float>(Rgb.x() * Scale), static_cast<float>(Rgb.y() * Scale), static_cast<float>(Rgb.z() * Scale));
	}
}
