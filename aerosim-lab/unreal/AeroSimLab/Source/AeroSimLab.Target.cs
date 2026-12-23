using UnrealBuildTool;

public class AeroSimLabTarget : TargetRules
{
	public AeroSimLabTarget(TargetInfo Target) : base(Target)
	{
		Type = TargetType.Game;
		DefaultBuildSettings = BuildSettingsVersion.V5;
		IncludeOrderVersion = EngineIncludeOrderVersion.Latest;
		ExtraModuleNames.Add("AeroSimLab");
	}
}
