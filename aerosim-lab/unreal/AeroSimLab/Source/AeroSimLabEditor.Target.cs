using UnrealBuildTool;

public class AeroSimLabEditorTarget : TargetRules
{
	public AeroSimLabEditorTarget(TargetInfo Target) : base(Target)
	{
		Type = TargetType.Editor;
		DefaultBuildSettings = BuildSettingsVersion.V5;
		IncludeOrderVersion = EngineIncludeOrderVersion.Latest;
		ExtraModuleNames.Add("AeroSimLab");
	}
}
