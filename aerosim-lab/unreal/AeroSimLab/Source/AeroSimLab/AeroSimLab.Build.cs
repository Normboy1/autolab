using UnrealBuildTool;

public class AeroSimLab : ModuleRules
{
	public AeroSimLab(ReadOnlyTargetRules Target) : base(Target)
	{
		PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;
		CppStandard = CppStandardVersion.Cpp20;
		bEnableExceptions = true;
		PublicDependencyModuleNames.AddRange(new string[] { "ProceduralMeshComponent",
			"Core", "CoreUObject", "Engine", "InputCore", "EnhancedInput", "Slate", "SlateCore", "UMG", "AeroSimCore"
		});
	}
}
