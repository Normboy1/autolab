// The core simulation library (repo/core) is compiled directly into this module
// by Private/AeroSimCoreUnity.cpp, with Unreal's own toolchain on every
// platform (Win64/MSVC, Linux/clang+libc++, Mac/clang), so there is no
// prebuilt-binary ABI to match.  Eigen comes from the engine; nlohmann/json is
// header-only and found as described below.
using System;
using System.IO;
using UnrealBuildTool;

public class AeroSimCore : ModuleRules
{
	public AeroSimCore(ReadOnlyTargetRules Target) : base(Target)
	{
		PCHUsage = PCHUsageMode.NoPCHs;
		CppStandard = CppStandardVersion.Cpp20;
		bEnableExceptions = true;          // the core's JSON loader reports errors with exceptions internally
		bUseUnity = false;

		// unreal/AeroSimLab/Plugins/AeroSimCore/Source/AeroSimCore -> repository root
		string RepoRoot = Path.GetFullPath(Path.Combine(ModuleDirectory, "..", "..", "..", "..", "..", ".."));
		string CoreInclude = Path.Combine(RepoRoot, "core", "include");
		if (!Directory.Exists(CoreInclude))
		{
			throw new BuildException("AeroSimCore: cannot find the core library at " + CoreInclude +
				". Keep the Unreal project inside the aerosim-lab repository (unreal/AeroSimLab).");
		}
		PublicIncludePaths.Add(CoreInclude);
		PublicDefinitions.Add("AEROSIM_REPO_ROOT=\"" + RepoRoot.Replace("\\", "/") + "\"");
		PublicDefinitions.Add("AEROSIM_DATA_DIR=\"" + Path.Combine(RepoRoot, "data").Replace("\\", "/") + "\"");

		// Eigen: the copy that ships with the engine
		AddEngineThirdPartyPrivateStaticDependencies(Target, "Eigen");
		PublicDependencyModuleNames.AddRange(new string[] { "Core", "Eigen" });

		// Sockets for the MAVLink bridges (Private/AeroSimCoreNet.cpp)
		if (Target.Platform == UnrealTargetPlatform.Win64)
		{
			PublicSystemLibraries.Add("ws2_32.lib");
		}

		// nlohmann/json (header-only): NLOHMANN_JSON_INCLUDE, a CMake build's _deps, or the system
		string[] Candidates = {
			Environment.GetEnvironmentVariable("NLOHMANN_JSON_INCLUDE") ?? "",
			Path.Combine(RepoRoot, "build", "release", "_deps", "json-src", "single_include"),
			Path.Combine(RepoRoot, "build", "_deps", "json-src", "single_include"),
			Path.Combine(RepoRoot, "third_party", "nlohmann_json", "single_include"),
			"/opt/homebrew/include", "/usr/local/include", "/usr/include"
		};
		bool Found = false;
		foreach (string C in Candidates)
		{
			if (C.Length > 0 && File.Exists(Path.Combine(C, "nlohmann", "json.hpp")))
			{
				PrivateIncludePaths.Add(C);
				Found = true;
				break;
			}
		}
		if (!Found)
		{
			throw new BuildException("AeroSimCore: nlohmann/json.hpp not found. Run 'cmake --preset release' in the " +
				"repository once (it downloads the header), or set NLOHMANN_JSON_INCLUDE.");
		}
	}
}
