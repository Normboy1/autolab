# Unreal Engine 5 application

Status: **source only, not yet compiled.** The core library, its tests and the Python
bindings are built and tested; the Unreal project was written against the UE 5.4 API
but has not been through Unreal Build Tool. Expect a few compile fixes on first build.

## Build

1. Install Unreal Engine 5.4 (Epic Games Launcher; on Linux build from source) and a
   C++ toolchain (Visual Studio 2022 with "Game development with C++" on Windows,
   Xcode on macOS, clang on Linux).
2. In the repository root run `cmake --preset release` once. It downloads
   nlohmann/json if it is not installed (the Unreal plugin compiles the core sources
   itself and only needs that header). Eigen comes with Unreal.
3. Right-click `unreal/AeroSimLab/AeroSimLab.uproject` -> *Generate project files*
   (macOS: *Services > Generate Xcode project*), open it, build `AeroSimLabEditor`
   (Development Editor), press Play.

No content assets are required: the game mode spawns the simulation world, which
builds the arena, gates, vehicles, lights and fog from the core's scene, and the UI is
Slate code.

## Controls

| Input | Action |
|---|---|
| W / S | throttle (alt-hold: climb / descend) |
| A / D | yaw |
| arrow keys | pitch / roll |
| gamepad | mode 2: left stick throttle + yaw, right stick pitch + roll |
| FPV radio | USB joystick through the Raw Input plugin (Windows); set vendor / product id in `Config/DefaultInput.ini` |
| C | camera: chase -> FPV -> free observer (WASD + mouse, E/Q up/down) |
| M | flight mode (multirotor alt-hold / angle / rate; fixed wing stabilized / manual / autopilot) |
| G | autopilot on / off: gate pilot when racing, your vehicle's mission in the open world |
| P, R | pause, reset |
| [ and ] | half / double simulation speed |
| V | live / replay (scrub with the timeline) |
| F2 | cycle general aerospace -> open world -> drone racing |
| F5 | depth capture on / off |
| Tab | hide / show the engineering UI |

Keyboard and gamepad sticks spring back to the centre, so use **alt-hold** with them.
Angle and rate (acro) modes are meant for an FPV radio with a non-centring throttle.

## Open world

Pick **Open world** in the mode selector (or press F2). The AeroSim World actor
builds the core's 6 x 6 km terrain as procedural mesh tiles, one section per
surface (grass, crop fields, forest canopy, water, roads, town), and places the
town, farms, wind farm, radio tower and power line as boxes like every other
scene object. Collisions, the altimeter and the cameras use the same terrain
in the core, so the Unreal view and headless runs agree.

Every vehicle with a mission in the scenario flies it (bFlyMissions). You start
in the patrol aircraft on its mission; press M to take the sticks, G to hand it
back. On a slow GPU raise *Terrain Mesh Step* (Rendering section) to 3 or 4: a
vertex every 30 or 40 m instead of 20 m.

The terrain mesh needs the engine's ProceduralMeshComponent plugin, which the
project enables. Like the rest of the Unreal app it has not been compiled here,
so expect small fixes on the first build.

## Editing the circuit in the Unreal Editor

1. *File > New Level > Empty Level*, save as `Content/Maps/Arena`.
2. *Place Actors* -> search **AeroSim World**, drop it in the level.
3. In its Details panel press **Import Track Into Level**: the gates of `TrackFile`
   appear as **AeroSim Gate** actors. Move, rotate and resize them; set `GateIndex`
   for the order. Banked and pitched gates are supported.
4. Press Play: with `Use Level Gates` on, the race uses the gates you placed.
5. **Export Level Gates To Track** writes them back to the JSON file, so headless and
   Python runs use the same circuit.
6. *Project Settings > Maps & Modes*: set the level as the default map.

## Graphics on a GTX 1050 Ti (4 GB)

`Config/DefaultEngine.ini` turns off Lumen, Nanite, ray tracing, virtual shadow
maps and mesh distance fields; scalability starts at *Low*; the FPV capture is
320 x 240 and depth capture is off until F5. The top bar's *Graphics* menu changes
scalability, and *Lumen + VSM* switches the advanced features on for stronger GPUs.
DirectX 12 (or 11) on Windows, Vulkan on Linux and Metal on macOS come from Unreal's
own RHIs; nothing in the project needs CUDA.

For glowing gate LEDs make a material with a vector parameter `Color` and a scalar
`Emissive` (Emissive Color = Color * Emissive) and assign it to `Emissive Material` on
the AeroSim World actor; without it the LEDs use the engine's basic material.

## Packaging

Copy the repository's `data/` folder to `unreal/AeroSimLab/Content/AeroSimData`
before packaging; `DefaultGame.ini` stages it next to the game.

## Not yet built

Rain particles, a live Python link into the running Unreal app (Python drives the
same core headlessly today), multiple simultaneous FPV feeds, and recorded-run import
in the UI.
