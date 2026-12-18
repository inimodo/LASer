# LASer — Progress

**Status** Windows 11 x64 is the primary target. Native CPU reconstruction is the default. GPU reconstruction via WSL2 and real-campus validation are pending.

## Implemented

- Moved the native Windows worker to CPython 3.15.3 x64. Setup installs a private CPython 3.13.18 environment for Open3D and xatlas, which lack 3.15 Windows wheels. The WSL2 AI setup retains its separate dependencies.
- Added a Windows installer, drag-and-drop launcher, native ComfyUI defaults and automatic discovery of the worker and Blender. Explicit NKSR prompts remain available through WSL2.
- Added `scene-blend` via background Blender and `scene-unity` with a Unity scene, serialized meshes, Built-in materials, PNGs and metadata. The existing `all` mode retains its GLB/OBJ behavior.
- Added the LASer logo and condensed the README. Extended instructions live in [the guide](docs/guide.md).
- Added the compact LASerScene ComfyUI node and matching UI/API examples. Kept CampusRebuild for advanced settings, orthophotos and registered photographs.
- Full-scan GLB with embedded textures is the new starting point. OBJ with MTL/PNG, individual assets and combined exports are selectable. Combined scenes stream named LOD0 objects to disk; optional lower-detail files stay separate.
- The worker streams LAS/LAZ, uses a shared local origin and records transforms, selected tiles, output files, vegetation and coverage in the manifest.
- LAS classes, optional RandLA-Net segmentation, terrain triangulation, NKSR and explicit Poisson reconstruction are supported. Images are optional.

## Verification

- [Windows Server 2025 CI on Python 3.15.3](https://github.com/inimodo/LASer/actions/runs/50194162354) passed the installer, worker and ComfyUI bridge test step, and the launcher smoke test. The launcher converted a synthetic LAS to a Unity scene and the check verified the Python 3.15.3 version in the manifest, mesh count and scene path.
- Linux tests cover Windows routing and paths with simulated Windows settings. Native Windows 11 desktop testing is still needed.
- Both native exports ran on synthetic terrain and building data. Blender 4.3.2 reopened the packed file with two meshes, 19,998 triangles and two 512 px textures. UnityParser read both GameObjects and their mesh and material documents. Unity Editor import remains unverified.
- All 23 tests passed on Linux with CPython 3.15.3 and the private geometry helper, and again using the older in-process 3.12 environment. Coverage includes all eight modes, scene re-import, UVs and textures, LOD exclusion, the compact node calling a real worker with a stub ComfyUI output directory, two-tile placement and a scan-only LAZ CLI run with CRS and sparse edge reporting.
- Python compilation, worker dependency checks and both setup scripts' shell syntax passed. Terrain-only scans skip initialization of the optional neural mesher. The manifest identifies the reconstruction used per object.
- A 67,584-point RGB LAZ ran on Python 3.15.3 with CPU Poisson and terrain triangulation. OBJ and GLB positions, UVs and textures matched. All seven GLBs including LODs passed Khronos validation with zero warnings or errors. A second run projected a synthetic GeoTIFF and Blender reopened both textured objects.

## Remaining checks and limitations

- Verify Windows 11 Explorer drag-and-drop, ComfyUI frontend, WSL2, RTX 5080 NKSR and optional RandLA-Net with the isolated installers.
- Run a representative 30 m real crop and check CRS, GeoTIFF and camera alignment, facade coverage and mesh quality. Then benchmark a full scan for RAM, VRAM and disk use.
- Test Unity and Unreal import, scale, materials and LOD assignment. Check tile seams and objects spanning tiles. Architectural refinement and seam welding are pending.
- Aerial imagery cannot recover vertical facades. Uncovered surfaces use LAS RGB or neutral gray. Vegetation instances are placement metadata only.
